// SPDX-License-Identifier: GPL-3.0-or-later
//! The network's host side for the CUDA graph path: view blocks straight into the pinned, padded input buffers of the
//! two captured graphs (`fused.py`: the backbone over rows x tokens, the head over transitions and gates), and the
//! network's two value vectors back into picks. Replaces collate + index building in numpy for that path; the eager path
//! (`batch.py`) stays the reference and `tests/test_fused.py` compares the two.
use crate::input::schema::{
    key_block, relation as rf, role, segment, tensor_widths, Axis, Coding, EventToken, FieldSpec, Format, Generation, RoundToken, Token,
    TokenLayout, ACTION_COLUMNS, ACTION_EXACTS, FIXED_TOKENS, MAX_VOCABULARY, ROW_COLUMNS, SEATS, TENSORS, TILES, V4,
};

type Res<T> = Result<T, String>;

const META: usize = crate::input::writer::META_COLUMNS;
const ALIGN: usize = 16;
const TILE0: usize = 1 + SEATS;
const PAD_KEY: u8 = 16;
const NEVER: i16 = i16::MAX;
/// Transitions per attention group of the head: a row's transitions share its keys and values (`fused.FusedHead`).
pub const GROUP: usize = 8;
// indices into TENSORS (checked in `Block::parse` by name)
const NAMES: [&str; 15] = [
    "ROUND_CATEGORY", "ROUND_SCALAR", "SEAT_CATEGORY", "SEAT_SCALAR", "TILE_CATEGORY", "EVENT_CATEGORY", "EVENT_SCALAR",
    "RELATION", "TRANSITION_CATEGORY", "TRANSITION_SCALAR", "TRANSITION_CODE", "DISCARD_EXACT", "ACTION_COLUMN",
    "ACTION_EXACT", "ROW_COLUMN",
];
const RELATION: usize = 7;

/// One token type's columns (`tables.json` packs / vocab).
#[derive(Clone, Debug)]
pub struct Pack {
    pub embedded: Vec<usize>,
    pub offsets: Vec<i32>,
    pub flags: Vec<usize>,
    pub vocabulary: Vec<i32>,
}

/// ROUND, SEAT, TILE, EVENT, TRANSITION and the columns the head reads.
#[derive(Clone, Debug)]
pub struct Config {
    pub packs: Vec<Pack>,
    pub code_count: u8,
    pub call_discard: usize,
    pub main_tile: usize,
    /// width of every tensor
    pub widths: [usize; TENSORS.len()],
}

/// A merged view block, by region.
struct Block<'a> {
    rows: usize,
    meta: &'a [u8],
    regions: [&'a [u8]; 15],
    event_relation: &'a [u8],
    /// per action (v4): 1 a win that ends the game in the best way there is, -1 in the worst, 0 otherwise
    verdicts: &'a [u8],
    // first event / transition / action of every row, and the totals
    ev: Vec<usize>,
    tr: Vec<usize>,
    ac: Vec<usize>,
}

fn i32_at(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}
fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

impl<'a> Block<'a> {
    fn parse(b: &'a [u8], widths: &[usize; TENSORS.len()]) -> Res<Self> {
        if b.len() < 16 {
            return Err("short block".into());
        }
        let mut n = [0usize; 4];
        for (i, x) in n.iter_mut().enumerate() {
            *x = usize::try_from(i32_at(b, i)).map_err(|_| "negative count in a view block")?;
        }
        let [rows, t, a, e] = n;
        let mut pos = 16;
        let mut take = |n: usize| -> Res<&'a [u8]> {
            let r = b.get(pos..pos + n).ok_or("short block")?;
            pos += n;
            Ok(r)
        };
        let meta = take(4 * META * rows)?;
        let mut regions: [&[u8]; 15] = [&[]; 15];
        let mut event_relation: &[u8] = &[];
        for (i, &(name, axis, bytes)) in TENSORS.iter().enumerate() {
            if name != NAMES[i] {
                return Err(format!("tensor {i} is {name}, expected {}", NAMES[i]));
            }
            let row = widths[i] * bytes;
            let count = match axis {
                Axis::Row => rows,
                Axis::Seat => SEATS * rows,
                Axis::Tile => TILES * rows,
                Axis::Event => e,
                Axis::Token => FIXED_TOKENS * rows,
                Axis::Transition => t,
                Axis::Action => a,
            };
            regions[i] = take(count * row)?;
            if i == RELATION {
                event_relation = take(e * row)?;
            }
        }
        take(4 * a)?;
        let verdicts = take(4 * a)?;
        let sums = |col: usize, total: usize, least: usize| -> Res<Vec<usize>> {
            let mut out = vec![0usize; rows + 1];
            for r in 0..rows {
                let x = usize::try_from(i32_at(meta, META * r + col)).map_err(|_| "negative row count")?;
                if x < least {
                    return Err("a row without transitions or actions".into());
                }
                out[r + 1] = out[r] + x;
            }
            if out[rows] != total {
                return Err("row counts disagree with the block".into());
            }
            Ok(out)
        };
        let (ev, tr, ac) = (sums(8, e, 0)?, sums(9, t, 1)?, sums(10, a, 1)?);
        let rc = regions[14];
        for r in 0..rows {
            let c = |i: usize| i32_at(rc, ROW_COLUMNS * r + i) as usize;
            if (c(0), c(1), c(2), c(3), c(4), c(5)) != (0, ev[r + 1] - ev[r], 0, ac[r + 1] - ac[r], 0, tr[r + 1] - tr[r]) {
                return Err("ROW_COLUMN disagrees with the block (not merged one-row decisions?)".into());
            }
        }
        Ok(Block { rows, meta, regions, event_relation, verdicts, ev, tr, ac })
    }

    fn action(&self, a: usize, column: usize) -> i32 {
        i32_at(self.regions[12], a * ACTION_COLUMNS + column)
    }

    /// Role, first transition (within the row) and number of transitions of action `a` of row `r`, through its representative.
    fn transitions(&self, r: usize, a: usize) -> Res<(i32, usize, usize)> {
        let (a0, n, nt) = (self.ac[r], self.ac[r + 1] - self.ac[r], self.tr[r + 1] - self.tr[r]);
        let col = |a: usize, c: usize| self.action(a0 + a, c);
        let rep = usize::try_from(col(a, 5)).ok().filter(|&x| x < n).ok_or("representative outside its row")?;
        let (first, count) = (col(rep, 1), col(rep, 2));
        if col(a, 0) != 0 || col(rep, 5) != rep as i32 || col(rep, 3) != col(a, 3) || !(0..8).contains(&col(a, 3)) {
            return Err("invalid representative or role".into());
        }
        if first < 0 || count < 1 || first as usize + count as usize > nt || (a != rep && col(a, 2) != 0) {
            return Err("transition counts invalid".into());
        }
        Ok((col(a, 3), first as usize, count as usize))
    }
}

/// Consecutive typed arrays of a buffer, each starting on a 16-byte boundary (`fused.layout` / `fused.head_layout`).
struct Arrays<'a> {
    rest: &'a mut [u8],
}

impl<'a> Arrays<'a> {
    fn new(buf: &'a mut [u8]) -> Res<Self> {
        if buf.as_ptr() as usize % 4 != 0 {
            return Err("input buffer is not aligned".into());
        }
        Ok(Arrays { rest: buf })
    }
    fn bytes(&mut self, len: usize) -> Res<&'a mut [u8]> {
        let padded = len.div_ceil(ALIGN) * ALIGN;
        let rest = std::mem::take(&mut self.rest);
        if rest.len() < padded {
            return Err("input buffer too small for its shape".into());
        }
        let (a, b) = rest.split_at_mut(padded);
        self.rest = b;
        Ok(&mut a[..len])
    }
    fn i16(&mut self, n: usize) -> Res<&'a mut [i16]> {
        // SAFETY: as in `i32`.
        let (a, b, c) = unsafe { self.bytes(2 * n)?.align_to_mut::<i16>() };
        if a.is_empty() && c.is_empty() { Ok(b) } else { Err("misaligned input array".into()) }
    }
    fn i32(&mut self, n: usize) -> Res<&'a mut [i32]> {
        // SAFETY: every bit pattern is a valid i32, and `new` / ALIGN keep the arrays 4-byte aligned (checked below).
        let (a, b, c) = unsafe { self.bytes(4 * n)?.align_to_mut::<i32>() };
        if a.is_empty() && c.is_empty() { Ok(b) } else { Err("misaligned input array".into()) }
    }
    fn f32(&mut self, n: usize) -> Res<&'a mut [f32]> {
        // SAFETY: as in `i32`.
        let (a, b, c) = unsafe { self.bytes(4 * n)?.align_to_mut::<f32>() };
        if a.is_empty() && c.is_empty() { Ok(b) } else { Err("misaligned input array".into()) }
    }
    fn end(self) -> Res<()> {
        if self.rest.is_empty() { Ok(()) } else { Err("input buffer larger than its shape".into()) }
    }
}

/// `src`, then zeros.
fn put<X: Copy + Default>(dst: &mut [X], src: &[X]) {
    dst[..src.len()].copy_from_slice(src);
    dst[src.len()..].fill(X::default());
}

/// The attention groups (row, first transition, number of them): the row and the members of each, and every transition's slot.
fn write_groups(groups: &[(i32, i32, usize)], group_row: &mut [i32], members: &mut [i32], slot: &mut [i32]) {
    for a in [&mut *group_row, &mut *members, &mut *slot] {
        a.fill(0);
    }
    for (i, &(row, first, n)) in groups.iter().enumerate() {
        group_row[i] = row;
        for j in 0..n {
            members[i * GROUP + j] = first + j as i32;
            slot[first as usize + j] = (i * GROUP + j) as i32;
        }
    }
}

impl Pack {
    /// Category rows into `dst`, every id checked against its column's vocabulary (the GPU does not check).
    fn copy(&self, cat: &[u8], dst: &mut [u8]) -> Res<()> {
        for row in cat.chunks_exact(self.vocabulary.len()) {
            if !row.iter().zip(&self.vocabulary).fold(true, |ok, (&x, &v)| ok & ((x as i32) < v)) {
                return Err(format!("category ids {row:?} outside the vocabularies {:?}", self.vocabulary));
            }
        }
        dst.copy_from_slice(cat);
        Ok(())
    }
}

/// 0 without a riichi, else 1 / 2 / 3: event `number` is before / at / after it.
fn phase(number: i32, riichi: i32) -> u8 {
    if riichi > 0 { 1 + (number >= riichi) as u8 + (number > riichi) as u8 } else { 0 }
}

impl Config {
    /// Epsilon v4.0's, from the encoder's own tables, and the steps of its dense columns (a row per pack).
    pub fn v4() -> (Config, Vec<Vec<i32>>) {
        fn fields<T: Token>() -> TokenLayout {
            TokenLayout::of(T::NAME, T::FIELDS)
        }
        let mut units = Vec::new();
        let mut pack = |fields: &[FieldSpec]| {
            let mut p = Pack { embedded: vec![], offsets: vec![], flags: vec![], vocabulary: vec![] };
            let (mut offset, mut steps) = (0, Vec::new());
            for f in fields {
                for _ in 0..f.repeats {
                    let column = p.vocabulary.len();
                    if matches!(f.coding, Coding::Flag | Coding::Level) {
                        p.flags.push(column);
                        steps.push(f.unit);
                    } else {
                        p.embedded.push(column);
                        p.offsets.push(offset);
                    }
                    p.vocabulary.push(f.vocabulary);
                    offset += f.vocabulary;
                }
            }
            units.push(steps);
            p
        };
        let transition = fields::<<V4 as Format>::Transition>();
        let column = |name: &str| {
            let i = transition.fields.iter().position(|f| f.name == name).expect("a transition field");
            transition.first_column[i]
        };
        let config = Config {
            packs: vec![
                pack(&fields::<RoundToken>().fields),
                pack(&fields::<<V4 as Format>::Seat>().fields),
                pack(&fields::<<V4 as Format>::Tile>().fields),
                pack(&fields::<EventToken>().fields),
                pack(&transition.fields),
            ],
            code_count: key_block::CODES as u8,
            call_discard: column("CALL_DISCARD"),
            main_tile: column("MAIN_TILE"),
            widths: tensor_widths(Generation::V4),
        };
        (config, units)
    }

    pub fn check(&self) -> Res<()> {
        let widths = [0, 2, 4, 5, 8].map(|i| self.widths[i]);
        if self.packs.len() != 5 {
            return Err("expected 5 packs".into());
        }
        for (p, w) in self.packs.iter().zip(widths) {
            if p.vocabulary.len() != w || p.embedded.len() != p.offsets.len()
                || p.embedded.iter().chain(&p.flags).any(|&c| c >= w) || p.vocabulary.iter().any(|&v| v > MAX_VOCABULARY)
            {
                return Err("pack columns disagree with the tensor widths".into());
            }
        }
        if self.call_discard >= widths[4] || self.main_tile >= widths[4] {
            return Err("transition tile column out of range".into());
        }
        Ok(())
    }

    /// Rows `r0 .. r1` of a merged block as the backbone graph's inputs for `rb` rows of `eb` events.
    pub fn backbone(&self, block: &[u8], r0: usize, r1: usize, rb: usize, eb: usize, dst: &mut [u8]) -> Res<()> {
        let tensor_width = |i: usize| self.widths[i];
        let b = Block::parse(block, &self.widths)?;
        if r0 >= r1 || r1 > b.rows || r1 - r0 > rb {
            return Err(format!("rows {r0}..{r1} of {} do not fit {rb}", b.rows));
        }
        let mut arr = Arrays::new(dst)?;
        for (k, (cat_i, scalar_i, per_row)) in [(0, Some(1), 1), (2, Some(3), SEATS), (4, None, TILES)].into_iter().enumerate() {
            let (w, ns) = (tensor_width(cat_i), 2 * scalar_i.map_or(0, tensor_width));
            let (cat, scalar) = (arr.bytes(rb * per_row * w)?, arr.bytes(rb * per_row * ns)?);
            let n = (r1 - r0) * per_row;
            self.packs[k].copy(&b.regions[cat_i][r0 * per_row * w..][..n * w], &mut cat[..n * w])?;
            cat[n * w..].fill(0);
            if let Some(s) = scalar_i {
                scalar[..n * ns].copy_from_slice(&b.regions[s][r0 * per_row * ns..][..n * ns]);
                scalar[n * ns..].fill(0);
            }
        }
        let (w, ns) = (tensor_width(5), 2 * tensor_width(6));
        let (cat, scalar) = (arr.bytes(rb * eb * w)?, arr.bytes(rb * eb * ns)?);
        let safety = arr.bytes(rb * TILES * 3)?;
        let (tile_owner, key) = (arr.bytes(rb * eb)?, arr.bytes(rb * eb)?);
        let (discard, link) = (arr.i16(rb * eb)?, arr.i16(rb * eb)?);
        let (seat_key, seat_phase) = (arr.bytes(rb * SEATS * eb)?, arr.bytes(rb * eb * SEATS)?);
        arr.end()?;
        for a in [&mut *cat, &mut *scalar, &mut *safety, &mut *tile_owner, &mut *seat_key, &mut *seat_phase] {
            a.fill(0);
        }
        key.fill(PAD_KEY);
        discard.fill(NEVER);
        link.fill(-1);
        let rw = tensor_width(RELATION);
        let structure = || "RELATION does not have the token structure the fused backbone relies on".to_string();
        for r in 0..r1 - r0 {
            let (first, n) = (b.ev[r0 + r], b.ev[r0 + r + 1] - b.ev[r0 + r]);
            if n > eb {
                return Err(format!("{n} events in a bucket of {eb}"));
            }
            let fixed = |t: usize| &b.regions[RELATION][((r0 + r) * FIXED_TOKENS + t) * rw..][..rw];
            // The token of every tile id. v4 keeps the ids of tiles in their own suits while its tokens are in canonical order, so the
            // suits may be swapped as a whole; the relations between tiles are the same either way.
            let mut token = [0u8; TILES + 1];
            for t in 0..TILES {
                let id = fixed(TILE0 + t)[rf::TILE] as usize;
                let suit = |t: usize| fixed(TILE0 + t / 9 * 9)[rf::TILE] as usize;
                let expected = if t < 27 { suit(t) + t % 9 } else { t + 1 };
                let whole_suit = t >= 27 || matches!(suit(t), 1 | 10 | 19);
                if id != expected || !whole_suit || token[id] != 0 {
                    return Err(structure());
                }
                token[id] = t as u8 + 1;
            }
            for t in 0..FIXED_TOKENS {
                let x = fixed(t);
                let owner = if t < TILE0 { t } else { 0 };
                let seat = (1..TILE0).contains(&t);
                if (t < TILE0 && x[rf::TILE] != 0) || x[rf::OWNER] as usize != owner
                    || (!seat && (x[rf::OWNER_RIICHI_EVENT] != 0 || x[rf::OWNER_LAST_DISCARD_EVENT] != 0))
                    || (t == 0 && x[rf::EVENT] as usize != n + 1)
                {
                    return Err(structure());
                }
                if t >= TILE0 {
                    for o in 0..3 {
                        let v = x[rf::SAFETY + o];
                        if v > 3 {
                            return Err(structure());
                        }
                        safety[(r * TILES + t - TILE0) * 3 + o] = v;
                    }
                }
            }
            let seats: [(i32, i32); SEATS] = std::array::from_fn(|s| {
                let x = fixed(1 + s);
                (x[rf::OWNER_RIICHI_EVENT] as i32, x[rf::OWNER_LAST_DISCARD_EVENT] as i32)
            });
            self.packs[3].copy(&b.regions[5][first * w..][..n * w], &mut cat[r * eb * w..][..n * w])?;
            scalar[r * eb * ns..][..n * ns].copy_from_slice(&b.regions[6][first * ns..][..n * ns]);
            for j in 0..n {
                let (at, src, number) = (r * eb + j, first + j, j as i32 + 1);
                let x = &b.event_relation[src * rw..(src + 1) * rw];
                if x[rf::EVENT] as i32 != number || x[rf::TILE] as usize > TILES || x[rf::OWNER] as usize > SEATS {
                    return Err(structure());
                }
                let ph = phase(number, x[rf::OWNER_RIICHI_EVENT] as i32);
                let age = n - j;
                tile_owner[at] = token[x[rf::TILE] as usize] * 5 + x[rf::OWNER]; // (<= 34 * 5 + 4)
                key[at] = ph * 4 + (age >= 5) as u8 + (age >= 9) as u8 + (age >= 17) as u8;
                if x[rf::OWNER_LAST_DISCARD_EVENT] > 0 {
                    discard[at] = x[rf::OWNER_LAST_DISCARD_EVENT] as i16;
                }
                if x[rf::LINK] > 0 {
                    link[at] = x[rf::LINK] as i16;
                }
                for (s, &(_, last)) in seats.iter().enumerate() {
                    seat_key[(r * SEATS + s) * eb + j] = ph * 2 + (last > 0 && number > last) as u8;
                }
            }
            for j in 0..eb {
                for (s, &(riichi, _)) in seats.iter().enumerate() {
                    seat_phase[(r * eb + j) * SEATS + s] = phase(j as i32 + 1, riichi);
                }
            }
        }
        Ok(())
    }
}

/// How an action's score is made of the network's transition values and gate deltas (`ValueGraphHead.compose`).
#[derive(Clone, Copy, Debug)]
enum Score {
    Value(u32),
    Riichi(u32, u32),
    Response(u32),
    Turn(u32),
    Zero,
}

/// The head pass over every row of a step: transitions of all blocks in order, and the gates.
#[derive(Default)]
pub struct Head {
    category: Vec<u8>,
    scalar: Vec<u8>, // bfloat16
    exact: Vec<u8>,  // float32
    row: Vec<i32>,
    tile: Vec<i32>,
    code: Vec<u8>,
    // up to GROUP transitions of one row: the row, and the first transition and their number
    groups: Vec<(i32, i32, usize)>,
    gate_kind: Vec<i32>,
    gate_row: Vec<i32>,
    gate_exact: Vec<f32>,
    // transitions each gate aggregates over: its action's, and its base's
    lists: Vec<i32>,
    chosen: Vec<(usize, usize)>,
    base: Vec<(usize, usize)>,
    scores: Vec<Score>,
    row_actions: Vec<usize>,
}

const GATE_KIND: [i32; 8] = [-1, 0, 1, 2, 3, 4, 5, -1]; // by role: RIICHI, CALL, KAN, TSUMO, RON, KYUSHU

impl Head {
    /// Collect the blocks' rows; returns (transitions, attention groups, gates, longest aggregation).
    pub fn prepare(&mut self, cfg: &Config, blocks: &[&[u8]]) -> Res<(usize, usize, usize, usize)> {
        let Head { category, scalar, exact, row, tile, code, groups, gate_kind, gate_row, gate_exact, lists, chosen, base, scores, row_actions } = self;
        [category, scalar, exact, code].into_iter().for_each(|x| x.clear());
        [row, tile, gate_kind, gate_row, lists].into_iter().for_each(|x| x.clear());
        [chosen, base].into_iter().for_each(|x| x.clear());
        (groups.clear(), gate_exact.clear(), scores.clear(), row_actions.clear());
        let (w, nx) = (cfg.widths[8], cfg.widths[13]);
        let mut row0 = 0;
        for block in blocks {
            let b = Block::parse(block, &cfg.widths)?;
            let (t, t0) = (b.tr[b.rows], self.row.len());
            self.category.resize((t0 + t) * w, 0);
            cfg.packs[4].copy(b.regions[8], &mut self.category[t0 * w..])?;
            self.scalar.extend_from_slice(b.regions[9]);
            self.exact.extend_from_slice(b.regions[11]);
            for cat in b.regions[8].chunks_exact(w) {
                let tile = if cat[cfg.call_discard] > 0 { cat[cfg.call_discard] } else { cat[cfg.main_tile] };
                if tile as usize > TILES {
                    return Err("transition tile out of range".into());
                }
                self.tile.push(tile as i32);
            }
            if b.regions[10].iter().any(|&c| c >= cfg.code_count) {
                return Err(format!("TRANSITION_CODE has a code >= {}", cfg.code_count));
            }
            self.code.extend_from_slice(b.regions[10]);
            for r in 0..b.rows {
                let n = b.tr[r + 1] - b.tr[r];
                self.row.extend(std::iter::repeat_n((row0 + r) as i32, n));
                let first = t0 + b.tr[r];
                self.groups.extend((0..n).step_by(GROUP).map(|i| ((row0 + r) as i32, (first + i) as i32, GROUP.min(n - i))));
                self.actions(&b, r, row0 + r, t0 + b.tr[r], nx)?;
            }
            row0 += b.rows;
        }
        let width = self.chosen.iter().chain(&self.base).map(|x| x.1).max().unwrap_or(1);
        Ok((self.row.len(), self.groups.len(), self.gate_kind.len(), width))
    }

    fn actions(&mut self, b: &Block, r: usize, row: usize, t0: usize, nx: usize) -> Res<()> {
        let (a0, n) = (b.ac[r], b.ac[r + 1] - b.ac[r]);
        let col = |a: usize, c: usize| b.action(a0 + a, c);
        let of = |a: usize| b.transitions(r, a).map(|(role, first, count)| (role, t0 + first, count));
        let inside = |x: i32| usize::try_from(x).ok().filter(|&x| x < n);
        let mut discards: Option<(usize, usize)> = None;
        for a in 0..n {
            let (ro, first, count) = of(a)?;
            if ro == role::DISCARD {
                if count != 1 {
                    return Err("discard must have one transition".into());
                }
                self.scores.push(Score::Value(first as u32));
                continue;
            }
            if ro == role::PASS {
                self.scores.push(Score::Zero);
                continue;
            }
            let g = self.gate_kind.len() as u32;
            let base = |want: i32| -> Res<usize> {
                let (ro, first, _) = of(inside(col(a, 4)).ok_or("action needs a base")?)?;
                if ro == want { Ok(first) } else { Err("action has the wrong base".to_string()) }
            };
            let single = match ro {
                role::RIICHI => {
                    let t = base(role::DISCARD)?;
                    self.scores.push(Score::Riichi(t as u32, g));
                    Some(t)
                }
                2 | 5 => {
                    self.scores.push(Score::Response(g));
                    Some(base(role::PASS)?)
                }
                _ => {
                    self.scores.push(Score::Turn(g));
                    None
                }
            };
            let span = match (single, discards) {
                (Some(t), _) => {
                    self.lists.push(t as i32);
                    (self.lists.len() - 1, 1)
                }
                (None, Some(s)) => s,
                (None, None) => {
                    let start = self.lists.len();
                    for d in 0..n {
                        if col(d, 3) == role::DISCARD && col(d, 5) == d as i32 {
                            self.lists.push(of(d)?.1 as i32);
                        }
                    }
                    if self.lists.len() == start {
                        return Err("turn gate in a row without discards".into());
                    }
                    discards = Some((start, self.lists.len() - start));
                    discards.unwrap()
                }
            };
            self.base.push(span);
            self.chosen.push((self.lists.len(), count));
            self.lists.extend(first as i32..(first + count) as i32);
            self.gate_kind.push(GATE_KIND[ro as usize]);
            self.gate_row.push(row as i32);
            self.gate_exact.extend((0..nx).map(|j| f32_at(b.regions[13], (a0 + a) * nx + j)));
        }
        self.row_actions.push(n);
        Ok(())
    }

    /// The prepared rows as the head graph's inputs for `tb` transitions in `kb` groups, `gb` gates, aggregations of `width`.
    pub fn write(&self, tb: usize, kb: usize, gb: usize, width: usize, dst: &mut [u8]) -> Res<()> {
        let (t, g) = (self.row.len(), self.gate_kind.len());
        let k = self.groups.len();
        if t == 0 || t > tb || g > gb || k > kb {
            return Err(format!("{t} transitions, {k} groups and {g} gates do not fit {tb}, {kb} and {gb}"));
        }
        let mut arr = Arrays::new(dst)?;
        for x in [&self.category, &self.scalar, &self.exact] {
            put(arr.bytes(tb * (x.len() / t))?, x);
        }
        put(arr.i32(tb)?, &self.row);
        put(arr.i32(tb)?, &self.tile);
        put(arr.bytes(tb * FIXED_TOKENS)?, &self.code);
        write_groups(&self.groups, arr.i32(kb)?, arr.i32(kb * GROUP)?, arr.i32(tb)?);
        put(arr.i32(gb)?, &self.gate_kind);
        put(arr.i32(gb)?, &self.gate_row);
        put(arr.f32(gb * ACTION_EXACTS)?, &self.gate_exact);
        for spans in [&self.chosen, &self.base] {
            let a = arr.i32(gb * width)?;
            a.fill(-1);
            for (i, row) in a.chunks_exact_mut(width).enumerate() {
                match spans.get(i) {
                    Some(&(s, n)) if n <= width => row[..n].copy_from_slice(&self.lists[s..s + n]),
                    Some(_) => return Err("aggregation wider than its bucket".into()),
                    None => row[0] = 0, // padding: something finite
                }
            }
        }
        arr.end()
    }

    /// `GreedyPlayer` on every row: the highest score, the lowest index on ties; a NaN never replaces the best so far.
    /// `values`: per transition, `delta`: per gate (padding ignored).
    pub fn picks(&self, values: &[f32], delta: &[f32]) -> Res<Vec<i64>> {
        if values.len() < self.row.len() || delta.len() < self.gate_kind.len() {
            return Err("fewer network values than transitions / gates".into());
        }
        let mut out = Vec::with_capacity(self.row_actions.len());
        let mut rest = &self.scores[..];
        for &n in &self.row_actions {
            let (row, tail) = rest.split_at(n);
            rest = tail;
            let score = |s: &Score| match *s {
                Score::Value(t) => values[t as usize],
                Score::Riichi(t, g) => values[t as usize] + delta[g as usize],
                Score::Response(g) | Score::Turn(g) => delta[g as usize],
                Score::Zero => 0.0,
            };
            if row.iter().any(|s| !score(s).is_finite()) {
                return Err("epsilon: the network returned non-finite values".into());
            }
            // the best discard or riichi of the row, which kan / tsumo / kyushu are relative to
            let mut peak = f32::NEG_INFINITY;
            for s in row.iter().filter(|s| matches!(s, Score::Value(_) | Score::Riichi(..))) {
                let x = score(s);
                if x > peak || x.is_nan() {
                    peak = x;
                }
            }
            let full = |s: &Score| if matches!(s, Score::Turn(_)) { peak + score(s) } else { score(s) };
            let (mut best, mut at) = (full(&row[0]), 0);
            for (i, s) in row.iter().enumerate().skip(1) {
                let x = full(s);
                if x > best {
                    (best, at) = (x, i);
                }
            }
            out.push(at as i64);
        }
        Ok(out)
    }
}

/// Temperature at which an action's transitions are averaged (`TransitionNetwork.TEMPERATURE`).
const TEMPERATURE: f64 = 0.002f32 as f64;

/// The head pass of v4.0 over every row of a step: its network gives each transition a value and has no gates.
#[derive(Default)]
pub struct Head4 {
    category: Vec<u8>,
    scalar: Vec<u8>, // bfloat16
    exact: Vec<u8>,  // float32
    row: Vec<i32>,
    tile: Vec<i32>,
    code: Vec<u8>,
    groups: Vec<(i32, i32, usize)>,
    /// first transition and number of them, and the verdict, of every action
    actions: Vec<(usize, usize, f32)>,
    row_actions: Vec<usize>,
}

/// The value tables' rows are consecutive: a transition's codes of its 39 states, then of the 34 tiles in each segment.
fn segment_start(code_count: u8, s: usize) -> usize {
    code_count as usize + segment::ROWS[..s].iter().sum::<usize>()
}

impl Head4 {
    /// Collect the blocks' rows; returns (transitions, attention groups).
    pub fn prepare(&mut self, cfg: &Config, blocks: &[&[u8]]) -> Res<(usize, usize)> {
        let Head4 { category, scalar, exact, row, tile, code, groups, actions, row_actions } = self;
        [category, scalar, exact, code].into_iter().for_each(|x| x.clear());
        [row, tile].into_iter().for_each(|x| x.clear());
        (groups.clear(), actions.clear(), row_actions.clear());
        let (w, cw) = (cfg.widths[8], cfg.widths[10]);
        if cw != V4::CODES {
            return Err("not the v4 input".into());
        }
        let mut row0 = 0;
        for block in blocks {
            let b = Block::parse(block, &cfg.widths)?;
            let t0 = self.row.len();
            self.category.resize((t0 + b.tr[b.rows]) * w, 0);
            cfg.packs[4].copy(b.regions[8], &mut self.category[t0 * w..])?;
            self.scalar.extend_from_slice(b.regions[9]);
            self.exact.extend_from_slice(b.regions[11]);
            for cat in b.regions[8].chunks_exact(w) {
                let tile = if cat[cfg.call_discard] > 0 { cat[cfg.call_discard] } else { cat[cfg.main_tile] };
                if tile as usize > TILES {
                    return Err("transition tile out of range".into());
                }
                self.tile.push(tile as i32);
            }
            // codes become rows of one table: the fixed tokens' codes, then the segments'
            for codes in b.regions[10].chunks_exact(cw) {
                let (fixed, tiles) = codes.split_at(FIXED_TOKENS);
                if fixed.iter().any(|&c| c >= cfg.code_count) {
                    return Err(format!("TRANSITION_CODE has a code >= {}", cfg.code_count));
                }
                self.code.extend_from_slice(fixed);
                for (s, part) in tiles.chunks_exact(TILES).enumerate() {
                    if part.iter().any(|&c| c as usize >= segment::ROWS[s]) {
                        return Err(format!("a code of segment {s} is out of range"));
                    }
                    let start = segment_start(cfg.code_count, s) as u8;
                    self.code.extend(part.iter().map(|&c| start + c));
                }
            }
            for r in 0..b.rows {
                let (first, n) = (t0 + b.tr[r], b.tr[r + 1] - b.tr[r]);
                self.row.extend(std::iter::repeat_n((row0 + r) as i32, n));
                self.groups.extend((0..n).step_by(GROUP).map(|i| ((row0 + r) as i32, (first + i) as i32, GROUP.min(n - i))));
                let count = b.ac[r + 1] - b.ac[r];
                for a in 0..count {
                    let (_, start, n) = b.transitions(r, a)?;
                    self.actions.push((first + start, n, f32_at(b.verdicts, b.ac[r] + a)));
                }
                self.row_actions.push(count);
            }
            row0 += b.rows;
        }
        Ok((self.row.len(), self.groups.len()))
    }

    /// The prepared rows as the head graph's inputs for `tb` transitions in `kb` groups (`v4.head_layout`).
    pub fn write(&self, tb: usize, kb: usize, dst: &mut [u8]) -> Res<()> {
        let t = self.row.len();
        if t == 0 || t > tb || self.groups.len() > kb {
            return Err(format!("{t} transitions in {} groups do not fit {tb} in {kb}", self.groups.len()));
        }
        let mut arr = Arrays::new(dst)?;
        for x in [&self.category, &self.scalar, &self.exact] {
            put(arr.bytes(tb * (x.len() / t))?, x);
        }
        put(arr.i32(tb)?, &self.row);
        put(arr.i32(tb)?, &self.tile);
        put(arr.bytes(tb * V4::CODES)?, &self.code);
        write_groups(&self.groups, arr.i32(kb)?, arr.i32(kb * GROUP)?, arr.i32(tb)?);
        arr.end()
    }

    /// The value of every action, row after row (`Encoding.answer`, `AgariOrder.clamp`). `values`: every network's transition
    /// values one after the other, `tb` each.
    pub fn scores(&self, values: &[f32], tb: usize) -> Res<Vec<f32>> {
        let t = self.row.len();
        if tb < t || values.is_empty() || values.len() % tb != 0 {
            return Err("fewer network values than transitions".into());
        }
        let networks = values.len() / tb;
        if values.chunks_exact(tb).any(|v| v[..t].iter().any(|x| !x.is_finite())) {
            return Err("epsilon: the network returned non-finite values".into());
        }
        let mix = |v: &[f32]| -> f32 {
            if let [one] = v {
                return *one;
            }
            let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let weight = |x: f32| ((x as f64 - top) / TEMPERATURE).exp();
            (v.iter().map(|&x| weight(x) * x as f64).sum::<f64>() / v.iter().map(|&x| weight(x)).sum::<f64>()) as f32
        };
        let mut out: Vec<f32> = self
            .actions
            .iter()
            .map(|&(first, n, _)| {
                let sum: f64 = values.chunks_exact(tb).map(|v| mix(&v[first..first + n]) as f64).sum();
                (sum / networks as f64) as f32
            })
            .collect();
        let mut first = 0;
        for &n in &self.row_actions {
            let (row, verdicts) = (&mut out[first..first + n], &self.actions[first..first + n]);
            first += n;
            let Some(win) = verdicts.iter().position(|v| v.2 != 0.0) else { continue };
            let others = row.iter().enumerate().filter(|&(a, _)| a != win).map(|(_, &x)| x);
            row[win] = if verdicts[win].2 > 0.0 {
                row[win].max(others.fold(f32::NEG_INFINITY, f32::max).next_up().min(f32::MAX))
            } else {
                row[win].min(others.fold(f32::INFINITY, f32::min).next_down().max(-f32::MAX))
            };
        }
        Ok(out)
    }

    /// The best action of every row, the lowest index on ties.
    pub fn picks(&self, scores: &[f32]) -> Vec<i64> {
        let mut rest = scores;
        let pick = |&n: &usize| {
            let (row, tail) = rest.split_at(n);
            rest = tail;
            (1..n).fold(0, |best, a| if row[a] > row[best] { a } else { best }) as i64
        };
        self.row_actions.iter().map(pick).collect()
    }

    pub fn row_actions(&self) -> &[usize] {
        &self.row_actions
    }
}

/// How to cut rows sorted by event count into replays: [(r0, r1)] covering all of them, the cheapest by `cost(rows, r1)`
/// seconds. `sizes`: the row buckets, ascending multiples of the first. Every replay but the first fills a bucket exactly.
pub fn split(rows: usize, sizes: &[usize], cost: impl Fn(usize, usize) -> f64) -> Vec<(usize, usize)> {
    let unit = sizes[0];
    let m = rows.div_ceil(unit); // cuts at rows - k * unit
    let at = |j: usize| rows.saturating_sub(unit * (m - j));
    let mut best = vec![(0.0, 0); m + 1]; // (cost of the rows before cut j, the cut before it)
    for j in 1..=m {
        best[j] = (f64::INFINITY, 0);
        for &size in sizes {
            let k = size / unit;
            let total = best[j.saturating_sub(k)].0 + cost(size, at(j));
            if total < best[j].0 {
                best[j] = (total, j.saturating_sub(k));
            }
            if k >= j {
                break; // the first replay: a bucket with rows to spare
            }
        }
    }
    let (mut out, mut j) = (Vec::new(), m);
    while j > 0 {
        out.push((at(best[j].1), at(j)));
        j = best[j].1;
    }
    out.reverse();
    out
}

/// Events of every row of a merged block.
pub fn row_events(block: &[u8], widths: &[usize; TENSORS.len()]) -> Res<Vec<i64>> {
    let b = Block::parse(block, widths)?;
    debug_assert_eq!(b.meta.len(), 4 * META * b.rows);
    Ok(b.ev.windows(2).map(|x| (x[1] - x[0]) as i64).collect())
}
