// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/input/InputWriter.java` (with its `TokenWriter`) for the one-row batch the service encodes, and of
//! `EpsilonService.Encoder.block` (java/oracle/EpsilonService.java): the raw view block of docs/encoding-format.md.
//!
//! `BatchPlan` / `HostBatch` lay a multi-row batch out in one aligned blob; a one-row plan puts every row offset at 0
//! and `block` copies each tensor's region out unpadded, so this writer keeps each tensor in its own buffer and
//! concatenates them in `Tensor` order.
use super::schema::{
    bf16, discard_exact, key_block, layouts, scalar, tensor_width, Axis, Coding, TokenLayout, ACTION_COLUMNS, ACTION_EXACTS,
    FIXED_TOKENS, MAX_EVENT_TOKENS, MAX_LEGAL_ACTIONS, MAX_TRANSITIONS, ROW_COLUMNS, SEATS, TENSORS, TILES,
};
use crate::engine::DecisionKind;

type Res<T> = Result<T, String>;

const NONE: i32 = -1;

/// `InputWriter.TokenWriter`: the category bytes of one token type, written field by field.
pub struct TokenWriter {
    layout: &'static TokenLayout,
    draft: Vec<u8>,
    capacity: usize,
    tokens: usize,
    base: usize,
}

impl TokenWriter {
    fn new(layout: &'static TokenLayout, capacity: usize) -> TokenWriter {
        TokenWriter { layout, draft: vec![0; capacity * layout.width], capacity, tokens: 0, base: 0 }
    }

    fn open(&mut self, tokens: usize) -> Res<()> {
        if tokens > self.capacity {
            return Err(format!("too many tokens: {tokens}"));
        }
        self.tokens = tokens;
        self.draft[..tokens * self.layout.width].fill(0);
        self.base = 0;
        Ok(())
    }

    fn at(&mut self, token: usize) -> Res<&mut TokenWriter> {
        if token >= self.tokens {
            return Err(format!("Index {token} out of bounds for length {}", self.tokens));
        }
        self.base = token * self.layout.width;
        Ok(self)
    }

    fn column(&self, field: usize, index: Option<usize>, expected: Coding) -> Res<usize> {
        let spec = &self.layout.fields[field];
        let ok = match index {
            None => spec.repeats == 1 && spec.coding == expected,
            Some(_) => spec.coding == expected,
        };
        if !ok {
            return Err(format!(
                "{} is a {} field with {} repeats, written as {}",
                spec.name,
                spec.coding.name(),
                spec.repeats,
                expected.name()
            ));
        }
        let index = index.unwrap_or(0);
        if index >= spec.repeats as usize {
            return Err(format!("Index {index} out of bounds for length {}", spec.repeats));
        }
        Ok(self.layout.first_column[field] + index)
    }

    fn checked_count(&self, field: usize, index: usize, value: i32) -> Res<u8> {
        let spec = &self.layout.fields[field];
        if value < 0 || value > spec.vocabulary - 1 {
            return Err(format!("{}.{}[{index}] out of range: {value}", self.layout.name, spec.name));
        }
        Ok(value as u8)
    }

    pub fn flag(&mut self, field: usize, value: bool) -> Res<()> {
        let c = self.column(field, None, Coding::Flag)?;
        self.draft[self.base + c] = value as u8;
        Ok(())
    }
    pub fn count(&mut self, field: usize, value: i32) -> Res<()> {
        let c = self.column(field, None, Coding::Count)?;
        self.draft[self.base + c] = self.checked_count(field, 0, value)?;
        Ok(())
    }
    pub fn count_at(&mut self, field: usize, index: usize, value: i32) -> Res<()> {
        let c = self.column(field, Some(index), Coding::Count)?;
        self.draft[self.base + c] = self.checked_count(field, index, value)?;
        Ok(())
    }
    /// `id`: `Ids.index(value, kinds)`, 0 for a negative value.
    pub fn id(&mut self, field: usize, value: i32) -> Res<()> {
        let c = self.column(field, None, Coding::Id)?;
        let kinds = self.layout.fields[field].vocabulary - 1;
        if value >= kinds {
            return Err(format!("Index {value} out of bounds for length {kinds}"));
        }
        self.draft[self.base + c] = if value < 0 { 0 } else { (value + 1) as u8 };
        Ok(())
    }
    /// `value`: an enum by ordinal (-1 is `null`).
    pub fn value(&mut self, field: usize, ordinal: i32) -> Res<()> {
        let c = self.column(field, None, Coding::Enum)?;
        self.draft[self.base + c] = self.checked_enum(field, ordinal)?;
        Ok(())
    }
    pub fn value_at(&mut self, field: usize, index: usize, ordinal: i32) -> Res<()> {
        let c = self.column(field, Some(index), Coding::Enum)?;
        self.draft[self.base + c] = self.checked_enum(field, ordinal)?;
        Ok(())
    }
    fn checked_enum(&self, field: usize, ordinal: i32) -> Res<u8> {
        let spec = &self.layout.fields[field];
        let id = super::schema::ids_of(ordinal);
        if id >= spec.vocabulary {
            return Err(format!("{} does not take ordinal {ordinal}", spec.name));
        }
        Ok(id as u8)
    }

    fn bytes(&self, tokens: usize) -> &[u8] {
        &self.draft[..tokens * self.layout.width]
    }
}

/// `InputWriter` bound to the only row of a one-row batch.
pub struct InputWriter {
    pub round: TokenWriter,
    pub seat: TokenWriter,
    pub tile: TokenWriter,
    pub event: TokenWriter,
    pub transition: TokenWriter,
    relation: TokenWriter,
    round_scalars: [u16; 1],
    seat_scalars: [u16; SEATS * 2],
    event_scalars: Vec<u16>,
    transition_scalars: Vec<u16>,
    codes: Vec<u8>,
    keys_written: Vec<u64>,
    discard_exact: Vec<f32>,
    action_exact: Vec<f32>,
    action_columns: Vec<i32>,
    row_columns: [i32; ROW_COLUMNS],
    prior_shanten: Vec<f32>,
    prior_ukeire: Vec<f32>,
    events: usize,
    transitions: usize,
    actions: usize,
    actions_written: u64,
    bound: bool,
}

const TRANSITION_SCALARS: usize = scalar::TRANSITION_SCALES.len();
const ALL_KEYS: u64 = (1 << key_block::KEYS) - 1;

impl Default for InputWriter {
    fn default() -> Self {
        let l = layouts();
        InputWriter {
            round: TokenWriter::new(&l.round, 1),
            seat: TokenWriter::new(&l.seat, SEATS),
            tile: TokenWriter::new(&l.tile, TILES),
            event: TokenWriter::new(&l.event, MAX_EVENT_TOKENS),
            transition: TokenWriter::new(&l.transition, MAX_TRANSITIONS),
            relation: TokenWriter::new(&l.relation, FIXED_TOKENS + MAX_EVENT_TOKENS),
            round_scalars: [0; 1],
            seat_scalars: [0; SEATS * 2],
            event_scalars: vec![0; MAX_EVENT_TOKENS],
            transition_scalars: vec![0; MAX_TRANSITIONS * TRANSITION_SCALARS],
            codes: vec![0; MAX_TRANSITIONS * key_block::KEYS],
            keys_written: vec![0; MAX_TRANSITIONS],
            discard_exact: vec![0.0; MAX_TRANSITIONS * discard_exact::COUNT],
            action_exact: vec![0.0; MAX_LEGAL_ACTIONS * ACTION_EXACTS],
            action_columns: vec![0; MAX_LEGAL_ACTIONS * ACTION_COLUMNS],
            row_columns: [0; ROW_COLUMNS],
            prior_shanten: vec![0.0; MAX_LEGAL_ACTIONS],
            prior_ukeire: vec![0.0; MAX_LEGAL_ACTIONS],
            events: 0,
            transitions: 0,
            actions: 0,
            actions_written: 0,
            bound: false,
        }
    }
}

fn check(index: usize, length: usize) -> Res<usize> {
    if index >= length {
        return Err(format!("Index {index} out of bounds for length {length}"));
    }
    Ok(index)
}

fn finite(value: f32) -> Res<f32> {
    if !value.is_finite() {
        return Err(format!("exact value is not finite: {value}"));
    }
    Ok(value)
}

impl InputWriter {
    /// `bind`: opens the row (`BatchPlan.add` of the observation: its public events, transitions and actions).
    pub fn bind(&mut self, events: usize, transitions: usize, actions: usize) -> Res<()> {
        if actions > MAX_LEGAL_ACTIONS {
            return Err("row does not fit".into());
        }
        self.events = events;
        self.transitions = transitions;
        self.actions = actions;
        self.round.open(1)?;
        self.seat.open(SEATS)?;
        self.tile.open(TILES)?;
        self.event.open(events)?;
        self.transition.open(transitions)?;
        self.relation.open(FIXED_TOKENS + events)?;
        self.round_scalars = [0; 1];
        self.seat_scalars = [0; SEATS * 2];
        self.event_scalars[..events].fill(0);
        self.transition_scalars[..transitions * TRANSITION_SCALARS].fill(0);
        self.keys_written[..transitions].fill(0);
        self.discard_exact[..transitions * discard_exact::COUNT].fill(0.0);
        self.action_exact[..actions * ACTION_EXACTS].fill(0.0);
        self.prior_shanten[..actions].fill(0.0);
        self.prior_ukeire[..actions].fill(0.0);
        self.actions_written = 0;
        self.bound = true;
        Ok(())
    }

    pub fn round(&mut self) -> Res<&mut TokenWriter> {
        self.round.at(0)
    }
    pub fn seat(&mut self, relative_seat: usize) -> Res<&mut TokenWriter> {
        self.seat.at(relative_seat)
    }
    pub fn tile(&mut self, canonical_tile: usize) -> Res<&mut TokenWriter> {
        self.tile.at(canonical_tile)
    }
    pub fn event(&mut self, position: usize) -> Res<&mut TokenWriter> {
        self.event.at(position)
    }
    pub fn transition(&mut self, transition: usize) -> Res<&mut TokenWriter> {
        self.transition.at(transition)
    }
    /// The relation token of a round, seat, tile or event token.
    pub fn relation(&mut self, axis: Axis, index: usize) -> Res<&mut TokenWriter> {
        let (start, count) = match axis {
            Axis::Row => (0, 1),
            Axis::Seat => (1, SEATS),
            Axis::Tile => (1 + SEATS, TILES),
            Axis::Event => (FIXED_TOKENS, self.events),
            _ => return Err(format!("not a token type: {axis:?}")),
        };
        self.relation.at(start + check(index, count)?)
    }

    pub fn round_scalar(&mut self, value: f32) -> Res<()> {
        self.round_scalars[0] = bf16(value / scalar::ROUND_WALL)?;
        Ok(())
    }
    pub fn seat_scalar(&mut self, relative_seat: usize, field: usize, value: f32) -> Res<()> {
        self.seat_scalars[check(relative_seat, SEATS)? * 2 + field] = bf16(value / scalar::SEAT_SCALES[field])?;
        Ok(())
    }
    pub fn event_scalar(&mut self, position: usize, value: f32) -> Res<()> {
        self.event_scalars[check(position, self.events)?] = bf16(value / scalar::EVENT_AGE)?;
        Ok(())
    }
    pub fn transition_scalar(&mut self, transition: usize, field: usize, value: f32) -> Res<()> {
        self.transition_scalars[check(transition, self.transitions)? * TRANSITION_SCALARS + field] =
            bf16(value / scalar::TRANSITION_SCALES[field])?;
        Ok(())
    }
    pub fn discard_exact(&mut self, transition: usize, field: usize, value: f32) -> Res<()> {
        self.discard_exact[check(transition, self.transitions)? * discard_exact::COUNT + field] =
            finite(value / discard_exact::SCALES[field])?;
        Ok(())
    }
    /// A `WinExact` or `RiichiExact` value (`scale` is the field's).
    pub fn action_exact(&mut self, action: usize, field: usize, value: f32, scale: f32) -> Res<()> {
        self.action_exact[check(action, self.actions)? * ACTION_EXACTS + field] = finite(value / scale)?;
        Ok(())
    }

    /// `codes`: one key block of a transition's key codes.
    pub fn codes(&mut self, transition: usize, first_key: usize, block_codes: &[u8]) -> Res<()> {
        let at = check(transition, self.transitions)? * key_block::KEYS + first_key;
        self.codes[at..at + block_codes.len()].copy_from_slice(block_codes);
        self.keys_written[transition] |= ((1u64 << block_codes.len()) - 1) << first_key;
        Ok(())
    }

    pub fn action(&mut self, action: usize, role: i32, first_transition: usize, count: usize, base: i32, representative: usize) -> Res<()> {
        let at = check(action, self.actions)? * ACTION_COLUMNS;
        check(first_transition, self.transitions)?;
        if first_transition + count > self.transitions {
            return Err(format!("Range [{first_transition}, {first_transition} + {count}) out of bounds for length {}", self.transitions));
        }
        let columns = &mut self.action_columns[at..at + ACTION_COLUMNS];
        columns[0] = 0;
        columns[1] = first_transition as i32;
        columns[2] = count as i32;
        columns[3] = role;
        columns[4] = if base == NONE { NONE } else { check(base as usize, self.actions)? as i32 };
        columns[5] = check(representative, self.actions)? as i32;
        self.actions_written |= 1 << action;
        Ok(())
    }

    pub fn prior(&mut self, action: usize, shanten: f32, ukeire: f32) -> Res<()> {
        self.prior_shanten[check(action, self.actions)?] = shanten;
        self.prior_ukeire[action] = ukeire;
        Ok(())
    }
    pub fn prior_shanten(&self, action: usize) -> f32 {
        self.prior_shanten[action]
    }
    pub fn prior_ukeire(&self, action: usize) -> f32 {
        self.prior_ukeire[action]
    }

    /// `commit`: checks the row is complete and fills its row columns.
    pub fn commit(&mut self, kind: DecisionKind) -> Res<()> {
        if !self.bound {
            return Err("writer is not bound to a row".into());
        }
        for index in 0..self.transitions {
            if self.keys_written[index] != ALL_KEYS {
                return Err(format!("transition {index} lacks key codes"));
            }
        }
        if self.actions_written != (1u64 << self.actions) - 1 {
            return Err(format!("actions lack index columns: {}", self.actions_written));
        }
        self.row_columns = [0, self.events as i32, 0, self.actions as i32, 0, self.transitions as i32, kind.ordinal()];
        self.bound = false;
        Ok(())
    }

    pub fn events(&self) -> usize {
        self.events
    }
    pub fn transitions(&self) -> usize {
        self.transitions
    }
    pub fn actions(&self) -> usize {
        self.actions
    }

    /// The tensor regions of the committed row, in `Tensor` order (each `count(axis) * width * element` bytes).
    pub fn regions(&self, out: &mut Vec<u8>) {
        let start = out.len();
        let (e, t, a) = (self.events, self.transitions, self.actions);
        out.extend_from_slice(self.round.bytes(1));
        put_u16(out, &self.round_scalars);
        out.extend_from_slice(self.seat.bytes(SEATS));
        put_u16(out, &self.seat_scalars);
        out.extend_from_slice(self.tile.bytes(TILES));
        out.extend_from_slice(self.event.bytes(e));
        put_u16(out, &self.event_scalars[..e]);
        out.extend_from_slice(self.relation.bytes(FIXED_TOKENS + e));
        out.extend_from_slice(self.transition.bytes(t));
        put_u16(out, &self.transition_scalars[..t * TRANSITION_SCALARS]);
        out.extend_from_slice(&self.codes[..t * key_block::KEYS]);
        put_f32(out, &self.discard_exact[..t * discard_exact::COUNT]);
        put_i32(out, &self.action_columns[..a * ACTION_COLUMNS]);
        put_f32(out, &self.action_exact[..a * ACTION_EXACTS]);
        put_i32(out, &self.row_columns);
        debug_assert_eq!(out.len() - start, self.region_bytes());
    }

    fn region_bytes(&self) -> usize {
        TENSORS
            .iter()
            .enumerate()
            .map(|(i, &(_, axis, bytes))| {
                let count = match axis {
                    Axis::Row => 1,
                    Axis::Seat => SEATS,
                    Axis::Tile => TILES,
                    Axis::Event => self.events,
                    Axis::Token => FIXED_TOKENS + self.events,
                    Axis::Transition => self.transitions,
                    Axis::Action => self.actions,
                };
                count * tensor_width(i) * bytes
            })
            .sum()
    }
}

fn put_u16(out: &mut Vec<u8>, values: &[u16]) {
    let start = out.len();
    out.resize(start + 2 * values.len(), 0);
    for (c, v) in out[start..].chunks_exact_mut(2).zip(values) {
        c.copy_from_slice(&v.to_le_bytes());
    }
}
fn put_i32(out: &mut Vec<u8>, values: &[i32]) {
    let start = out.len();
    out.resize(start + 4 * values.len(), 0);
    for (c, v) in out[start..].chunks_exact_mut(4).zip(values) {
        c.copy_from_slice(&v.to_le_bytes());
    }
}
fn put_f32(out: &mut Vec<u8>, values: &[f32]) {
    let start = out.len();
    out.resize(start + 4 * values.len(), 0);
    for (c, v) in out[start..].chunks_exact_mut(4).zip(values) {
        c.copy_from_slice(&v.to_le_bytes());
    }
}

/// `java.util.zip.CRC32` (IEEE 802.3, reflected), via `crc32fast` (table-free SIMD where available).
pub struct Crc32(crc32fast::Hasher);

impl Crc32 {
    pub fn new() -> Crc32 {
        Crc32(crc32fast::Hasher::new())
    }
    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
    pub fn value(&self) -> u32 {
        self.0.clone().finalize()
    }
}

impl Default for Crc32 {
    fn default() -> Self {
        Crc32::new()
    }
}

/// `EncodeViews` meta columns (docs/encoding-format.md).
pub const META_COLUMNS: usize = 15;
const META_EVENT_START: usize = 11;
const META_CRC: usize = 12;
const CHOICE_UNOBSERVED: i32 = 2;

/// `Encoder.block`: the committed row as a raw one-decision view block. `codes` are the legal actions' `toIndex`;
/// the replay-only meta columns are UNOBSERVED / -1 and crc32 covers the regions, the meta columns except event_start
/// and crc32, then the codes and priors.
pub fn view_block(
    writer: &InputWriter,
    seat: i32,
    kind: DecisionKind,
    cause_event: i32,
    round_index: i32,
    honba: i32,
    codes: &[i32],
) -> Res<Vec<u8>> {
    let (e, t, a) = (writer.events(), writer.transitions(), writer.actions());
    if a != codes.len() {
        return Err(format!("encoded {a} actions for {}", codes.len()));
    }
    let mut regions = Vec::with_capacity(1 << 16);
    writer.regions(&mut regions);
    let mut tail = Vec::with_capacity(12 * a);
    put_i32(&mut tail, codes);
    for x in 0..a {
        tail.extend_from_slice(&writer.prior_shanten(x).to_le_bytes());
    }
    for x in 0..a {
        tail.extend_from_slice(&writer.prior_ukeire(x).to_le_bytes());
    }
    let mut row: [i32; META_COLUMNS] =
        [seat, kind.ordinal(), CHOICE_UNOBSERVED, -1, cause_event, -1, round_index, honba, e as i32, t as i32, a as i32, 0, 0, -1, cause_event];
    let mut crc = Crc32::new();
    crc.update(&regions);
    for (c, &v) in row.iter().enumerate() {
        if c != META_EVENT_START && c != META_CRC {
            crc.update(&v.to_le_bytes());
        }
    }
    crc.update(&tail);
    row[META_CRC] = crc.value() as i32;
    let mut out = Vec::with_capacity(4 * (4 + META_COLUMNS) + regions.len() + tail.len());
    put_i32(&mut out, &[1, t as i32, a as i32, e as i32]);
    put_i32(&mut out, &row);
    out.extend_from_slice(&regions);
    out.extend_from_slice(&tail);
    Ok(out)
}

/// Several one-decision view blocks (`view_block`) as one block of `D = blocks.len()` decisions, laid out exactly as a
/// shard's multi-decision block (docs/encoding-format.md): the meta rows in order with `event_start` = the decision's
/// first event, every tensor region concatenated over the decisions (RELATION: all fixed tokens, then all event
/// tokens), then all codes, all prior_shanten, all prior_ukeire. The per-decision crc32 is unchanged (it does not
/// cover event_start).
struct BlockParts<'a> {
    t: usize,
    a: usize,
    e: usize,
    meta: &'a [u8],
    regions: [(&'a [u8], &'a [u8]); TENSORS.len()], // (main part, RELATION event part)
    tail: [&'a [u8]; 3],                            // codes, prior_shanten, prior_ukeire
}

fn parse_one_block<'a>(b: &'a [u8], caller: &str) -> Res<BlockParts<'a>> {
    use super::schema::{tensor_width, Axis, FIXED_TOKENS, SEATS, TENSORS, TILES};
    let rd = |o: usize| -> Res<usize> {
        let v = i32::from_le_bytes(b.get(o..o + 4).ok_or("short block")?.try_into().unwrap());
        usize::try_from(v).map_err(|_| format!("negative count {v} in a view block"))
    };
    if rd(0)? != 1 {
        return Err(format!("{caller} needs one-decision blocks"));
    }
    let (t, a, e) = (rd(4)?, rd(8)?, rd(12)?);
    let mut pos: usize = 16;
    let mut take = |n: usize| -> Res<&'a [u8]> {
        let end = pos.checked_add(n).ok_or("block length overflow")?;
        let r = b.get(pos..end).ok_or("short block")?;
        pos = end;
        Ok(r)
    };
    let meta = take(4 * META_COLUMNS)?;
    let mut regions = [(&[][..], &[][..]); TENSORS.len()];
    for (i, &(_, axis, bytes)) in TENSORS.iter().enumerate() {
        let row = tensor_width(i) * bytes;
        let count = match axis {
            Axis::Row => 1,
            Axis::Seat => SEATS,
            Axis::Tile => TILES,
            Axis::Event => e,
            Axis::Token => FIXED_TOKENS,
            Axis::Transition => t,
            Axis::Action => a,
        };
        let main = take(count.checked_mul(row).ok_or("block region overflow")?)?;
        let extra = if axis == Axis::Token {
            take(e.checked_mul(row).ok_or("block region overflow")?)?
        } else {
            &[][..]
        };
        regions[i] = (main, extra);
    }
    let tail = [take(4 * a)?, take(4 * a)?, take(4 * a)?];
    if pos != b.len() {
        return Err(format!("view block has {} trailing bytes", b.len() - pos));
    }
    Ok(BlockParts { t, a, e, meta, regions, tail })
}

pub fn merge_blocks(blocks: &[Vec<u8>]) -> Res<Vec<u8>> {
    use super::schema::{Axis, TENSORS};
    let (mut st, mut sa, mut se) = (0usize, 0usize, 0usize);
    let mut parts = Vec::with_capacity(blocks.len());
    for b in blocks {
        let p = parse_one_block(b, "merge_blocks")?;
        st += p.t;
        sa += p.a;
        se += p.e;
        parts.push(p);
    }
    let total: usize = blocks.iter().map(|b| b.len()).sum::<usize>() - 16 * blocks.len() + 16;
    let mut out = Vec::with_capacity(total);
    put_i32(&mut out, &[blocks.len() as i32, st as i32, sa as i32, se as i32]);
    let mut first_event = 0usize;
    for p in &parts {
        let start = out.len();
        out.extend_from_slice(p.meta);
        out[start + 4 * META_EVENT_START..start + 4 * META_EVENT_START + 4].copy_from_slice(&(first_event as i32).to_le_bytes());
        first_event += p.e;
    }
    for (i, &(_, axis, _)) in TENSORS.iter().enumerate() {
        for p in &parts {
            out.extend_from_slice(p.regions[i].0);
        }
        if axis == Axis::Token {
            for p in &parts {
                out.extend_from_slice(p.regions[i].1);
            }
        }
    }
    for k in 0..3 {
        for p in &parts {
            out.extend_from_slice(p.tail[k]);
        }
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Metadata for a batch written directly into a native `BatchPlan`-aligned buffer.
pub struct PackedBatchInfo {
    pub rows: usize,
    pub events: usize,
    pub transitions: usize,
    pub actions: usize,
    pub bytes: usize,
    pub sections: [usize; TENSORS.len()],
    pub row_first_action: Vec<i32>,
    pub row_actions: Vec<i32>,
}

/// Packs 1-row view blocks directly into a 256-byte-aligned native `BatchPlan` host buffer (`dst[..cap]`).
/// `RELATION` is laid out as `[round R | seats 4R | tiles 34R | events E]`; `ROW_COLUMN` and `ACTION_COLUMN` are rebased.
///
/// # Safety
/// `dst` must be valid for writes of `cap` bytes and must not alias any block in `blocks`.
pub unsafe fn pack_blocks_into(blocks: &[Vec<u8>], dst: *mut u8, cap: usize) -> Res<PackedBatchInfo> {
    use super::schema::{tensor_width, Axis, ACTION_COLUMNS, FIXED_TOKENS, SEATS, TENSORS, TILES};
    const ALIGN: usize = 256;
    const RELATION_IDX: usize = 7;
    const ACTION_COL_IDX: usize = 12;
    const ROW_COL_IDX: usize = 14;
    const AC_ROW: usize = 0;
    const AC_FIRST_TRANSITION: usize = 1;
    const AC_BASE: usize = 4;
    const AC_REPRESENTATIVE: usize = 5;
    const RC_FIRST_EVENT: usize = 0;
    const RC_FIRST_ACTION: usize = 2;
    const RC_FIRST_TRANSITION: usize = 4;
    debug_assert_eq!(TENSORS[RELATION_IDX].0, "RELATION");
    debug_assert_eq!(TENSORS[ACTION_COL_IDX].0, "ACTION_COLUMN");
    debug_assert_eq!(TENSORS[ROW_COL_IDX].0, "ROW_COLUMN");

    let align_up = |x: usize| (x + ALIGN - 1) & !(ALIGN - 1);
    let n_rows = blocks.len();
    if n_rows == 0 {
        return Err("cannot pack empty block list".into());
    }
    if dst.is_null() {
        return Err("null destination buffer".into());
    }
    let mut parts = Vec::with_capacity(n_rows);
    let (mut sum_t, mut sum_a, mut sum_e) = (0usize, 0usize, 0usize);
    for b in blocks {
        let p = parse_one_block(b, "pack_blocks_into")?;
        sum_t = sum_t.checked_add(p.t).ok_or("transition count overflow")?;
        sum_a = sum_a.checked_add(p.a).ok_or("action count overflow")?;
        sum_e = sum_e.checked_add(p.e).ok_or("event count overflow")?;
        parts.push(p);
    }

    let mut row_bytes = [0usize; TENSORS.len()];
    let mut sections = [0usize; TENSORS.len()];
    let mut cursor = 0usize;
    for (i, &(_, axis, bytes)) in TENSORS.iter().enumerate() {
        row_bytes[i] = tensor_width(i) * bytes;
        cursor = align_up(cursor);
        sections[i] = cursor;
        let count = match axis {
            Axis::Row => n_rows,
            Axis::Seat => SEATS * n_rows,
            Axis::Tile => TILES * n_rows,
            Axis::Event => sum_e,
            Axis::Token => FIXED_TOKENS * n_rows + sum_e,
            Axis::Transition => sum_t,
            Axis::Action => sum_a,
        };
        let sec_bytes = count.checked_mul(row_bytes[i]).ok_or("packed batch size overflow")?;
        cursor = cursor.checked_add(sec_bytes).ok_or("packed batch size overflow")?;
    }
    if cursor > cap {
        return Err(format!("packed batch needs {cursor} bytes, buffer holds {cap}"));
    }

    let rel_rb = row_bytes[RELATION_IDX];
    let rel_round_off = sections[RELATION_IDX];
    let rel_seat_off = rel_round_off + n_rows * rel_rb;
    let rel_tile_off = rel_seat_off + SEATS * n_rows * rel_rb;
    let rel_ev_off = rel_tile_off + TILES * n_rows * rel_rb;

    let mut wr_off = sections;
    let (mut ev_cur, mut tr_cur, mut ac_cur) = (0usize, 0usize, 0usize);
    let mut row_first_action = Vec::with_capacity(n_rows);
    let mut row_actions = Vec::with_capacity(n_rows);

    for (r, p) in parts.iter().enumerate() {
        for i in 0..TENSORS.len() {
            if i == RELATION_IDX {
                // RELATION fixed block is [1 round | 4 seats | 34 tiles], followed by p.e events.
                let fixed = p.regions[RELATION_IDX].0;
                std::ptr::copy_nonoverlapping(fixed.as_ptr(), dst.add(rel_round_off + r * rel_rb), rel_rb);
                std::ptr::copy_nonoverlapping(
                    fixed.as_ptr().add(rel_rb),
                    dst.add(rel_seat_off + r * SEATS * rel_rb),
                    SEATS * rel_rb,
                );
                std::ptr::copy_nonoverlapping(
                    fixed.as_ptr().add((1 + SEATS) * rel_rb),
                    dst.add(rel_tile_off + r * TILES * rel_rb),
                    TILES * rel_rb,
                );
                if p.e > 0 {
                    let extra = p.regions[RELATION_IDX].1;
                    std::ptr::copy_nonoverlapping(extra.as_ptr(), dst.add(rel_ev_off + ev_cur * rel_rb), p.e * rel_rb);
                }
            } else {
                let src = p.regions[i].0;
                if !src.is_empty() {
                    let off = wr_off[i];
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(off), src.len());
                    if i == ACTION_COL_IDX {
                        let cols = dst.add(off) as *mut i32;
                        for j in 0..p.a {
                            let row_p = cols.add(j * ACTION_COLUMNS);
                            let row_v = std::ptr::read_unaligned(row_p.add(AC_ROW)) + r as i32;
                            std::ptr::write_unaligned(row_p.add(AC_ROW), row_v);
                            let ft = std::ptr::read_unaligned(row_p.add(AC_FIRST_TRANSITION)) + tr_cur as i32;
                            std::ptr::write_unaligned(row_p.add(AC_FIRST_TRANSITION), ft);
                            let base = std::ptr::read_unaligned(row_p.add(AC_BASE));
                            if base != -1 {
                                std::ptr::write_unaligned(row_p.add(AC_BASE), base + ac_cur as i32);
                            }
                            let rep = std::ptr::read_unaligned(row_p.add(AC_REPRESENTATIVE)) + ac_cur as i32;
                            std::ptr::write_unaligned(row_p.add(AC_REPRESENTATIVE), rep);
                        }
                    } else if i == ROW_COL_IDX {
                        let rc_p = dst.add(off) as *mut i32;
                        std::ptr::write_unaligned(rc_p.add(RC_FIRST_EVENT), ev_cur as i32);
                        std::ptr::write_unaligned(rc_p.add(RC_FIRST_ACTION), ac_cur as i32);
                        std::ptr::write_unaligned(rc_p.add(RC_FIRST_TRANSITION), tr_cur as i32);
                    }
                    wr_off[i] = off + src.len();
                }
            }
        }
        row_first_action.push(ac_cur as i32);
        row_actions.push(p.a as i32);
        ev_cur += p.e;
        tr_cur += p.t;
        ac_cur += p.a;
    }

    Ok(PackedBatchInfo {
        rows: n_rows,
        events: sum_e,
        transitions: sum_t,
        actions: sum_a,
        bytes: cursor,
        sections,
        row_first_action,
        row_actions,
    })
}

#[cfg(test)]
mod tests {
    use super::Crc32;

    #[test]
    fn crc32_is_java_zip_crc32() {
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        assert_eq!(crc.value(), 0xCBF4_3926);
    }
}
