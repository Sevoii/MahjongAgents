// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/input/InputWriter.java` (with its `TokenWriter`) for the one-row batch the service encodes, and of
//! `EpsilonService.Encoder.block` (java/oracle/EpsilonService.java): the raw view block of docs/encoding-format.md.
//!
//! `BatchPlan` / `HostBatch` lay a multi-row batch out in one aligned blob; a one-row plan puts every row offset at 0
//! and `block` copies each tensor's region out unpadded, so this writer keeps each tensor in its own buffer and
//! concatenates them in `Tensor` order.
use super::schema::{
    bf16, discard_exact, key_block, layouts, scalar, segment, tensor_widths, Axis, Coding, EventToken, Format, Generation, RelationToken,
    RoundToken, Token, ACTION_COLUMNS, ACTION_EXACTS, FIXED_TOKENS, MAX_EVENT_TOKENS, MAX_LEGAL_ACTIONS, MAX_TRANSITIONS, ROW_COLUMNS, SEATS, TENSORS, TILES,
};
use crate::engine::DecisionKind;

type Res<T> = Result<T, String>;

const NONE: i32 = -1;

/// The column of `field` (its repeat `index`), which must be coded as `expected`.
#[inline(always)]
fn column<T: Token>(field: usize, index: Option<usize>, expected: Coding) -> Res<usize> {
    let spec = &T::FIELDS[field];
    let repeats = spec.repeats as usize;
    if spec.coding as u8 != expected as u8 || index.is_none() && repeats != 1 {
        return Err(wrong_coding::<T>(field, expected));
    }
    let index = index.unwrap_or(0);
    if index >= repeats {
        return Err(out_of_bounds(index as i32, repeats));
    }
    Ok(T::FIRST[field] + index)
}

/// The byte of a field value: a count as it is; an id or enum ordinal one higher, 0 for a negative one.
#[inline(always)]
fn category<T: Token>(field: usize, value: i32) -> Res<u8> {
    let spec = &T::FIELDS[field];
    // (WIN_FU / WIN_YAKUMAN have theirs computed at run time)
    let vocabulary = if spec.vocabulary == 0 { layouts().transition.fields[field].vocabulary } else { spec.vocabulary };
    let coded = match spec.coding {
        Coding::Flag | Coding::Count | Coding::Level => value,
        Coding::Id | Coding::Enum => value.max(NONE) + 1,
    };
    if coded < 0 || coded >= vocabulary {
        return Err(out_of_range::<T>(field, value));
    }
    Ok(coded as u8)
}

#[cold]
fn wrong_coding<T: Token>(field: usize, expected: Coding) -> String {
    let spec = &T::FIELDS[field];
    format!("{} is a {} field with {} repeats, written as {}", spec.name, spec.coding.name(), spec.repeats, expected.name())
}
#[cold]
fn out_of_bounds(index: i32, length: usize) -> String {
    format!("Index {index} out of bounds for length {length}")
}
#[cold]
fn out_of_range<T: Token>(field: usize, value: i32) -> String {
    format!("{}.{} out of range: {value}", T::NAME, T::FIELDS[field].name)
}

/// One token's category bytes, written field by field.
pub struct TokenRow<'a, T> {
    bytes: &'a mut [u8],
    token: std::marker::PhantomData<T>,
}

impl<'a, T: Token> TokenRow<'a, T> {
    /// `bytes`: the token's `T::WIDTH` columns.
    pub fn new(bytes: &'a mut [u8]) -> Self {
        TokenRow { bytes: &mut bytes[..T::WIDTH], token: std::marker::PhantomData }
    }
    #[inline(always)]
    fn put(&mut self, field: usize, index: Option<usize>, coding: Coding, value: i32) -> Res<()> {
        let c = column::<T>(field, index, coding)?;
        self.bytes[c] = category::<T>(field, value)?;
        Ok(())
    }
    #[inline(always)]
    pub fn flag(&mut self, field: usize, value: bool) -> Res<()> {
        self.put(field, None, Coding::Flag, value as i32)
    }
    #[inline(always)]
    pub fn count(&mut self, field: usize, value: i32) -> Res<()> {
        self.put(field, None, Coding::Count, value)
    }
    #[inline(always)]
    pub fn count_at(&mut self, field: usize, index: usize, value: i32) -> Res<()> {
        self.put(field, Some(index), Coding::Count, value)
    }
    #[inline(always)]
    pub fn flag_at(&mut self, field: usize, index: usize, value: bool) -> Res<()> {
        self.put(field, Some(index), Coding::Flag, value as i32)
    }
    #[inline(always)]
    pub fn level(&mut self, field: usize, value: i32) -> Res<()> {
        self.put(field, None, Coding::Level, value)
    }
    #[inline(always)]
    pub fn level_at(&mut self, field: usize, index: usize, value: i32) -> Res<()> {
        self.put(field, Some(index), Coding::Level, value)
    }
    /// `id`: `Ids.index(value, kinds)`, 0 for a negative value.
    #[inline(always)]
    pub fn id(&mut self, field: usize, value: i32) -> Res<()> {
        self.put(field, None, Coding::Id, value)
    }
    /// `value`: an enum by ordinal (-1 is `null`).
    #[inline(always)]
    pub fn value(&mut self, field: usize, ordinal: i32) -> Res<()> {
        self.put(field, None, Coding::Enum, ordinal)
    }
    #[inline(always)]
    pub fn value_at(&mut self, field: usize, index: usize, ordinal: i32) -> Res<()> {
        self.put(field, Some(index), Coding::Enum, ordinal)
    }
}

/// `InputWriter.TokenWriter`: the category bytes of one token type.
pub struct TokenWriter<T> {
    draft: Vec<u8>,
    tokens: usize,
    token: std::marker::PhantomData<T>,
}

impl<T: Token> TokenWriter<T> {
    fn new(capacity: usize) -> Self {
        TokenWriter { draft: vec![0; capacity * T::WIDTH], tokens: 0, token: std::marker::PhantomData }
    }

    fn open(&mut self, tokens: usize) -> Res<()> {
        self.draft.get_mut(..tokens * T::WIDTH).ok_or_else(|| format!("too many tokens: {tokens}"))?.fill(0);
        self.tokens = tokens;
        Ok(())
    }

    #[inline(always)]
    fn at(&mut self, token: usize) -> Res<TokenRow<'_, T>> {
        if token >= self.tokens {
            return Err(out_of_bounds(token as i32, self.tokens));
        }
        Ok(TokenRow::new(&mut self.draft[token * T::WIDTH..]))
    }

    fn bytes(&self, tokens: usize) -> &[u8] {
        &self.draft[..tokens * T::WIDTH]
    }
}

/// `InputWriter` bound to the only row of a one-row batch.
pub struct InputWriter<F: Format> {
    round: TokenWriter<RoundToken>,
    seat: TokenWriter<F::Seat>,
    tile: TokenWriter<F::Tile>,
    event: TokenWriter<EventToken>,
    transition: TokenWriter<F::Transition>,
    relation: TokenWriter<RelationToken>,
    round_scalars: [u16; 1],
    seat_scalars: [u16; SEATS * 2],
    event_scalars: Vec<u16>,
    /// the age scalars of a full row of events: a shorter row's are its tail (v4: its head)
    ages: Vec<u16>,
    transition_scalars: Vec<u16>,
    codes: Vec<u8>,
    keys_written: Vec<u64>,
    discard_exact: Vec<f32>,
    action_exact: Vec<f32>,
    action_columns: Vec<i32>,
    row_columns: [i32; ROW_COLUMNS],
    /// two numbers per action outside the tensors: v760 the prior's shanten and ukeire; v4 the certified verdict on the
    /// action (`agari.rs`: 1 best, -1 worst, 0 open) and nothing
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

impl<F: Format> Default for InputWriter<F> {
    fn default() -> Self {
        // v760 counts back from the newest event, v4 forward from the round's first
        let age = |at: usize| {
            let age = if F::V4 { at } else { MAX_EVENT_TOKENS - 1 - at };
            bf16(age as f32 / scalar::EVENT_AGE).expect("finite")
        };
        InputWriter {
            round: TokenWriter::new(1),
            seat: TokenWriter::new(SEATS),
            tile: TokenWriter::new(TILES),
            event: TokenWriter::new(MAX_EVENT_TOKENS),
            transition: TokenWriter::new(MAX_TRANSITIONS),
            relation: TokenWriter::new(FIXED_TOKENS + MAX_EVENT_TOKENS),
            round_scalars: [0; 1],
            seat_scalars: [0; SEATS * 2],
            event_scalars: vec![0; MAX_EVENT_TOKENS],
            ages: (0..MAX_EVENT_TOKENS).map(age).collect(),
            transition_scalars: vec![0; MAX_TRANSITIONS * TRANSITION_SCALARS],
            codes: vec![0; MAX_TRANSITIONS * F::CODES],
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

impl<F: Format> InputWriter<F> {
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

    pub fn round(&mut self) -> Res<TokenRow<'_, RoundToken>> {
        self.round.at(0)
    }
    pub fn seat(&mut self, relative_seat: usize) -> Res<TokenRow<'_, F::Seat>> {
        self.seat.at(relative_seat)
    }
    pub fn tile(&mut self, canonical_tile: usize) -> Res<TokenRow<'_, F::Tile>> {
        self.tile.at(canonical_tile)
    }
    pub fn event(&mut self, position: usize) -> Res<TokenRow<'_, EventToken>> {
        self.event.at(position)
    }
    pub fn transition(&mut self, transition: usize) -> Res<TokenRow<'_, F::Transition>> {
        self.transition.at(transition)
    }
    /// The relation token of a round, seat, tile or event token.
    pub fn relation(&mut self, axis: Axis, index: usize) -> Res<TokenRow<'_, RelationToken>> {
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
    /// Every event token, its relation token and its age, ready to be filled.
    pub fn event_rows(&mut self) -> impl Iterator<Item = (&mut [u8; EventToken::WIDTH], &mut [u8; RelationToken::WIDTH])> {
        let n = self.events;
        self.event_scalars[..n].copy_from_slice(if F::V4 { &self.ages[..n] } else { &self.ages[MAX_EVENT_TOKENS - n..] });
        let events = self.event.draft[..n * EventToken::WIDTH].chunks_exact_mut(EventToken::WIDTH);
        let relations = self.relation.draft[FIXED_TOKENS * RelationToken::WIDTH..].chunks_exact_mut(RelationToken::WIDTH);
        events.zip(relations).map(|(e, r)| (e.try_into().expect("width"), r.try_into().expect("width")))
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
        let at = check(transition, self.transitions)? * F::CODES + first_key;
        self.codes[at..at + block_codes.len()].copy_from_slice(block_codes);
        self.keys_written[transition] |= ((1u64 << block_codes.len()) - 1) << first_key;
        Ok(())
    }

    fn segments(&mut self, transition: usize) -> Res<&mut [u8]> {
        let at = check(transition, self.transitions)? * F::CODES;
        Ok(&mut self.codes[at + key_block::KEYS..at + F::CODES])
    }

    /// v4: every segment of a transition in one code per tile. `public`: the digits every transition shares.
    pub fn segment_codes(&mut self, transition: usize, public: &[[u8; TILES]; segment::COUNT], tiles: &[u8; TILES]) -> Res<()> {
        let segments = self.segments(transition)?;
        for (s, (codes, public)) in segments.chunks_exact_mut(TILES).zip(public).enumerate() {
            let digits = match s {
                segment::RIVER => [segment::RIVER_UKEIRE, 0, 0],
                segment::DORA => [segment::DORA_UKEIRE, 0, 0],
                _ => [0, segment::SEAT_WAIT, segment::SEAT_DISCARDED],
            };
            for ((code, &public), &tile) in codes.iter_mut().zip(public).zip(tiles) {
                *code = public + digits[0] * (tile & 1) + digits[1] * (tile >> 1 & 1) + digits[2] * (tile >> 2);
            }
        }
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
    /// v4: the certified verdict on an action.
    pub fn verdict(&mut self, action: usize, verdict: f32) -> Res<()> {
        self.prior_shanten[check(action, self.actions)?] = verdict;
        Ok(())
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
        out.extend_from_slice(&self.codes[..t * F::CODES]);
        put_f32(out, &self.discard_exact[..t * discard_exact::COUNT]);
        put_i32(out, &self.action_columns[..a * ACTION_COLUMNS]);
        put_f32(out, &self.action_exact[..a * ACTION_EXACTS]);
        put_i32(out, &self.row_columns);
        debug_assert_eq!(out.len() - start, self.region_bytes());
    }

    fn region_bytes(&self) -> usize {
        let widths = tensor_widths(if F::V4 { Generation::V4 } else { Generation::V2 });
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
                count * widths[i] * bytes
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
pub fn view_block<F: Format>(
    writer: &InputWriter<F>,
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
    const HEAD: usize = 4 * (4 + META_COLUMNS);
    let regions = writer.region_bytes();
    let mut out = Vec::with_capacity(HEAD + regions + 12 * a);
    let mut row: [i32; META_COLUMNS] =
        [seat, kind.ordinal(), CHOICE_UNOBSERVED, -1, cause_event, -1, round_index, honba, e as i32, t as i32, a as i32, 0, 0, -1, cause_event];
    put_i32(&mut out, &[1, t as i32, a as i32, e as i32]);
    put_i32(&mut out, &row);
    writer.regions(&mut out);
    put_i32(&mut out, codes);
    put_f32(&mut out, &writer.prior_shanten[..a]);
    put_f32(&mut out, &writer.prior_ukeire[..a]);
    let mut crc = Crc32::new();
    crc.update(&out[HEAD..HEAD + regions]);
    let mut covered = Vec::with_capacity(4 * META_COLUMNS);
    for (c, &v) in row.iter().enumerate() {
        if c != META_EVENT_START && c != META_CRC {
            covered.extend_from_slice(&v.to_le_bytes());
        }
    }
    crc.update(&covered);
    crc.update(&out[HEAD + regions..]);
    row[META_CRC] = crc.value() as i32;
    let at = 4 * (4 + META_CRC);
    out[at..at + 4].copy_from_slice(&row[META_CRC].to_le_bytes());
    Ok(out)
}

/// Several one-decision view blocks (`view_block`) as one block of `D = blocks.len()` decisions, laid out exactly as a
/// shard's multi-decision block (docs/encoding-format.md): the meta rows in order with `event_start` = the decision's
/// first event, every tensor region concatenated over the decisions (RELATION: all fixed tokens, then all event
/// tokens), then all codes, all prior_shanten, all prior_ukeire. The per-decision crc32 is unchanged (it does not
/// cover event_start).
pub fn merge_blocks(blocks: &[Vec<u8>], generation: Generation) -> Res<Vec<u8>> {
    let widths = tensor_widths(generation);
    struct Parts<'a> {
        meta: &'a [u8],
        regions: Vec<(&'a [u8], &'a [u8])>, // (main part, RELATION event part)
        tail: [&'a [u8]; 3],                // codes, prior_shanten, prior_ukeire
    }
    let rd = |b: &[u8], o: usize| -> Res<usize> {
        let v = i32::from_le_bytes(b.get(o..o + 4).ok_or("short block")?.try_into().unwrap());
        usize::try_from(v).map_err(|_| format!("negative count {v} in a view block"))
    };
    let (mut st, mut sa, mut se) = (0usize, 0usize, 0usize);
    let mut parts = Vec::with_capacity(blocks.len());
    for b in blocks {
        if rd(b, 0)? != 1 {
            return Err("merge_blocks needs one-decision blocks".into());
        }
        let (t, a, e) = (rd(b, 4)?, rd(b, 8)?, rd(b, 12)?);
        let mut pos = 16;
        let mut take = |n: usize| -> Res<&[u8]> {
            let r = b.get(pos..pos + n).ok_or("short block")?;
            pos += n;
            Ok(r)
        };
        let meta = take(4 * META_COLUMNS)?;
        let mut regions = Vec::with_capacity(TENSORS.len());
        for (i, &(_, axis, bytes)) in TENSORS.iter().enumerate() {
            let row = widths[i] * bytes;
            let count = match axis {
                Axis::Row => 1,
                Axis::Seat => SEATS,
                Axis::Tile => TILES,
                Axis::Event => e,
                Axis::Token => FIXED_TOKENS,
                Axis::Transition => t,
                Axis::Action => a,
            };
            let main = take(count * row)?;
            let extra = if axis == Axis::Token { take(e * row)? } else { &[][..] };
            regions.push((main, extra));
        }
        let tail = [take(4 * a)?, take(4 * a)?, take(4 * a)?];
        if pos != b.len() {
            return Err(format!("view block has {} trailing bytes", b.len() - pos));
        }
        parts.push(Parts { meta, regions, tail });
        st += t;
        sa += a;
        se += e;
    }
    let total: usize = blocks.iter().map(|b| b.len()).sum::<usize>() - 16 * blocks.len() + 16;
    let mut out = Vec::with_capacity(total);
    put_i32(&mut out, &[blocks.len() as i32, st as i32, sa as i32, se as i32]);
    let mut first_event = 0usize;
    for (p, b) in parts.iter().zip(blocks) {
        let start = out.len();
        out.extend_from_slice(p.meta);
        out[start + 4 * META_EVENT_START..start + 4 * META_EVENT_START + 4].copy_from_slice(&(first_event as i32).to_le_bytes());
        first_event += rd(b, 12)?;
    }
    for i in 0..TENSORS.len() {
        for p in &parts {
            out.extend_from_slice(p.regions[i].0);
        }
        if TENSORS[i].1 == Axis::Token {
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
