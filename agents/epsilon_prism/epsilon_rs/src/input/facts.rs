// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of the per-decision tables the tokenizer reads, all from `prism/input/`: `EventTable.java`,
//! `TileCounts.java`, `SuitCanonicalizer.java`, `SeatFacts.java`, `TileSafety.java` and `ScoreLadder.java`; plus
//! `engine/WinPointDeltas.java` and `HanchanProgression.shouldFinishAfterSingleWin`, which they share.
use super::schema::{
    event as ef, Format, pass_grade, public_event, relation as rf, safety as safety_kind, EventToken, RelationToken, Token, MAX_INDICATORS,
    OPEN_SUIT_HONORS, TILES,
};
use super::writer::TokenRow;
use crate::aka_tile_mask;
use crate::engine::projection::{ron_points, rank_by_score_then_seat, tsumo_from_child, tsumo_from_dealer};
use crate::meld::{Meld, MeldKind};
use crate::observe::{EventRecord, Observation};
use crate::tile::{self, M5, NUM_TILE_TYPES, P5, S5, SUIT_HONOR, TERMINAL_OR_HONOR_TYPE_MASK, TILES_PER_TYPE, TILE_TYPES_PER_SUIT, TON};

type Res<T> = Result<T, String>;

const SEATS: usize = 4;
const NONE: i32 = -1;
const MAX_MELDS: usize = 4;
const RIICHI_COST: i32 = 1000;
const SOUTH_END_KYOKU: i32 = 7;
const WEST_END_KYOKU: i32 = 11;
const TOP_THRESHOLD: i32 = 30000;

/// `WinPointDeltas.settleInto`.
pub fn settle_into(base: i32, winner: usize, from: usize, dealer: usize, honba: i32, kyotaku: i32) -> Res<[i32; SEATS]> {
    if base < 1 || honba < 0 || kyotaku < 0 {
        return Err(format!("settlement input out of range: base={base} honba={honba} kyotaku={kyotaku}"));
    }
    let mut deltas = [0; SEATS];
    let dealer_wins = winner == dealer;
    let mut gain = kyotaku * RIICHI_COST;
    if from == winner {
        let from_child = tsumo_from_child(base, dealer_wins) + honba * 100;
        let from_dealer = tsumo_from_dealer(base) + honba * 100;
        for (seat, d) in deltas.iter_mut().enumerate() {
            if seat == winner {
                continue;
            }
            let paid = if seat == dealer { from_dealer } else { from_child };
            *d = -paid;
            gain += paid;
        }
    } else {
        let paid = ron_points(base, dealer_wins) + honba * 300;
        deltas[from] = -paid;
        gain += paid;
    }
    deltas[winner] = gain;
    Ok(deltas)
}

/// `HanchanProgression.shouldFinishAfterSingleWin` (absolute seats).
pub fn should_finish_after_single_win(kyoku: i32, oya: usize, winner: usize, scores: &[i32; SEATS]) -> bool {
    if scores.iter().any(|&s| s < 0) {
        return true;
    }
    if kyoku >= WEST_END_KYOKU {
        return true;
    }
    if kyoku < SOUTH_END_KYOKU {
        return false;
    }
    let top = *scores.iter().max().unwrap();
    if winner != oya {
        return top >= TOP_THRESHOLD;
    }
    // topPlayerIndex: the first seat with the strictly highest score
    let mut top_player = 0;
    for seat in 1..SEATS {
        if scores[seat] > scores[top_player] {
            top_player = seat;
        }
    }
    scores[oya] >= TOP_THRESHOLD && top_player == oya
}

/// `Progression.finishes` of Epsilon v4.0 after `winner`'s win (absolute seats, riichi sticks already paid out): unlike
/// v760's rule, a dealer who wins the last round without leading at 30,000 plays on.
pub fn finishes(kyoku: i32, oya: usize, winner: usize, scores: &[i32; SEATS]) -> bool {
    if scores.iter().any(|&s| s < 0) {
        return true;
    }
    if kyoku < SOUTH_END_KYOKU {
        return false;
    }
    let top = (0..SEATS).fold(0, |top, seat| if scores[seat] > scores[top] { seat } else { top });
    let reached = scores[top] >= TOP_THRESHOLD;
    if winner == oya {
        reached && top == oya
    } else {
        reached || kyoku == WEST_END_KYOKU
    }
}

/// `PublicEvent` of a meld type.
fn meld_event(kind: MeldKind) -> i32 {
    kind.ordinal() + 1
}

/// One event's token: everything but the canonical tiles and the positions, which later events can change.
#[derive(Clone, Copy)]
struct EventRow {
    token: [u8; EventToken::WIDTH],
    author: u8,
    tile: i8,
    /// a meld's called tile (-1: none)
    called_tile: i8,
    link: i32,
}

/// `EventTable`: the public events of O's round, one row each, and the running facts the other tables take from them,
/// plus the token positions with the kan dora pseudo-events. Kept with the stream: a decision reads the new events only.
#[derive(Clone)]
pub struct EventTable {
    round: u64,
    rows: Vec<EventRow>,
    position: Vec<i32>,
    entity: Vec<i32>,
    kan_event: Vec<i32>,
    indicators: i32,
    discards: [i32; SEATS],
    last_discard: [Option<i32>; SEATS],
    riichi_declaration: [Option<i32>; SEATS],
    meld_count: [usize; SEATS],
    melds: [Option<Meld>; SEATS * MAX_MELDS],
    meld_event: [i32; SEATS * MAX_MELDS],
    /// copies of each tile type in rivers and melds
    visible: [i8; NUM_TILE_TYPES],
    aka_seen: i32,
    /// seats that lost nagashi mangan
    broken_nagashi: [bool; SEATS],
    first_meld: [Option<i32>; SUITS],
    first_event: [Option<i32>; SUITS],
    safety: TileSafety,
}

impl Default for EventTable {
    fn default() -> Self {
        EventTable {
            round: 0,
            rows: Vec::new(),
            position: Vec::new(),
            entity: Vec::new(),
            kan_event: Vec::new(),
            indicators: 0,
            discards: [0; SEATS],
            last_discard: [None; SEATS],
            riichi_declaration: [None; SEATS],
            meld_count: [0; SEATS],
            melds: [None; SEATS * MAX_MELDS],
            meld_event: [0; SEATS * MAX_MELDS],
            visible: [0; NUM_TILE_TYPES],
            aka_seen: 0,
            broken_nagashi: [false; SEATS],
            first_meld: [None; SUITS],
            first_event: [None; SUITS],
            safety: TileSafety::default(),
        }
    }
}

impl EventTable {
    /// Reads the events of `o`, an observation in round `round` of this table's stream, that are not in the table yet.
    pub fn load(&mut self, o: &Observation, round: u64) -> Res<()> {
        let n = o.events();
        if self.round != round || self.events() > n {
            *self = EventTable { round, ..Self::default() };
        }
        let known = self.events();
        if known < n {
            if known > 0 {
                self.mark_called(o, known - 1)?;
            }
            for e in known..n {
                self.append(e, o.read_event(e)?)?;
            }
        }
        self.place(o)
    }

    /// The last event the table knew may be a discard that was called since.
    fn mark_called(&mut self, o: &Observation, e: i32) -> Res<()> {
        let EventRecord::Discard { tile, called_by, .. } = o.read_event(e)? else { return Ok(()) };
        let row = &mut self.rows[e as usize];
        if called_by >= 0 && row.token[EventToken::FIRST[ef::CALLED_BY]] == 0 {
            TokenRow::<EventToken>::new(&mut row.token).id(ef::CALLED_BY, called_by)?;
            self.visible[tile as usize] -= 1; // (the meld shows it)
            self.broken_nagashi[row.author as usize] = true;
        }
        Ok(())
    }

    fn append(&mut self, e: i32, record: EventRecord) -> Res<()> {
        let author = record.author();
        let who = author as usize;
        let mut row = EventRow { token: [0; EventToken::WIDTH], author: author as u8, tile: 0, called_tile: -1, link: NONE };
        let mut token = TokenRow::<EventToken>::new(&mut row.token);
        token.id(ef::AUTHOR, author)?;
        token.flag(ef::AUTHOR_IN_RIICHI, self.riichi_declaration[who].is_some())?;
        let tile = match record {
            EventRecord::Discard { tile, aka, tsumogiri, riichi, called_by, .. } => {
                token.value(ef::KIND, public_event::DISCARD)?;
                token.flag(ef::AKA, aka)?;
                token.flag(ef::TSUMOGIRI, tsumogiri)?;
                token.flag(ef::RIICHI_DECLARATION, riichi)?;
                token.id(ef::CALLED_BY, called_by)?;
                token.id(ef::DISCARD_INDEX, self.discards[who])?;
                self.discards[who] += 1;
                self.last_discard[who] = Some(e);
                if riichi {
                    self.riichi_declaration[who].get_or_insert(e);
                }
                if called_by < 0 {
                    self.visible[tile as usize] += 1;
                }
                if aka {
                    self.aka_seen = aka_tile_mask::include_tile(self.aka_seen, tile)?;
                }
                self.broken_nagashi[who] |= called_by >= 0 || TERMINAL_OR_HONOR_TYPE_MASK & 1 << tile == 0;
                self.safety.discard(who, tile, |seat| self.riichi_declaration[seat].is_some());
                self.safety.passed(who, Some(tile), !tsumogiri);
                tile
            }
            EventRecord::Meld { meld, .. } => {
                self.safety.passed(who, None, true);
                let offset = meld.relative_source().player_offset();
                token.value(ef::KIND, meld_event(meld.kind()))?;
                token.id(ef::SOURCE, if offset < 0 { NONE } else { (author + offset) % SEATS as i32 })?;
                token.value(ef::AKA_SOURCE, meld.aka_source().ordinal())?;
                row.called_tile = meld.called_tile_type() as i8;
                row.link = self.append_meld(e, who, meld)?;
                meld.base_tile_type()
            }
        };
        row.tile = tile as i8;
        let suit = tile::suit_of(tile) as usize;
        if suit < SUITS {
            self.first_event[suit].get_or_insert(e);
            if matches!(record, EventRecord::Meld { .. }) {
                self.first_meld[suit].get_or_insert(e);
            }
        }
        self.rows.push(row);
        Ok(())
    }

    /// Returns the event the meld's token links to.
    fn append_meld(&mut self, e: i32, who: usize, created: Meld) -> Res<i32> {
        if created.is_kan() {
            self.kan_event.push(e);
        }
        if created.contains_aka_tile() {
            self.aka_seen = aka_tile_mask::include_tile(self.aka_seen, created.aka_tile_type())?;
        }
        if created.kind() == MeldKind::Kakan {
            self.visible[created.base_tile_type() as usize] += 1;
            let slot = self.pon_slot(who, created.base_tile_type())?;
            self.melds[slot] = Some(created);
            return Ok(self.meld_event[slot]);
        }
        for index in 0..created.size() {
            self.visible[created.tile_at(index)? as usize] += 1;
        }
        if self.meld_count[who] == MAX_MELDS {
            return Err(format!("seat {who} has more than {MAX_MELDS} melds"));
        }
        let slot = who * MAX_MELDS + self.meld_count[who];
        self.meld_count[who] += 1;
        self.melds[slot] = Some(created);
        self.meld_event[slot] = e;
        Ok(if created.kind() == MeldKind::Ankan { NONE } else { e - 1 })
    }

    /// Token positions: every event in order, each kan dora indicator right after the event it was shown at.
    fn place(&mut self, o: &Observation) -> Res<()> {
        self.indicators = o.kan_dora_indicators()?;
        if self.indicators as usize > self.kan_event.len() {
            return Err(format!("{} kan dora indicators for {} kans", self.indicators, self.kan_event.len()));
        }
        if self.indicators == 0 {
            let known = self.position.len() as i32;
            self.position.extend(known..self.events());
            self.entity.extend(known..self.events());
            return Ok(());
        }
        let mut indicator_after = [0i32; MAX_INDICATORS - 1];
        for k in 0..self.indicators as usize {
            indicator_after[k] = o.kan_dora_event(k as i32)?;
            if k > 0 && indicator_after[k] < indicator_after[k - 1] {
                return Err("kan dora indicators are not in public order".into());
            }
        }
        self.entity.clear();
        self.position.clear();
        let mut next = 0usize;
        for e in 0..self.events() {
            self.position.push(self.entity.len() as i32);
            self.entity.push(e);
            while next < self.indicators as usize && indicator_after[next] == e {
                self.entity.push(-1 - next as i32);
                next += 1;
            }
        }
        Ok(())
    }

    /// The event and relation tokens at every position, in order, into `rows`. v4 (`EventColumns`) writes what was known when
    /// the event happened: tiles in their own suits, the caller on the call instead of on the discard, and the author's
    /// riichi and last discard as of the event.
    pub fn write<'a, F: Format>(
        &self,
        o: &Observation,
        suits: &SuitCanonicalizer,
        rows: impl Iterator<Item = (&'a mut [u8; EventToken::WIDTH], &'a mut [u8; RelationToken::WIDTH])>,
    ) -> Res<()> {
        const fn event(field: usize) -> usize {
            EventToken::FIRST[field]
        }
        const fn relation(field: usize) -> usize {
            RelationToken::FIRST[field]
        }
        // ids are one higher than the values, 0 for none; every position fits (`MAX_EVENT_TOKENS` bounds the row)
        let tile_id: [u8; TILES] = std::array::from_fn(|t| if F::V4 { t } else { suits.tile(t as i32) as usize } as u8 + 1);
        let position_id = |e: i32| (self.position(e) + 1) as u8;
        let riichi: [u8; SEATS] = std::array::from_fn(|seat| position_id(self.riichi_declaration(seat)));
        let mut last: [u8; SEATS] = std::array::from_fn(|seat| if F::V4 { 0 } else { position_id(self.last_discard(seat)) });
        for ((position, &e), (token, link)) in self.entity.iter().enumerate().zip(rows) {
            link[relation(rf::EVENT)] = position as u8 + 1;
            if e < 0 {
                let kan = -1 - e;
                let mut token = TokenRow::<EventToken>::new(token);
                let indicator = tile_id[o.indicator_tile(kan + 1)? as usize];
                token.value(ef::KIND, public_event::DORA_INDICATOR)?;
                token.id(ef::TILE, indicator as i32 - 1)?;
                link[relation(rf::TILE)] = indicator;
                link[relation(rf::LINK)] = position_id(self.kan_event[kan as usize]);
                continue;
            }
            let row = &self.rows[e as usize];
            let seat = row.author as usize;
            *token = row.token;
            token[event(ef::TILE)] = tile_id[row.tile as usize];
            if row.called_tile >= 0 {
                token[event(ef::CALLED_TILE)] = tile_id[row.called_tile as usize];
            }
            link[relation(rf::TILE)] = tile_id[row.tile as usize];
            link[relation(rf::OWNER)] = row.author + 1;
            link[relation(rf::OWNER_RIICHI_EVENT)] = riichi[seat];
            if F::V4 {
                let discard = row.token[event(ef::KIND)] == public_event::DISCARD as u8 + 1;
                // (an open call links to its discard, a kakan to its pon, an ankan to nothing)
                let called = !discard && row.link >= 0 && row.link == e - 1 && row.token[event(ef::KIND)] != meld_event(MeldKind::Kakan) as u8 + 1;
                token[event(ef::CALLED_BY)] = if called { row.author + 1 } else { 0 };
                if discard {
                    last[seat] = position as u8 + 1;
                }
                if self.riichi_declaration(seat) > e {
                    link[relation(rf::OWNER_RIICHI_EVENT)] = 0;
                }
            }
            link[relation(rf::OWNER_LAST_DISCARD_EVENT)] = last[seat];
            link[relation(rf::LINK)] = position_id(row.link);
        }
        Ok(())
    }

    fn pon_slot(&self, who: usize, base: i32) -> Res<usize> {
        let start = who * MAX_MELDS;
        (start..start + self.meld_count[who])
            .find(|&slot| matches!(self.melds[slot], Some(m) if m.kind() == MeldKind::Pon && m.base_tile_type() == base))
            .ok_or_else(|| format!("kakan without its pon: tile {base}"))
    }

    pub fn events(&self) -> i32 {
        self.rows.len() as i32
    }
    pub fn public_events(&self) -> i32 {
        self.entity.len() as i32
    }
    pub fn kans(&self) -> i32 {
        self.kan_event.len() as i32
    }
    /// The token position of event `e` (-1 for none).
    pub fn position(&self, e: i32) -> i32 {
        if e == NONE {
            NONE
        } else {
            self.position[e as usize]
        }
    }
    pub fn discards(&self, seat: usize) -> i32 {
        self.discards[seat]
    }
    pub fn last_discard(&self, seat: usize) -> i32 {
        self.last_discard[seat].unwrap_or(NONE)
    }
    pub fn riichi_declaration(&self, seat: usize) -> i32 {
        self.riichi_declaration[seat].unwrap_or(NONE)
    }
    pub fn safety(&self) -> &TileSafety {
        &self.safety
    }
    /// Some seat has not discarded yet.
    pub fn first_cycle(&self) -> bool {
        self.discards.contains(&0)
    }
    /// A meld (ankan included) was made this round.
    pub fn call_made(&self) -> bool {
        self.meld_count != [0; SEATS]
    }
    pub fn meld_count(&self, seat: usize) -> usize {
        self.meld_count[seat]
    }
    pub fn seat_meld(&self, seat: usize, index: usize) -> Meld {
        self.melds[seat * MAX_MELDS + index].expect("loaded meld")
    }
}

/// What the encoder keeps of a stream between its decisions.
#[derive(Clone, Default)]
pub struct RoundFacts {
    pub events: EventTable,
    pub ladder: ScoreLadder,
}

/// `TileCounts`: hand, visible, unseen and dora copies per tile type.
pub struct TileCounts {
    hand: [i32; NUM_TILE_TYPES],
    visible: [i32; NUM_TILE_TYPES],
    unseen: [i32; NUM_TILE_TYPES],
    dora: [i32; NUM_TILE_TYPES],
    unseen_more: [u64; TILES_PER_TYPE],
    total_unseen: i32,
    unseen_aka: u64,
    dora_tiles: u64,
    dora_packed: u64,
    indicators: i32,
}

impl Default for TileCounts {
    fn default() -> Self {
        TileCounts {
            hand: [0; NUM_TILE_TYPES],
            visible: [0; NUM_TILE_TYPES],
            unseen: [0; NUM_TILE_TYPES],
            dora: [0; NUM_TILE_TYPES],
            unseen_more: [0; TILES_PER_TYPE],
            total_unseen: 0,
            unseen_aka: 0,
            dora_tiles: 0,
            dora_packed: 0,
            indicators: 0,
        }
    }
}

const FIVE_TILES: u64 = 1 << M5 | 1 << P5 | 1 << S5;

impl TileCounts {
    pub fn load(&mut self, o: &Observation, events: &EventTable) -> Res<()> {
        self.visible = events.visible.map(i32::from);
        self.dora = [0; NUM_TILE_TYPES];
        let aka_seen = events.aka_seen | o.hand_aka_mask()? | o.indicator_aka_mask()?;
        self.unseen_aka = FIVE_TILES & !aka_tiles(aka_seen);
        self.indicators = o.indicators()?;
        self.dora_packed = 0;
        self.dora_tiles = 0;
        for index in 0..self.indicators {
            let indicator = o.indicator_tile(index)?;
            let dora_tile = tile::dora_from(indicator);
            self.visible[indicator as usize] += 1;
            self.dora[dora_tile as usize] += 1;
            self.dora_tiles |= 1 << dora_tile;
            self.dora_packed = crate::dora::pack_tile(self.dora_packed, index, dora_tile)?;
        }
        self.total_unseen = 0;
        self.unseen_more = [0; TILES_PER_TYPE];
        o.hand_counts(&mut self.hand)?;
        for t in 0..NUM_TILE_TYPES {
            let left = TILES_PER_TYPE as i32 - self.visible[t] - self.hand[t];
            if left < 0 {
                return Err(format!("more than four copies of tile {t} are known"));
            }
            self.unseen[t] = left;
            self.total_unseen += left;
            for copy in 0..left as usize {
                self.unseen_more[copy] |= 1 << t;
            }
        }
        Ok(())
    }
    pub fn hand(&self, t: i32) -> i32 {
        self.hand[t as usize]
    }
    pub fn visible(&self, t: i32) -> i32 {
        self.visible[t as usize]
    }
    pub fn unseen(&self, t: i32) -> i32 {
        self.unseen[t as usize]
    }
    pub fn total_unseen(&self) -> i32 {
        self.total_unseen
    }
    pub fn dora(&self, t: i32) -> i32 {
        self.dora[t as usize]
    }
    pub fn dora_tiles(&self) -> u64 {
        self.dora_tiles
    }
    pub fn dora_packed(&self) -> u64 {
        self.dora_packed
    }
    pub fn indicators(&self) -> i32 {
        self.indicators
    }
    pub fn aka_unseen(&self, t: i32) -> bool {
        self.unseen_aka & 1 << t != 0
    }
    pub fn unseen_aka(&self) -> u64 {
        self.unseen_aka
    }
    /// Unseen copies of the given tile types.
    pub fn live_copies(&self, tiles: u64) -> i32 {
        self.unseen_more.iter().map(|more| (tiles & more).count_ones() as i32).sum()
    }
}

/// `TileCounts.akaTiles`: the five tile types of an aka mask.
pub fn aka_tiles(aka_mask: i32) -> u64 {
    [M5, P5, S5].iter().filter(|&&five| aka_tile_mask::contains_tile(aka_mask, five)).fold(0, |tiles, &five| tiles | 1 << five)
}

const SUITS: usize = 3;
const NUMBERS: i32 = TILE_TYPES_PER_SUIT;
const NUMBER_TILES: i32 = SUITS as i32 * NUMBERS;
const SUIT_TILES: u64 = (1 << NUMBERS) - 1;
const COUNT_BITS: u32 = 3;
const INDICATOR_BITS: u32 = 5;
const LATER: i32 = i32::MAX;

/// `SuitCanonicalizer`: orders the three suits by the hand, then melds, indicators, events and the physical suit, and
/// maps physical tiles to canonical ones.
#[derive(Default)]
pub struct SuitCanonicalizer {
    hand_key: [i64; SUITS],
    first_meld: [i32; SUITS],
    indicator_key: [i64; SUITS],
    first_event: [i32; SUITS],
    canonical: [usize; SUITS],
    tile_map: Vec<i32>,
    inverse: Vec<i32>,
    deep_keys: bool,
    physical_tie: bool,
}

impl SuitCanonicalizer {
    pub fn load(&mut self, o: &Observation, events: &EventTable, tiles: &TileCounts) -> Res<()> {
        self.deep_keys = false;
        self.physical_tie = false;
        let hand_aka = o.hand_aka_mask()?;
        let mut order: [usize; SUITS] = std::array::from_fn(|suit| suit);
        for suit in 0..SUITS {
            let mut total: i64 = 0;
            let mut counts: i64 = 0;
            for number in 0..NUMBERS {
                let count = tiles.hand(suit as i32 * NUMBERS + number) as i64;
                total += count;
                counts = counts << COUNT_BITS | count;
            }
            let aka = aka_tile_mask::contains_tile(hand_aka, suit as i32 * NUMBERS + M5);
            self.hand_key[suit] = total << (NUMBERS as u32 * COUNT_BITS + 1) | counts << 1 | aka as i64;
        }
        for index in 1..SUITS {
            let suit = order[index];
            let mut at = index;
            while at > 0 && self.compare(suit, order[at - 1], o, events)? < 0 {
                order[at] = order[at - 1];
                at -= 1;
            }
            order[at] = suit;
        }
        for (position, &suit) in order.iter().enumerate() {
            self.canonical[suit] = position;
        }
        self.tile_map.resize(NUM_TILE_TYPES, 0);
        self.inverse.resize(NUM_TILE_TYPES, 0);
        for t in 0..NUM_TILE_TYPES as i32 {
            let mapped = if t < NUMBER_TILES { self.canonical[(t / NUMBERS) as usize] as i32 * NUMBERS + t % NUMBERS } else { t };
            self.tile_map[t as usize] = mapped;
            self.inverse[mapped as usize] = t;
        }
        Ok(())
    }

    /// The canonical tile of a physical one (negative stays negative).
    pub fn tile(&self, physical: i32) -> i32 {
        if physical < 0 {
            physical
        } else {
            self.tile_map[physical as usize]
        }
    }
    pub fn physical(&self, canonical: usize) -> i32 {
        self.inverse[canonical]
    }
    pub fn suit(&self, physical_suit: i32) -> usize {
        self.canonical[physical_suit as usize]
    }
    pub fn mask(&self, physical_tiles: u64) -> u64 {
        let mut tiles = physical_tiles & !((1u64 << NUMBER_TILES) - 1);
        for suit in 0..SUITS {
            let numbers = physical_tiles >> (suit as i32 * NUMBERS) & SUIT_TILES;
            tiles |= numbers << (self.canonical[suit] as i32 * NUMBERS);
        }
        tiles
    }
    pub fn physical_tie(&self) -> bool {
        self.physical_tie
    }

    fn compare(&mut self, a: usize, b: usize, o: &Observation, events: &EventTable) -> Res<i32> {
        // SuitKey order: HAND, MELDS, INDICATORS, EVENTS, PHYSICAL
        for key in 0..5 {
            if key != 0 {
                self.load_deep_keys(o, events)?;
            }
            let order = match key {
                0 => self.hand_key[b].cmp(&self.hand_key[a]),
                1 => self.first_meld[a].cmp(&self.first_meld[b]),
                2 => self.indicator_key[b].cmp(&self.indicator_key[a]),
                3 => self.first_event[a].cmp(&self.first_event[b]),
                _ => {
                    self.physical_tie = true;
                    a.cmp(&b)
                }
            };
            if order != std::cmp::Ordering::Equal {
                return Ok(order as i32);
            }
        }
        Err(format!("suits {a} and {b} are the same suit"))
    }

    fn load_deep_keys(&mut self, o: &Observation, events: &EventTable) -> Res<()> {
        if self.deep_keys {
            return Ok(());
        }
        self.first_meld = events.first_meld.map(|e| e.unwrap_or(LATER));
        self.first_event = events.first_event.map(|e| e.unwrap_or(LATER));
        self.indicator_key = [0; SUITS];
        for index in 0..o.indicators()? {
            let indicator = o.indicator_tile(index)?;
            let suit = tile::suit_of(indicator);
            if (suit as usize) < SUITS {
                let code = (1i64 << (INDICATOR_BITS - 1)) | (indicator % NUMBERS) as i64;
                self.indicator_key[suit as usize] |= code << (INDICATOR_BITS * (MAX_INDICATORS as u32 - 1 - index as u32) + 1);
            }
        }
        let indicator_aka = o.indicator_aka_mask()?;
        for suit in 0..SUITS {
            if aka_tile_mask::contains_tile(indicator_aka, suit as i32 * NUMBERS + M5) {
                self.indicator_key[suit] |= 1;
            }
        }
        self.deep_keys = true;
        Ok(())
    }
}

/// `SeatFacts.MIXED`.
pub const MIXED: i32 = -1;

/// `SeatFacts`: ranks and public meld facts per seat.
#[derive(Default)]
pub struct SeatFacts {
    rank: [i32; SEATS],
    kans: [i32; SEATS],
    yakuhai_han: [i32; SEATS],
    open_suit: [i32; SEATS],
    open_dora: [i32; SEATS],
    menzen: [bool; SEATS],
    tanyao: [bool; SEATS],
    triplets: [bool; SEATS],
    nagashi: [bool; SEATS],
}

/// `SeatFacts.yakuhai`.
pub fn yakuhai(t: i32, seat_wind: i32, round_wind: i32) -> i32 {
    if tile::is_dragon(t) {
        return 1;
    }
    (t == seat_wind) as i32 + (t == round_wind) as i32
}

/// `SeatFacts.seatWindTile`.
pub fn seat_wind_tile(o: &Observation, seat: i32) -> Res<i32> {
    Ok(TON + (seat - o.dealer()?).rem_euclid(SEATS as i32))
}

impl SeatFacts {
    pub fn load(&mut self, o: &Observation, events: &EventTable, tiles: &TileCounts) -> Res<()> {
        let mut absolute_scores = [0; SEATS];
        for seat in 0..SEATS as i32 {
            absolute_scores[o.absolute_seat(seat)? as usize] = o.score(seat)?;
        }
        let absolute_ranks = rank_by_score_then_seat(&absolute_scores);
        let round_wind = o.round_wind_tile()?;
        for seat in 0..SEATS {
            self.rank[seat] = absolute_ranks[o.absolute_seat(seat as i32)? as usize];
            self.load_melds(seat, events, tiles, seat_wind_tile(o, seat as i32)?, round_wind);
        }
        self.nagashi = events.broken_nagashi.map(|broken| !broken);
        Ok(())
    }

    fn load_melds(&mut self, seat: usize, events: &EventTable, tiles: &TileCounts, seat_wind: i32, round_wind: i32) {
        let melds = events.meld_count(seat);
        let (mut kan_count, mut han, mut suits, mut dora) = (0, 0, 0u32, 0);
        let (mut closed, mut honors, mut simples, mut no_chi) = (true, false, true, true);
        for index in 0..melds {
            let meld = events.seat_meld(seat, index);
            let base = meld.base_tile_type();
            kan_count += meld.is_kan() as i32;
            closed &= meld.preserves_menzen();
            simples &= meld.tile_type_mask() & TERMINAL_OR_HONOR_TYPE_MASK == 0;
            if meld.kind() == MeldKind::Chi {
                no_chi = false;
            } else {
                han += yakuhai(base, seat_wind, round_wind);
            }
            let suit = tile::suit_of(base);
            if suit == SUIT_HONOR {
                honors = true;
            } else {
                suits |= 1 << suit;
            }
            for t in 0..meld.size() {
                dora += tiles.dora(meld.tile_at(t).expect("meld tile"));
            }
            dora += meld.contains_aka_tile() as i32;
        }
        self.kans[seat] = kan_count;
        self.yakuhai_han[seat] = han;
        self.open_dora[seat] = dora;
        self.menzen[seat] = closed;
        self.tanyao[seat] = melds > 0 && simples;
        self.triplets[seat] = melds > 0 && no_chi;
        self.open_suit[seat] = if melds == 0 || suits.count_ones() > 1 {
            MIXED
        } else if suits == 0 && honors {
            SUIT_HONOR
        } else {
            suits.trailing_zeros() as i32
        };
    }

    pub fn rank(&self, seat: usize) -> i32 {
        self.rank[seat]
    }
    pub fn kans(&self, seat: usize) -> i32 {
        self.kans[seat]
    }
    pub fn yakuhai_han(&self, seat: usize) -> i32 {
        self.yakuhai_han[seat]
    }
    pub fn open_suit(&self, seat: usize) -> i32 {
        self.open_suit[seat]
    }
    pub fn open_dora(&self, seat: usize) -> i32 {
        self.open_dora[seat]
    }
    pub fn menzen(&self, seat: usize) -> bool {
        self.menzen[seat]
    }
    pub fn tanyao(&self, seat: usize) -> bool {
        self.tanyao[seat]
    }
    pub fn triplets(&self, seat: usize) -> bool {
        self.triplets[seat]
    }
    pub fn nagashi(&self, seat: usize) -> bool {
        self.nagashi[seat]
    }
}

/// `OpenSuit` ordinal of a seat's open suit, through the suit canonicalizer (-1 for mixed).
pub fn open_suit(physical_suit: i32, suits: &SuitCanonicalizer) -> i32 {
    if physical_suit == MIXED {
        -1
    } else if physical_suit == SUIT_HONOR {
        OPEN_SUIT_HONORS
    } else {
        suits.suit(physical_suit) as i32
    }
}

/// `TileSafety`: per seat, its river, the tiles passed after its riichi and the tiles passed since its last discard.
#[derive(Clone, Default)]
pub struct TileSafety {
    river: [u64; SEATS],
    after_riichi: [u64; SEATS],
    this_cycle: [u64; SEATS],
    /// `ReadingFacts` (v4): the tiles others discarded since the seat last changed its hand
    since_change: [u64; SEATS],
}

impl TileSafety {
    /// The next discard of the round; `in_riichi`: the seat declared before it.
    fn discard(&mut self, author: usize, tile: i32, in_riichi: impl Fn(usize) -> bool) {
        let bit = 1u64 << tile;
        for seat in (0..SEATS).filter(|&seat| seat != author) {
            self.this_cycle[seat] |= bit;
            if in_riichi(seat) {
                self.after_riichi[seat] |= bit;
            }
        }
        self.river[author] |= bit;
        self.this_cycle[author] = 0;
    }
    /// The next event of the round, a discard of `tile` or a meld; `changes`: it changed the author's hand (a tsumogiri
    /// does not).
    fn passed(&mut self, author: usize, tile: Option<i32>, changes: bool) {
        if changes {
            self.since_change[author] = 0;
        }
        if let Some(tile) = tile {
            (0..SEATS).filter(|&seat| seat != author).for_each(|seat| self.since_change[seat] |= 1 << tile);
        }
    }
    pub fn passed_since_change(&self, seat: usize) -> u64 {
        self.since_change[seat]
    }
    pub fn mask(&self, seat: usize, safety: usize) -> u64 {
        match safety {
            safety_kind::GENBUTSU => self.river[seat],
            safety_kind::PASSED_AFTER_RIICHI => self.after_riichi[seat] & !self.river[seat],
            _ => self.this_cycle[seat] & !(self.river[seat] | self.after_riichi[seat]),
        }
    }
    pub fn river(&self, seat: usize) -> u64 {
        self.river[seat]
    }
}

/// `ScoreLadder.Pass`, in order: BY_DIRECT_RON, BY_OTHER_RON, BY_TSUMO, PASSED_BY_RON, PASSED_BY_TSUMO
/// (self wins, by ron, opponent pays).
const PASSES: [(bool, bool, bool); 5] =
    [(true, true, true), (true, true, false), (true, false, true), (false, true, true), (false, false, true)];
pub const PASS_COUNT: usize = PASSES.len();
const CHILD: usize = 0;
const DEALER: usize = 1;
const GRADES: usize = pass_grade::SCORED.len();

struct LadderTables {
    ron_gain: [[i32; GRADES]; 2],
    tsumo_gain: [[i32; GRADES]; 2],
    tsumo_from_dealer: [i32; GRADES],
    tsumo_from_child: [[i32; GRADES]; 2],
}

fn ladder_tables() -> &'static LadderTables {
    static T: std::sync::OnceLock<LadderTables> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = LadderTables {
            ron_gain: [[0; GRADES]; 2],
            tsumo_gain: [[0; GRADES]; 2],
            tsumo_from_dealer: [0; GRADES],
            tsumo_from_child: [[0; GRADES]; 2],
        };
        for (grade, &base) in pass_grade::SCORED.iter().enumerate() {
            t.ron_gain[CHILD][grade] = settle_into(base, 0, 1, 2, 0, 0).unwrap()[0];
            t.ron_gain[DEALER][grade] = settle_into(base, 0, 1, 0, 0, 0).unwrap()[0];
            let d = settle_into(base, 0, 0, 1, 0, 0).unwrap();
            t.tsumo_gain[CHILD][grade] = d[0];
            t.tsumo_from_dealer[grade] = -d[1];
            t.tsumo_from_child[CHILD][grade] = -d[2];
            let d = settle_into(base, 0, 0, 0, 0, 0).unwrap();
            t.tsumo_gain[DEALER][grade] = d[0];
            t.tsumo_from_child[DEALER][grade] = -d[1];
        }
        t
    })
}

/// `ScoreLadder`: for each other seat, the smallest win that passes it (or keeps it from passing self).
#[derive(Clone, Default)]
pub struct ScoreLadder {
    grades: [i32; SEATS * PASS_COUNT],
    scores: [i32; SEATS],
    absolute: [i32; SEATS],
    dealer: usize,
    ron_gain_extra: i32,
    ron_pay_extra: i32,
    tsumo_gain_extra: i32,
    tsumo_pay_extra: i32,
    /// what the grades were computed from: honba, kyotaku, dealer, observer, scores
    inputs: Option<[i32; 4 + SEATS]>,
}

impl ScoreLadder {
    pub fn load(&mut self, o: &Observation) -> Res<()> {
        let t = ladder_tables();
        let honba = o.honba()?;
        let kyotaku = o.kyotaku()?;
        let inputs = [honba, kyotaku, o.dealer()?, o.observer()?, o.score(0)?, o.score(1)?, o.score(2)?, o.score(3)?];
        if self.inputs == Some(inputs) {
            return Ok(());
        }
        self.inputs = None;
        let base = pass_grade::SCORED[0];
        let d = settle_into(base, 0, 1, 2, honba, kyotaku)?;
        self.ron_gain_extra = d[0] - t.ron_gain[CHILD][0];
        self.ron_pay_extra = -d[1] - t.ron_gain[CHILD][0];
        let d = settle_into(base, 0, 0, 1, honba, kyotaku)?;
        self.tsumo_gain_extra = d[0] - t.tsumo_gain[CHILD][0];
        self.tsumo_pay_extra = -d[2] - t.tsumo_from_child[CHILD][0];
        self.dealer = o.dealer()? as usize;
        for seat in 0..SEATS {
            self.scores[seat] = o.score(seat as i32)?;
            self.absolute[seat] = o.absolute_seat(seat as i32)?;
        }
        for seat in 1..SEATS {
            for pass in 0..PASS_COUNT {
                self.grades[seat * PASS_COUNT + pass] = self.compute(pass, seat);
            }
        }
        self.inputs = Some(inputs);
        Ok(())
    }

    /// The `PassGrade` ordinal of `pass` against other seat `seat`.
    pub fn grade(&self, seat: usize, pass: usize) -> i32 {
        self.grades[seat * PASS_COUNT + pass]
    }

    fn compute(&self, pass: usize, seat: usize) -> i32 {
        let t = ladder_tables();
        let (self_wins, ron, opponent_pays) = PASSES[pass];
        let winner = if self_wins { 0 } else { seat };
        let loser = if self_wins { seat } else { 0 };
        if above(self.scores[winner], self.absolute[winner], self.scores[loser], self.absolute[loser]) {
            return pass_grade::NOT_NEEDED;
        }
        let role = if winner == self.dealer { DEALER } else { CHILD };
        for grade in 0..GRADES {
            let (gain, loss);
            if ron {
                gain = t.ron_gain[role][grade] + self.ron_gain_extra;
                loss = if opponent_pays { t.ron_gain[role][grade] + self.ron_pay_extra } else { 0 };
            } else {
                gain = t.tsumo_gain[role][grade] + self.tsumo_gain_extra;
                let share = if role == DEALER {
                    t.tsumo_from_child[DEALER][grade]
                } else if loser == self.dealer {
                    t.tsumo_from_dealer[grade]
                } else {
                    t.tsumo_from_child[CHILD][grade]
                };
                loss = share + self.tsumo_pay_extra;
            }
            if above(self.scores[winner] + gain, self.absolute[winner], self.scores[loser] - loss, self.absolute[loser]) {
                return pass_grade::scored(grade);
            }
        }
        pass_grade::UNREACHABLE
    }
}

fn above(score_a: i32, seat_a: i32, score_b: i32, seat_b: i32) -> bool {
    score_a > score_b || score_a == score_b && seat_a < seat_b
}
