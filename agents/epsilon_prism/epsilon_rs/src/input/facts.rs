// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of the per-decision tables the tokenizer reads, all from `prism/input/`: `EventTable.java`,
//! `TileCounts.java`, `SuitCanonicalizer.java`, `SeatFacts.java`, `TileSafety.java` and `ScoreLadder.java`; plus
//! `engine/WinPointDeltas.java` and `HanchanProgression.shouldFinishAfterSingleWin`, which they share.
use super::schema::{pass_grade, public_event, safety as safety_kind, MAX_EVENT_TOKENS, MAX_INDICATORS, OPEN_SUIT_HONORS};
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

/// `PublicEvent` of a meld type.
fn meld_event(kind: MeldKind) -> i32 {
    kind.ordinal() + 1
}

/// `EventTable`: the public events of O in one pass, plus the token positions with the kan dora pseudo-events.
pub struct EventTable {
    kind: Vec<i32>,
    author: Vec<i32>,
    tile: Vec<i32>,
    aka: Vec<bool>,
    tsumogiri: Vec<bool>,
    riichi: Vec<bool>,
    called_by: Vec<i32>,
    discard_index: Vec<i32>,
    meld: Vec<Option<Meld>>,
    link: Vec<i32>,
    position: Vec<i32>,
    entity: Vec<i32>,
    kan_event: Vec<i32>,
    discards: [i32; SEATS],
    last_discard: [i32; SEATS],
    riichi_declaration: [i32; SEATS],
    meld_count: [usize; SEATS],
    melds: [Option<Meld>; SEATS * MAX_MELDS],
    meld_event: [i32; SEATS * MAX_MELDS],
    events: i32,
    indicators: i32,
}

impl Default for EventTable {
    fn default() -> Self {
        EventTable {
            kind: Vec::new(),
            author: Vec::new(),
            tile: Vec::new(),
            aka: Vec::new(),
            tsumogiri: Vec::new(),
            riichi: Vec::new(),
            called_by: Vec::new(),
            discard_index: Vec::new(),
            meld: Vec::new(),
            link: Vec::new(),
            position: Vec::new(),
            entity: Vec::with_capacity(MAX_EVENT_TOKENS),
            kan_event: Vec::new(),
            discards: [0; SEATS],
            last_discard: [NONE; SEATS],
            riichi_declaration: [NONE; SEATS],
            meld_count: [0; SEATS],
            melds: [None; SEATS * MAX_MELDS],
            meld_event: [0; SEATS * MAX_MELDS],
            events: 0,
            indicators: 0,
        }
    }
}

impl EventTable {
    pub fn load(&mut self, o: &Observation) -> Res<()> {
        self.events = o.events();
        let n = self.events as usize;
        for v in [&mut self.kind, &mut self.author, &mut self.tile, &mut self.called_by, &mut self.discard_index, &mut self.link, &mut self.position] {
            v.clear();
            v.resize(n, 0);
        }
        for v in [&mut self.aka, &mut self.tsumogiri, &mut self.riichi] {
            v.clear();
            v.resize(n, false);
        }
        self.meld.clear();
        self.meld.resize(n, None);
        self.kan_event.clear();
        self.discards = [0; SEATS];
        self.last_discard = [NONE; SEATS];
        self.riichi_declaration = [NONE; SEATS];
        self.meld_count = [0; SEATS];
        for e in 0..n {
            let record = o.read_event(e as i32)?;
            let who = record.author();
            self.author[e] = who;
            match record {
                EventRecord::Discard { tile, aka, tsumogiri, riichi, called_by, .. } => {
                    let w = who as usize;
                    self.kind[e] = public_event::DISCARD;
                    self.tile[e] = tile;
                    self.aka[e] = aka;
                    self.tsumogiri[e] = tsumogiri;
                    self.riichi[e] = riichi;
                    self.called_by[e] = called_by;
                    self.discard_index[e] = self.discards[w];
                    self.discards[w] += 1;
                    self.meld[e] = None;
                    self.link[e] = NONE;
                    self.last_discard[w] = e as i32;
                    if riichi && self.riichi_declaration[w] == NONE {
                        self.riichi_declaration[w] = e as i32;
                    }
                }
                EventRecord::Meld { meld, .. } => self.read_meld(e, who as usize, meld)?,
            }
        }
        self.indicators = o.kan_dora_indicators()?;
        if self.indicators as usize > self.kan_event.len() {
            return Err(format!("{} kan dora indicators for {} kans", self.indicators, self.kan_event.len()));
        }
        let mut indicator_after = [0i32; MAX_INDICATORS - 1];
        for k in 0..self.indicators as usize {
            indicator_after[k] = o.kan_dora_event(k as i32)?;
            if k > 0 && indicator_after[k] < indicator_after[k - 1] {
                return Err("kan dora indicators are not in public order".into());
            }
        }
        self.entity.clear();
        let mut next = 0usize;
        for e in 0..n {
            self.position[e] = self.entity.len() as i32;
            self.entity.push(e as i32);
            while next < self.indicators as usize && indicator_after[next] == e as i32 {
                self.entity.push(-1 - next as i32);
                next += 1;
            }
        }
        Ok(())
    }

    fn read_meld(&mut self, e: usize, who: usize, created: Meld) -> Res<()> {
        self.kind[e] = meld_event(created.kind());
        self.tile[e] = created.base_tile_type();
        self.called_by[e] = NONE;
        self.discard_index[e] = NONE;
        self.meld[e] = Some(created);
        if created.kind() == MeldKind::Kakan {
            let slot = self.pon_slot(who, created.base_tile_type())?;
            self.link[e] = self.meld_event[slot];
            self.melds[slot] = Some(created);
        } else {
            let slot = who * MAX_MELDS + self.meld_count[who];
            self.meld_count[who] += 1;
            self.melds[slot] = Some(created);
            self.meld_event[slot] = e as i32;
            self.link[e] = if created.kind() == MeldKind::Ankan { NONE } else { e as i32 - 1 };
        }
        if created.is_kan() {
            self.kan_event.push(e as i32);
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
        self.events
    }
    pub fn public_events(&self) -> i32 {
        self.entity.len() as i32
    }
    pub fn kans(&self) -> i32 {
        self.kan_event.len() as i32
    }
    pub fn kind(&self, e: i32) -> i32 {
        self.kind[e as usize]
    }
    pub fn author(&self, e: i32) -> i32 {
        self.author[e as usize]
    }
    pub fn tile(&self, e: i32) -> i32 {
        self.tile[e as usize]
    }
    pub fn aka(&self, e: i32) -> bool {
        self.aka[e as usize]
    }
    pub fn tsumogiri(&self, e: i32) -> bool {
        self.tsumogiri[e as usize]
    }
    pub fn riichi(&self, e: i32) -> bool {
        self.riichi[e as usize]
    }
    pub fn called_by(&self, e: i32) -> i32 {
        self.called_by[e as usize]
    }
    pub fn discard_index(&self, e: i32) -> i32 {
        self.discard_index[e as usize]
    }
    pub fn meld(&self, e: i32) -> Option<Meld> {
        self.meld[e as usize]
    }
    pub fn link(&self, e: i32) -> i32 {
        self.link[e as usize]
    }
    /// The token position of event `e` (-1 for none).
    pub fn position(&self, e: i32) -> i32 {
        if e == NONE {
            NONE
        } else {
            self.position[e as usize]
        }
    }
    /// The event at token position `p`, or `-1 - k` for the k-th kan dora indicator.
    pub fn entity(&self, p: i32) -> i32 {
        self.entity[p as usize]
    }
    pub fn kan_event(&self, k: i32) -> i32 {
        self.kan_event[k as usize]
    }
    pub fn discards(&self, seat: usize) -> i32 {
        self.discards[seat]
    }
    pub fn last_discard(&self, seat: usize) -> i32 {
        self.last_discard[seat]
    }
    pub fn riichi_declaration(&self, seat: usize) -> i32 {
        self.riichi_declaration[seat]
    }
    pub fn meld_count(&self, seat: usize) -> usize {
        self.meld_count[seat]
    }
    pub fn seat_meld(&self, seat: usize, index: usize) -> Meld {
        self.melds[seat * MAX_MELDS + index].expect("loaded meld")
    }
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
        self.visible = [0; NUM_TILE_TYPES];
        self.dora = [0; NUM_TILE_TYPES];
        let mut aka_seen = o.hand_aka_mask()? | o.indicator_aka_mask()?;
        for e in 0..events.events() {
            if events.kind(e) == public_event::DISCARD {
                if events.called_by(e) < 0 {
                    self.visible[events.tile(e) as usize] += 1;
                }
                if events.aka(e) {
                    aka_seen = aka_tile_mask::include_tile(aka_seen, events.tile(e))?;
                }
                continue;
            }
            let meld = events.meld(e).expect("meld event");
            if meld.kind() == MeldKind::Kakan {
                self.visible[meld.base_tile_type() as usize] += 1;
            } else {
                for index in 0..meld.size() {
                    self.visible[meld.tile_at(index)? as usize] += 1;
                }
            }
            if meld.contains_aka_tile() {
                aka_seen = aka_tile_mask::include_tile(aka_seen, meld.aka_tile_type())?;
            }
        }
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
        self.first_meld = [LATER; SUITS];
        self.first_event = [LATER; SUITS];
        self.indicator_key = [0; SUITS];
        for e in 0..events.events() {
            let suit = tile::suit_of(events.tile(e));
            if suit as usize >= SUITS {
                continue;
            }
            let s = suit as usize;
            self.first_event[s] = self.first_event[s].min(e);
            if events.kind(e) != public_event::DISCARD {
                self.first_meld[s] = self.first_meld[s].min(e);
            }
        }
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
        self.nagashi = [true; SEATS];
        for e in 0..events.events() {
            if events.kind(e) == public_event::DISCARD
                && (events.called_by(e) >= 0 || TERMINAL_OR_HONOR_TYPE_MASK & 1 << events.tile(e) == 0)
            {
                self.nagashi[events.author(e) as usize] = false;
            }
        }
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
#[derive(Default)]
pub struct TileSafety {
    river: [u64; SEATS],
    after_riichi: [u64; SEATS],
    this_cycle: [u64; SEATS],
}

impl TileSafety {
    pub fn load(&mut self, events: &EventTable) {
        *self = TileSafety::default();
        for e in 0..events.events() {
            if events.kind(e) != public_event::DISCARD {
                continue;
            }
            let author = events.author(e) as usize;
            let bit = 1u64 << events.tile(e);
            for seat in 0..SEATS {
                if seat == author {
                    continue;
                }
                self.this_cycle[seat] |= bit;
                let declaration = events.riichi_declaration(seat);
                if declaration >= 0 && declaration < e {
                    self.after_riichi[seat] |= bit;
                }
            }
            self.river[author] |= bit;
            self.this_cycle[author] = 0;
        }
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
#[derive(Default)]
pub struct ScoreLadder {
    grades: [i32; SEATS * PASS_COUNT],
    scores: [i32; SEATS],
    absolute: [i32; SEATS],
    dealer: usize,
    ron_gain_extra: i32,
    ron_pay_extra: i32,
    tsumo_gain_extra: i32,
    tsumo_pay_extra: i32,
}

impl ScoreLadder {
    pub fn load(&mut self, o: &Observation) -> Res<()> {
        let t = ladder_tables();
        let honba = o.honba()?;
        let kyotaku = o.kyotaku()?;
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
