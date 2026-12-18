// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/observe/Observation.java` (the reader of the record O) and `prism/core/Twins.java`.
//!
//! Seats are relative to the observer (0 self, 1 shimocha, 2 toimen, 3 kamicha); "none" is -1 for tiles, seats and
//! numbers and `None` for enums. Values O does not store but every consumer needs the same way are derived here too:
//! the round wind from the kyoku, first cycle / call made from the events, the drawn tile from the last event, the
//! twin representatives, the transition counts and the kan dora positions.
//!
//! Java rebinds one flyweight reader per thread; here [`Observation::bind`] borrows the words and returns a reader.
//! The twin representatives and the event scan are computed at bind time (Java computes them on first use; both are
//! pure functions of the record).
use super::schema::{
    self, call_discard, decode_points, discard, event, hand as hand_bits, header, legal as legal_bits, meld as meld_bits,
    schema, seat as seat_bits, win as win_bits, EventKind, LastEvent, Section, MAX_LEGAL_ACTIONS,
};
use crate::action::Action;
use crate::engine::{DecisionKind, SettlementAssumption};
use crate::meld::{Meld, MeldKind};
use crate::round::{KanKind, NUM_PLAYERS};
use crate::scoring::RiichiState;
use crate::tile::{NUM_TILE_TYPES, TON};

type Res<T> = Result<T, String>;

const ALL_SEATS: i32 = (1 << NUM_PLAYERS) - 1;

/// `Twins`: two discards of the same type, tile and red choice are the same move (the network sees one of them).
pub mod twins {
    use crate::action::{Action, ActionType};

    pub fn discard(a: &Action) -> bool {
        matches!(a.action_type(), ActionType::Dahai | ActionType::RiichiDahai)
    }

    pub fn same(x: &Action, y: &Action) -> bool {
        if x == y {
            return true;
        }
        discard(x)
            && x.action_type() == y.action_type()
            && x.tile_type() == y.tile_type()
            && x.uses_aka_tile_from_hand() == y.uses_aka_tile_from_hand()
    }

    /// `branchable`: the list holds two moves that are not twins.
    pub fn branchable(legal: &[Action]) -> bool {
        legal.iter().skip(1).any(|a| !same(&legal[0], a))
    }
}

/// One event as `readEvent` returns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventRecord {
    Discard { author: i32, tile: i32, aka: bool, tsumogiri: bool, riichi: bool, called_by: i32 },
    Meld { author: i32, meld: Meld },
}

impl EventRecord {
    pub fn author(&self) -> i32 {
        match self {
            EventRecord::Discard { author, .. } | EventRecord::Meld { author, .. } => *author,
        }
    }
    pub fn kind(&self) -> EventKind {
        match self {
            EventRecord::Discard { .. } => EventKind::Discard,
            EventRecord::Meld { .. } => EventKind::Meld,
        }
    }
}

pub struct Observation<'a> {
    words: &'a [u64],
    base: usize,
    start: [usize; 7],
    longs: usize,
    events: i32,
    actions: i32,
    call_discards: i32,
    wins: i32,
    legal: Vec<Action>,
    representatives: Vec<usize>,
    discarded_seats: i32,
    meld_made: bool,
}

impl<'a> Observation<'a> {
    /// `bind`: reads the record at `base`.
    pub fn bind(words: &'a [u64], base: usize) -> Res<Observation<'a>> {
        let mut start = [0usize; 7];
        let longs = schema::place(words, base, &mut start)?;
        if base + longs > words.len() {
            return Err(format!("Range [{base}, {base} + {longs}) out of bounds for length {}", words.len()));
        }
        let s = schema();
        let events = s.header.get(words, base, 0, header::EVENTS)?;
        let actions = s.header.get(words, base, 0, header::LEGAL_ACTIONS)?;
        let call_discards = s.header.get(words, base, 0, header::CALL_DISCARDS)?;
        let wins = s.header.get(words, base, 0, header::WINS)?;
        let legal_start = base + start[Section::Legal as usize];
        let mut legal = Vec::with_capacity(actions as usize);
        for a in 0..actions as usize {
            legal.push(Action::from_index(s.legal.get(words, legal_start, a, legal_bits::ACTION)?)?);
        }
        let mut o = Observation {
            words,
            base,
            start,
            longs,
            events,
            actions,
            call_discards,
            wins,
            legal,
            representatives: Vec::with_capacity(MAX_LEGAL_ACTIONS),
            discarded_seats: 0,
            meld_made: false,
        };
        o.find_representatives();
        o.scan_events()?;
        Ok(o)
    }

    /// The record's `long`s.
    pub fn longs(&self) -> usize {
        self.longs
    }

    pub fn decision_kind(&self) -> Res<DecisionKind> {
        Ok(match self.header(header::DECISION_KIND)? {
            0 => DecisionKind::Turn,
            1 => DecisionKind::Response,
            2 => DecisionKind::Chankan,
            _ => DecisionKind::PostCallDahai,
        })
    }
    /// The observer's absolute seat.
    pub fn observer(&self) -> Res<i32> {
        self.header(header::OBSERVER)
    }
    pub fn absolute_seat(&self, seat: i32) -> Res<i32> {
        check_index(seat, NUM_PLAYERS)?;
        Ok((self.observer()? + seat) % NUM_PLAYERS)
    }
    /// The dealer's relative seat.
    pub fn dealer(&self) -> Res<i32> {
        self.header(header::DEALER)
    }
    /// East 1 = 0 ... West 4 = 11.
    pub fn kyoku(&self) -> Res<i32> {
        self.header(header::KYOKU)
    }
    /// The round wind tile (the next wind every 4 kyoku).
    pub fn round_wind_tile(&self) -> Res<i32> {
        Ok(TON + self.kyoku()? / NUM_PLAYERS)
    }
    pub fn honba(&self) -> Res<i32> {
        self.header(header::HONBA)
    }
    pub fn kyotaku(&self) -> Res<i32> {
        self.header(header::KYOTAKU)
    }
    /// Live wall left (dead wall excluded).
    pub fn remaining_wall(&self) -> Res<i32> {
        self.header(header::WALL)
    }
    /// Some seat has not discarded yet.
    pub fn first_cycle(&self) -> bool {
        self.discarded_seats != ALL_SEATS
    }
    /// A meld (ankan included) was made this round.
    pub fn call_made(&self) -> bool {
        self.meld_made
    }
    pub fn furiten_temporary(&self) -> Res<bool> {
        Ok(self.header(header::FURITEN_TEMPORARY)? != 0)
    }
    pub fn last_event(&self) -> Res<Option<LastEvent>> {
        Ok(match self.header(header::LAST_EVENT)? {
            0 => Some(LastEvent::Draw),
            1 => Some(LastEvent::Discard),
            2 => Some(LastEvent::KanAttempt),
            _ => None,
        })
    }
    pub fn last_event_seat(&self) -> Res<i32> {
        self.header(header::LAST_EVENT_SEAT)
    }
    pub fn last_event_tile(&self) -> Res<i32> {
        self.header(header::LAST_EVENT_TILE)
    }
    pub fn last_event_aka(&self) -> Res<bool> {
        Ok(self.header(header::LAST_EVENT_AKA)? != 0)
    }
    pub fn last_event_rinshan(&self) -> Res<bool> {
        Ok(self.header(header::LAST_EVENT_RINSHAN)? != 0)
    }
    pub fn last_kan_kind(&self) -> Res<Option<KanKind>> {
        Ok(match self.header(header::LAST_KAN_KIND)? {
            0 => Some(KanKind::Ankan),
            1 => Some(KanKind::Kakan),
            2 => Some(KanKind::Daiminkan),
            _ => None,
        })
    }
    pub fn deferred_dora(&self) -> Res<bool> {
        Ok(self.header(header::DEFERRED_DORA)? != 0)
    }
    /// The tile just drawn (-1 unless the last event is the observer's own draw).
    pub fn drawn_tile(&self) -> Res<i32> {
        Ok(if self.own_draw()? { self.last_event_tile()? } else { -1 })
    }
    pub fn drawn_aka(&self) -> Res<bool> {
        Ok(self.own_draw()? && self.last_event_aka()?)
    }
    /// Red fives of the concealed hand (`AkaTileMask`: bit 0 man, 1 pin, 2 sou).
    pub fn hand_aka_mask(&self) -> Res<i32> {
        self.header(header::HAND_AKA)
    }
    /// Dora indicators shown (1 or more).
    pub fn indicators(&self) -> Res<i32> {
        self.header(header::INDICATORS)
    }
    pub fn kan_dora_indicators(&self) -> Res<i32> {
        Ok(self.indicators()? - 1)
    }
    pub fn indicator_tile(&self, index: i32) -> Res<i32> {
        check_index(index, self.indicators()?)?;
        schema().header.get_at(self.words, self.base, 0, header::INDICATOR, index)
    }
    pub fn indicator_aka_mask(&self) -> Res<i32> {
        self.header(header::INDICATOR_AKA)
    }
    /// Public events (O's EVENT section).
    pub fn events(&self) -> i32 {
        self.events
    }
    /// Public events plus the kan dora reveals (the tokenizer's event tokens).
    pub fn public_events(&self) -> Res<i32> {
        Ok(self.events + self.kan_dora_indicators()?)
    }
    pub fn legal_actions(&self) -> i32 {
        self.actions
    }
    pub fn transitions(&self) -> Res<i32> {
        self.header(header::TRANSITIONS)
    }
    pub fn call_discards(&self) -> i32 {
        self.call_discards
    }
    pub fn wins(&self) -> i32 {
        self.wins
    }
    pub fn score(&self, seat: i32) -> Res<i32> {
        Ok(decode_points(self.seat(seat, seat_bits::SCORE)?))
    }
    pub fn riichi(&self, seat: i32) -> Res<RiichiState> {
        Ok(match self.seat(seat, seat_bits::RIICHI)? {
            0 => RiichiState::None,
            1 => RiichiState::Riichi,
            _ => RiichiState::DoubleRiichi,
        })
    }
    pub fn ippatsu(&self, seat: i32) -> Res<bool> {
        Ok(self.seat(seat, seat_bits::IPPATSU)? != 0)
    }
    /// The seat has not discarded yet this round.
    pub fn before_first_discard(&self, seat: i32) -> Res<bool> {
        check_index(seat, NUM_PLAYERS)?;
        Ok(self.discarded_seats & (1 << seat) == 0)
    }
    pub fn hand_count(&self, tile: i32) -> Res<i32> {
        schema().hand.get_at(self.words, self.at(Section::Hand), 0, hand_bits::COUNT, tile)
    }
    /// Every tile count of the concealed hand, by tile number.
    pub fn hand_counts(&self, counts: &mut [i32]) -> Res<()> {
        schema().hand.get_all(self.words, self.at(Section::Hand), 0, hand_bits::COUNT, &mut counts[..NUM_TILE_TYPES])
    }
    pub fn event_kind(&self, e: i32) -> Res<EventKind> {
        Ok(kind_of(schema().event.get_word(self.event_word(e)?, event::KIND)?))
    }
    pub fn event_author(&self, e: i32) -> Res<i32> {
        schema().event.get_word(self.event_word(e)?, event::AUTHOR)
    }
    /// `readEvent`: one event's fields in one read.
    pub fn read_event(&self, e: i32) -> Res<EventRecord> {
        let s = schema();
        let word = self.event_word(e)?;
        let author = s.event.get_word(word, event::AUTHOR)?;
        Ok(match kind_of(s.event.get_word(word, event::KIND)?) {
            EventKind::Discard => EventRecord::Discard {
                author,
                tile: s.discard.get_word(word, discard::TILE)?,
                aka: s.discard.get_word(word, discard::AKA)? != 0,
                tsumogiri: s.discard.get_word(word, discard::TSUMOGIRI)? != 0,
                riichi: s.discard.get_word(word, discard::RIICHI)? != 0,
                called_by: s.discard.get_word(word, discard::CALLED_BY)?,
            },
            EventKind::Meld => {
                EventRecord::Meld { author, meld: Meld::from_canonical_id(s.meld.get_word(word, meld_bits::MELD)?)? }
            }
        })
    }
    pub fn discard_tile(&self, e: i32) -> Res<i32> {
        self.discard(e, discard::TILE)
    }
    pub fn discard_aka(&self, e: i32) -> Res<bool> {
        Ok(self.discard(e, discard::AKA)? != 0)
    }
    pub fn discard_tsumogiri(&self, e: i32) -> Res<bool> {
        Ok(self.discard(e, discard::TSUMOGIRI)? != 0)
    }
    pub fn discard_riichi(&self, e: i32) -> Res<bool> {
        Ok(self.discard(e, discard::RIICHI)? != 0)
    }
    /// The relative seat that called this discard (-1 if none); the call is event `e + 1`.
    pub fn discard_called_by(&self, e: i32) -> Res<i32> {
        self.discard(e, discard::CALLED_BY)
    }
    /// The meld at a meld or kakan event (a pon later upgraded is still a pon at its own event).
    pub fn meld(&self, e: i32) -> Res<Meld> {
        let word = self.event_word(e)?;
        require_kind(e, word, EventKind::Meld)?;
        Meld::from_canonical_id(schema().meld.get_word(word, meld_bits::MELD)?)
    }

    /// `kanDoraEvent`: the event right before kan dora `kan` is shown: an ankan's own event; for a daiminkan or kakan,
    /// its author's next event (the discard or the next kan), the engine's reveal rule.
    pub fn kan_dora_event(&self, kan: i32) -> Res<i32> {
        check_index(kan, self.kan_dora_indicators()?)?;
        let mut seen = 0;
        for e in 0..self.events {
            if self.event_kind(e)? != EventKind::Meld {
                continue;
            }
            let m = self.meld(e)?;
            if !m.is_kan() {
                continue;
            }
            let this = seen;
            seen += 1;
            if this < kan {
                continue;
            }
            if m.kind() == MeldKind::Ankan {
                return Ok(e);
            }
            let author = self.event_author(e)?;
            for next in e + 1..self.events {
                if self.event_author(next)? == author {
                    return Ok(next);
                }
            }
            return Err(format!("kan dora {kan} is shown before its author acts again"));
        }
        Err(format!("kan dora {kan} is shown without its kan"))
    }

    pub fn action(&self, a: i32) -> Res<Action> {
        check_index(a, self.actions)?;
        Ok(self.legal[a as usize])
    }
    pub fn legal(&self) -> &[Action] {
        &self.legal
    }
    /// Discards allowed after legal action `a` (chi and pon only; 0 for the rest).
    pub fn call_discards_of(&self, a: i32) -> Res<i32> {
        check_index(a, self.actions)?;
        schema().legal.get(self.words, self.at(Section::Legal), a as usize, legal_bits::CALL_DISCARDS)
    }
    /// The `index`-th post-call discard (all chi/pon actions' discards, in legal order).
    pub fn call_discard(&self, index: i32) -> Res<Action> {
        check_index(index, self.call_discards)?;
        Action::from_index(schema().call_discard.get(
            self.words,
            self.at(Section::CallDiscard),
            index as usize,
            call_discard::ACTION,
        )?)
    }
    /// The twin representative of legal action `a`: the lowest-numbered twin (itself if none before it).
    pub fn representative(&self, a: i32) -> Res<i32> {
        check_index(a, self.actions)?;
        Ok(self.representatives[a as usize] as i32)
    }
    /// Transitions of legal action `a`: 0 for a non-representative twin, one per post-call discard for chi/pon, else 1.
    pub fn transitions_of(&self, a: i32) -> Res<i32> {
        if self.representative(a)? != a {
            return Ok(0);
        }
        if schema::has_call_discards(self.legal[a as usize].action_type()) {
            self.call_discards_of(a)
        } else {
            Ok(1)
        }
    }
    /// The sum of `transitions_of` (what the writer puts in the header).
    pub fn count_transitions(&self) -> Res<i32> {
        let mut total = 0;
        for a in 0..self.actions {
            total += self.transitions_of(a)?;
        }
        Ok(total)
    }
    /// The win number of a ron/tsumo legal action (-1 for other actions).
    pub fn win_of(&self, a: i32) -> Res<i32> {
        if !schema::has_win(self.action(a)?.action_type()) {
            return Ok(-1);
        }
        Ok(self.legal[..a as usize].iter().filter(|x| schema::has_win(x.action_type())).count() as i32)
    }
    /// Han without ura (0 for a yakuman).
    pub fn win_han(&self, w: i32) -> Res<i32> {
        self.win(w, win_bits::HAN)
    }
    pub fn win_fu_code(&self, w: i32) -> Res<i32> {
        self.win(w, win_bits::FU_CODE)
    }
    pub fn win_yakuman(&self, w: i32) -> Res<i32> {
        self.win(w, win_bits::YAKUMAN)
    }
    pub fn win_pao(&self, w: i32) -> Res<bool> {
        Ok(self.win(w, win_bits::PAO)? != 0)
    }
    pub fn win_ura_eligible(&self, w: i32) -> Res<bool> {
        Ok(self.win(w, win_bits::URA_ELIGIBLE)? != 0)
    }
    pub fn win_ura_indicators(&self, w: i32) -> Res<i32> {
        self.win(w, win_bits::URA_INDICATORS)
    }
    pub fn win_settlement(&self, w: i32) -> Res<SettlementAssumption> {
        Ok(if self.win(w, win_bits::SETTLEMENT)? == 0 {
            SettlementAssumption::ExactTsumo
        } else {
            SettlementAssumption::SoleRon
        })
    }
    /// Rank of relative seat `seat` after the win (0 = top, ties by seat).
    pub fn win_rank(&self, w: i32, seat: i32) -> Res<i32> {
        check_index(w, self.wins)?;
        schema().win.get_at(self.words, self.at(Section::Win), w as usize, win_bits::RANK, seat)
    }
    /// Points moved to relative seat `seat` (received positive; no ura; a ron without honba).
    pub fn win_payment(&self, w: i32, seat: i32) -> Res<i32> {
        check_index(w, self.wins)?;
        Ok(decode_points(schema().win.get_at(self.words, self.at(Section::Win), w as usize, win_bits::PAYMENT, seat)?))
    }

    fn at(&self, section: Section) -> usize {
        self.base + self.start[section as usize]
    }
    fn header(&self, field: usize) -> Res<i32> {
        schema().header.get(self.words, self.base, 0, field)
    }
    fn seat(&self, seat: i32, field: usize) -> Res<i32> {
        check_index(seat, NUM_PLAYERS)?;
        schema().seat.get(self.words, self.at(Section::Seat), seat as usize, field)
    }
    fn discard(&self, e: i32, field: usize) -> Res<i32> {
        let word = self.event_word(e)?;
        require_kind(e, word, EventKind::Discard)?;
        schema().discard.get_word(word, field)
    }
    fn event_word(&self, e: i32) -> Res<u64> {
        check_index(e, self.events)?;
        schema().event.record(self.words, self.at(Section::Event), e as usize)
    }
    fn win(&self, w: i32, field: usize) -> Res<i32> {
        check_index(w, self.wins)?;
        schema().win.get(self.words, self.at(Section::Win), w as usize, field)
    }

    fn find_representatives(&mut self) {
        self.representatives.clear();
        for a in 0..self.legal.len() {
            let me = &self.legal[a];
            let mut found = a;
            if twins::discard(me) {
                for other in 0..a {
                    let candidate = &self.legal[other];
                    if candidate.tile_type() == me.tile_type() && twins::same(me, candidate) {
                        found = other;
                        break;
                    }
                }
            }
            self.representatives.push(found);
        }
    }

    fn scan_events(&mut self) -> Res<()> {
        let s = schema();
        let at = self.at(Section::Event);
        let mut seats = 0;
        let mut melds = false;
        let mut e = 0;
        while e < self.events && (seats != ALL_SEATS || !melds) {
            let word = s.event.record(self.words, at, e as usize)?;
            if s.event.get_word(word, event::KIND)? == EventKind::Discard as i32 {
                seats |= 1 << s.event.get_word(word, event::AUTHOR)?;
            } else {
                melds = true;
            }
            e += 1;
        }
        self.discarded_seats = seats;
        self.meld_made = melds;
        Ok(())
    }

    fn own_draw(&self) -> Res<bool> {
        Ok(self.last_event()? == Some(LastEvent::Draw) && self.last_event_seat()? == 0)
    }
}

fn kind_of(ordinal: i32) -> EventKind {
    if ordinal == 0 {
        EventKind::Discard
    } else {
        EventKind::Meld
    }
}

fn require_kind(e: i32, word: u64, kind: EventKind) -> Res<()> {
    if kind_of(schema().event.get_word(word, event::KIND)?) != kind {
        let name = if kind == EventKind::Discard { "DISCARD" } else { "MELD" };
        return Err(format!("public event {e} is not a {name} event"));
    }
    Ok(())
}

fn check_index(index: i32, length: i32) -> Res<()> {
    if index < 0 || index >= length {
        return Err(format!("Index {index} out of bounds for length {length}"));
    }
    Ok(())
}
