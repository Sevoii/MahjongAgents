// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/observe/ObservationSchema.java` and the parts of `prism/Limits.java` it uses: the layout of the
//! observation record O. O is a run of `long` words in sections, in this order:
//!
//! | section | records | layout |
//! |---|---|---|
//! | HEADER | 1 | 2 x 64-bit unit |
//! | SEAT | 4 (relative seats) | 32-bit |
//! | HAND | 1 | 2 x 64-bit unit, a 3-bit count per tile type |
//! | EVENT | header EVENTS | 16-bit, a head (kind, author) then DISCARD or MELD fields |
//! | LEGAL | header LEGAL_ACTIONS | 16-bit |
//! | CALL_DISCARD | header CALL_DISCARDS | 16-bit |
//! | WIN | header WINS | 2 x 64-bit unit |
//!
//! A field stores `value - min`, so an all-zero record reads every field's minimum; the writer never writes a minimum.
//! The schema fingerprint (`SchemaDigest`) is not ported: `tests/observation_layout` compares each layout's
//! `describe()` text with Java's, which is what the fingerprint hashes.
use std::sync::OnceLock;

use super::codec::{BitLayout, FieldSpec};
use crate::action::{ActionType, ACTION_SPACE_SIZE};
use crate::dora::MAX_INDICATORS;
use crate::round::event_log::{MAX_PUBLIC_EVENTS, MAX_WALL};
use crate::round::NUM_PLAYERS;
use crate::scoring::score_math;
use crate::scoring::{yaku_bits, ScoringYaku};
use crate::tile::{NUM_TILE_TYPES, TILES_PER_TYPE};

type Res<T> = Result<T, String>;

// ---------------------------------------------------------------- Limits
/// `Limits.MAX_INDICATORS`.
pub const LIMIT_INDICATORS: i32 = MAX_INDICATORS as i32;
/// `Limits.AKA_TILES`.
pub const AKA_TILES: i32 = 3;
/// `Limits.MAX_LEGAL_ACTIONS`.
pub const MAX_LEGAL_ACTIONS: usize = 32;
/// `Limits.MAX_TRANSITIONS`.
pub const MAX_TRANSITIONS: i32 = 192;
/// `Limits.MAX_CALL_DISCARDS`.
pub const MAX_CALL_DISCARDS: i32 = 11;
/// `Limits.MAX_KYOTAKU`.
pub const MAX_KYOTAKU: i32 = 100;
/// `Limits.MAX_DORA`.
pub const MAX_DORA: i32 = LIMIT_INDICATORS * TILES_PER_TYPE as i32 + AKA_TILES;
/// `Limits.MELD_IDS`: meld types (5) x tile types x relative sources (4) x chi call positions (3) x aka sources (4).
pub const MELD_IDS: i32 = 5 * NUM_TILE_TYPES as i32 * 4 * 3 * 4;
/// `HanchanProgression.WEST_END_KYOKU`.
pub const WEST_END_KYOKU: i32 = 11;

/// `Limits.MAX_FU_CODE` (`ScoreMath.encodeFuCode(110)`).
pub fn max_fu_code() -> i32 {
    score_math::encode_fu_code(110).expect("110 fu has a code")
}

/// `Limits.MAX_WIN_HAN`: every non-yakuman yaku at its larger han, plus every dora.
pub fn max_win_han() -> i32 {
    let han: i32 = ScoringYaku::ALL
        .iter()
        .filter(|yaku| !yaku.is_yakuman())
        .map(|yaku| yaku.han(true).max(yaku.han(false)))
        .sum();
    han + MAX_DORA
}

/// `Limits.MAX_YAKUMAN`.
pub fn max_yakuman() -> i32 {
    yaku_bits::yakuman_count(u64::MAX)
}

// ---------------------------------------------------------------- schema constants
/// `ObservationSchema.POINT_UNIT`.
pub const POINT_UNIT: i32 = 100;
const POINT_BITS: i32 = 16;
/// `ObservationSchema.MAX_HONBA`.
pub const MAX_HONBA: i32 = 255;
const AKA_MASK: i32 = (1 << AKA_TILES) - 1;

/// `ObservationSchema.Section`, in record order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Header,
    Seat,
    Hand,
    Event,
    Legal,
    CallDiscard,
    Win,
}

impl Section {
    pub const ALL: [Section; 7] =
        [Section::Header, Section::Seat, Section::Hand, Section::Event, Section::Legal, Section::CallDiscard, Section::Win];

    /// The section's `long`s in the record at `base` (the variable sections read their counts from the header).
    pub fn longs(self, words: &[u64], base: usize) -> Res<usize> {
        let s = schema();
        Ok(match self {
            Section::Header => s.header.longs(1),
            Section::Seat => s.seat.longs(NUM_PLAYERS),
            Section::Hand => s.hand.longs(1),
            Section::Event => s.event.longs(s.header.get(words, base, 0, header::EVENTS)?),
            Section::Legal => s.legal.longs(s.header.get(words, base, 0, header::LEGAL_ACTIONS)?),
            Section::CallDiscard => s.call_discard.longs(s.header.get(words, base, 0, header::CALL_DISCARDS)?),
            Section::Win => s.win.longs(s.header.get(words, base, 0, header::WINS)?),
        })
    }
}

/// `ObservationSchema.EventKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Discard,
    Meld,
}

/// `ObservationSchema.LastEvent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastEvent {
    Draw,
    Discard,
    KanAttempt,
}

/// Field indexes of `HeaderBits`.
pub mod header {
    pub const DECISION_KIND: usize = 0;
    pub const OBSERVER: usize = 1;
    pub const DEALER: usize = 2;
    pub const KYOKU: usize = 3;
    pub const HONBA: usize = 4;
    pub const KYOTAKU: usize = 5;
    pub const WALL: usize = 6;
    pub const FURITEN_TEMPORARY: usize = 7;
    pub const LAST_EVENT: usize = 8;
    pub const LAST_EVENT_SEAT: usize = 9;
    pub const LAST_EVENT_TILE: usize = 10;
    pub const LAST_EVENT_AKA: usize = 11;
    pub const LAST_EVENT_RINSHAN: usize = 12;
    pub const LAST_KAN_KIND: usize = 13;
    pub const DEFERRED_DORA: usize = 14;
    pub const HAND_AKA: usize = 15;
    pub const INDICATORS: usize = 16;
    pub const INDICATOR: usize = 17;
    pub const INDICATOR_AKA: usize = 18;
    pub const EVENTS: usize = 19;
    pub const LEGAL_ACTIONS: usize = 20;
    pub const TRANSITIONS: usize = 21;
    pub const CALL_DISCARDS: usize = 22;
    pub const WINS: usize = 23;
}

/// Field indexes of `SeatBits`.
pub mod seat {
    pub const SCORE: usize = 0;
    pub const RIICHI: usize = 1;
    pub const IPPATSU: usize = 2;
}

/// Field index of `HandBits`.
pub mod hand {
    pub const COUNT: usize = 0;
}

/// Field indexes of `EventBits` (the common head of an event record).
pub mod event {
    pub const KIND: usize = 0;
    pub const AUTHOR: usize = 1;
}

/// Field indexes of `DiscardBits` (after the event head).
pub mod discard {
    pub const TILE: usize = 0;
    pub const AKA: usize = 1;
    pub const TSUMOGIRI: usize = 2;
    pub const RIICHI: usize = 3;
    pub const CALLED_BY: usize = 4;
}

/// Field index of `MeldBits` (after the event head).
pub mod meld {
    pub const MELD: usize = 0;
}

/// Field indexes of `LegalBits`.
pub mod legal {
    pub const ACTION: usize = 0;
    pub const CALL_DISCARDS: usize = 1;
}

/// Field index of `CallDiscardBits`.
pub mod call_discard {
    pub const ACTION: usize = 0;
}

/// Field indexes of `WinBits`.
pub mod win {
    pub const HAN: usize = 0;
    pub const FU_CODE: usize = 1;
    pub const YAKUMAN: usize = 2;
    pub const PAO: usize = 3;
    pub const URA_ELIGIBLE: usize = 4;
    pub const URA_INDICATORS: usize = 5;
    pub const SETTLEMENT: usize = 6;
    pub const RANK: usize = 7;
    pub const PAYMENT: usize = 8;
}

/// The nine layouts (`ObservationSchema.HEADER` ... `WIN`).
#[derive(Debug)]
pub struct Schema {
    pub header: BitLayout,
    pub seat: BitLayout,
    pub hand: BitLayout,
    pub event: BitLayout,
    pub discard: BitLayout,
    pub meld: BitLayout,
    pub legal: BitLayout,
    pub call_discard: BitLayout,
    pub win: BitLayout,
}

fn flag(name: &'static str) -> FieldSpec {
    FieldSpec::new(name, 0, 1)
}
fn up_to(name: &'static str, max: i32) -> FieldSpec {
    FieldSpec::new(name, 0, max)
}
fn optional(name: &'static str, max: i32) -> FieldSpec {
    FieldSpec::new(name, -1, max)
}
fn signed(name: &'static str, bits: i32) -> FieldSpec {
    FieldSpec::new(name, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
}

fn build() -> Res<Schema> {
    let seats = NUM_PLAYERS;
    let tiles = NUM_TILE_TYPES as i32;
    let header = BitLayout::of(
        "ObservationSchema$HeaderBits",
        vec![
            up_to("DECISION_KIND", 3), // EngineDecisionKind
            up_to("OBSERVER", seats - 1),
            up_to("DEALER", seats - 1),
            up_to("KYOKU", WEST_END_KYOKU),
            up_to("HONBA", MAX_HONBA),
            up_to("KYOTAKU", MAX_KYOTAKU),
            up_to("WALL", MAX_WALL as i32),
            flag("FURITEN_TEMPORARY"),
            optional("LAST_EVENT", 2), // LastEvent
            optional("LAST_EVENT_SEAT", seats - 1),
            optional("LAST_EVENT_TILE", tiles - 1),
            flag("LAST_EVENT_AKA"),
            flag("LAST_EVENT_RINSHAN"),
            optional("LAST_KAN_KIND", 2), // TurnEvent.KanKind
            flag("DEFERRED_DORA"),
            up_to("HAND_AKA", AKA_MASK),
            FieldSpec::new("INDICATORS", 1, LIMIT_INDICATORS),
            up_to("INDICATOR", tiles - 1).times(LIMIT_INDICATORS),
            up_to("INDICATOR_AKA", AKA_MASK),
            up_to("EVENTS", MAX_PUBLIC_EVENTS as i32),
            FieldSpec::new("LEGAL_ACTIONS", 1, MAX_LEGAL_ACTIONS as i32),
            up_to("TRANSITIONS", MAX_TRANSITIONS),
            up_to("CALL_DISCARDS", MAX_TRANSITIONS),
            up_to("WINS", MAX_LEGAL_ACTIONS as i32),
        ],
        64,
    )?;
    let seat = BitLayout::of(
        "ObservationSchema$SeatBits",
        vec![signed("SCORE", POINT_BITS), up_to("RIICHI", 2), flag("IPPATSU")],
        32,
    )?;
    let hand = BitLayout::of(
        "ObservationSchema$HandBits",
        vec![up_to("COUNT", TILES_PER_TYPE as i32).times(tiles)],
        64,
    )?;
    let event = BitLayout::of("ObservationSchema$EventBits", vec![up_to("KIND", 1), up_to("AUTHOR", seats - 1)], 16)?;
    let discard = BitLayout::following(
        &event,
        "ObservationSchema$DiscardBits",
        vec![
            up_to("TILE", tiles - 1),
            flag("AKA"),
            flag("TSUMOGIRI"),
            flag("RIICHI"),
            optional("CALLED_BY", seats - 1),
        ],
    )?;
    let meld = BitLayout::following(&event, "ObservationSchema$MeldBits", vec![up_to("MELD", MELD_IDS - 1)])?;
    if discard.units() != event.units() || meld.units() != event.units() {
        return Err("event records of each kind must have the same length".into());
    }
    let legal = BitLayout::of(
        "ObservationSchema$LegalBits",
        vec![up_to("ACTION", ACTION_SPACE_SIZE - 1), up_to("CALL_DISCARDS", MAX_CALL_DISCARDS)],
        16,
    )?;
    let call_discard =
        BitLayout::of("ObservationSchema$CallDiscardBits", vec![up_to("ACTION", ACTION_SPACE_SIZE - 1)], 16)?;
    let win = BitLayout::of(
        "ObservationSchema$WinBits",
        vec![
            up_to("HAN", max_win_han()),
            up_to("FU_CODE", max_fu_code()),
            up_to("YAKUMAN", max_yakuman()),
            flag("PAO"),
            flag("URA_ELIGIBLE"),
            up_to("URA_INDICATORS", LIMIT_INDICATORS),
            up_to("SETTLEMENT", 1), // SettlementAssumption
            up_to("RANK", seats - 1).times(seats),
            signed("PAYMENT", POINT_BITS).times(seats),
        ],
        64,
    )?;
    Ok(Schema { header, seat, hand, event, discard, meld, legal, call_discard, win })
}

/// The shared layouts (built once, like Java's static fields).
pub fn schema() -> &'static Schema {
    static SCHEMA: OnceLock<Schema> = OnceLock::new();
    SCHEMA.get_or_init(|| build().expect("observation schema"))
}

/// `ObservationSchema.longs`: the record's total `long`s.
pub fn longs(words: &[u64], base: usize) -> Res<usize> {
    let mut total = 0;
    for section in Section::ALL {
        total += section.longs(words, base)?;
    }
    Ok(total)
}

/// `ObservationSchema.place`: each section's start (relative to `base`) into `start`; returns the total.
pub fn place(words: &[u64], base: usize, start: &mut [usize; 7]) -> Res<usize> {
    let mut at = 0;
    for section in Section::ALL {
        start[section as usize] = at;
        at += section.longs(words, base)?;
    }
    Ok(at)
}

/// Chi and pon carry the discards allowed after them.
pub fn has_call_discards(t: ActionType) -> bool {
    t == ActionType::Chi || t == ActionType::Pon
}

/// Ron and tsumo carry a win projection.
pub fn has_win(t: ActionType) -> bool {
    t == ActionType::RonAgari || t == ActionType::TsumoAgari
}

pub fn encode_points(points: i32) -> Res<i32> {
    if points % POINT_UNIT != 0 {
        return Err(format!("points are not a multiple of {POINT_UNIT}: {points}"));
    }
    Ok(points / POINT_UNIT)
}

pub fn decode_points(stored: i32) -> i32 {
    stored * POINT_UNIT
}

/// `encodeFu`: fu above 110 only happens with 3+ han, where it no longer changes the points; it is clamped there.
pub fn encode_fu(han: i32, fu: i32) -> Res<i32> {
    let max_fu = score_math::decode_fu_code(max_fu_code())?;
    if han >= 3 && fu > max_fu {
        Ok(max_fu_code())
    } else {
        score_math::encode_fu_code(fu)
    }
}
