// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/input/InputSchema.java`, `FieldSpec.java`, `TokenLayout.java`, `Ids.java`, `PriorFeatures.java` and
//! `prism/codec/Bfloat16.java`: the token fields, their vocabularies and columns, the tensors of a view block and
//! the transition key codes.
//!
//! Java's field enums become index modules (`round::KYOKU`, ...) over one `&[FieldSpec]` table per token type; the
//! value enums a field takes are passed as their ordinal (`-1` for Java's `null`, which [`ids_of`] maps to 0).
use crate::observe::schema::{max_fu_code, max_yakuman, MAX_DORA as LIMIT_DORA};
use crate::round::event_log::{MAX_DISCARDS, MAX_PUBLIC_EVENTS, MAX_WALL};
use crate::tile::{NUM_TILE_TYPES, TILES_PER_TYPE};

type Res<T> = Result<T, String>;

pub const SEATS: usize = 4;
pub const TILES: usize = NUM_TILE_TYPES;
pub const MAX_VOCABULARY: i32 = 256;
pub const EVENT_CAPACITY: i32 = 128;
pub const STICK_SATURATION: i32 = 16;
pub const HAN_SATURATION: i32 = 13;
pub const POINT_SCALE: f32 = 10_000.0;
pub const LIVE_TILE_SCALE: f32 = 16.0;

/// `Limits` of `prism`.
pub const MAX_INDICATORS: usize = crate::dora::MAX_INDICATORS;
pub const MAX_EVENT_TOKENS: usize = MAX_PUBLIC_EVENTS + MAX_INDICATORS - 1;
pub const MAX_LEGAL_ACTIONS: usize = crate::observe::schema::MAX_LEGAL_ACTIONS;
pub const MAX_TRANSITIONS: usize = crate::observe::schema::MAX_TRANSITIONS as usize;
pub const MAX_DRAWS_PER_SEAT: i32 = MAX_WALL.div_ceil(SEATS) as i32;
pub const MAX_OPEN_YAKUHAI_HAN: i32 = 5;
pub const MAX_SHANTEN: i32 = 6;
pub const MAX_STANDARD_SHANTEN: i32 = 8;
pub const MAX_CHIITOI_SHANTEN: i32 = 6;
pub const MAX_KOKUSHI_SHANTEN: i32 = 13;
pub const MAX_WAIT_KINDS: usize = 13;
pub const MAX_MELDS: i32 = 4;
pub const MAX_KANS: i32 = 4;
/// `BatchPlan.FIXED_TOKENS`: one round, four seat and 34 tile tokens per row before its events.
pub const FIXED_TOKENS: usize = 1 + SEATS + TILES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    Flag,
    Count,
    Id,
    Enum,
    /// v4: a number in steps of 1 / `unit`
    Level,
}

impl Coding {
    pub fn name(self) -> &'static str {
        ["FLAG", "COUNT", "ID", "ENUM", "LEVEL"][self as usize]
    }
}

/// `FieldSpec` (the value enum is checked by its vocabulary only).
#[derive(Clone, Copy, Debug)]
pub struct FieldSpec {
    pub name: &'static str,
    pub coding: Coding,
    pub vocabulary: i32,
    pub repeats: i32,
    /// what the network divides a LEVEL by (1 for the others)
    pub unit: i32,
}

const fn flag(name: &'static str) -> FieldSpec {
    FieldSpec { name, coding: Coding::Flag, vocabulary: 2, repeats: 1, unit: 1 }
}
const fn count(name: &'static str, max: i32) -> FieldSpec {
    FieldSpec { name, coding: Coding::Count, vocabulary: max + 1, repeats: 1, unit: 1 }
}
const fn ids(name: &'static str, kinds: i32) -> FieldSpec {
    FieldSpec { name, coding: Coding::Id, vocabulary: kinds + 1, repeats: 1, unit: 1 }
}
/// `FieldSpec.of(enum)`: one more than the enum's constants (0 is `null`).
const fn of(name: &'static str, constants: i32) -> FieldSpec {
    FieldSpec { name, coding: Coding::Enum, vocabulary: constants + 1, repeats: 1, unit: 1 }
}
const fn level(name: &'static str, max: i32, unit: i32) -> FieldSpec {
    FieldSpec { name, coding: Coding::Level, vocabulary: max + 1, repeats: 1, unit }
}
const fn times(spec: FieldSpec, repeats: i32) -> FieldSpec {
    FieldSpec { repeats, ..spec }
}

/// Constants of the value enums (ordinals are their declaration order, as in Java).
pub const DECISION_KINDS: i32 = 4;
pub const WINDS: i32 = 4;
pub const LAST_EVENTS: i32 = 3;
pub const KAN_KINDS: i32 = 3;
pub const RIICHI_STATES: i32 = 3;
pub const OPEN_SUITS: i32 = 4;
pub const PASS_GRADES: i32 = 14;
pub const SAFETIES: usize = 3;
pub const PUBLIC_EVENTS: i32 = 7;
pub const AKA_SOURCES: i32 = 4;
pub const ACTION_TYPES: i32 = 11;
pub const TILE_SELECTIONS: i32 = 5;
pub const FURITENS: i32 = 3;
pub const WAIT_CLASSES: i32 = 4;

/// `PublicEvent`.
pub mod public_event {
    pub const DISCARD: i32 = 0;
    pub const DORA_INDICATOR: i32 = 6;
}
/// `OpenSuit.HONORS`.
pub const OPEN_SUIT_HONORS: i32 = 3;
/// `Safety`.
pub mod safety {
    pub const GENBUTSU: usize = 0;
    pub const PASSED_AFTER_RIICHI: usize = 1;
    pub const PASSED_THIS_CYCLE: usize = 2;
}
/// `Furiten`.
pub mod furiten {
    pub const DISCARD: i32 = 0;
    pub const TEMPORARY: i32 = 1;
    pub const RIICHI_PERSISTENT: i32 = 2;
}
/// `WaitClass`.
pub mod wait_class {
    pub const TSUMO_ONLY: i32 = 0;
    pub const HAN_1_2: i32 = 1;
    pub const HAN_3_5: i32 = 2;
    pub const HAN_6_PLUS: i32 = 3;
}

/// `PassGrade`: base points of the scored grades (`NOT_NEEDED` and `UNREACHABLE` have none).
pub mod pass_grade {
    pub const NOT_NEEDED: i32 = 0;
    pub const UNREACHABLE: i32 = 13;
    /// Base points of grades 1..=12.
    pub const SCORED: [i32; 12] = [240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000];
    /// Ordinal of `SCORED[i]`.
    pub const fn scored(i: usize) -> i32 {
        i as i32 + 1
    }
}

/// `ActionRole`, in order: DISCARD, RIICHI, CALL, KAN, TSUMO, RON, KYUSHU, PASS.
pub mod role {
    use crate::action::ActionType;
    pub const DISCARD: i32 = 0;
    pub const RIICHI: i32 = 1;
    pub const PASS: i32 = 7;
    pub fn of(t: ActionType) -> i32 {
        match t {
            ActionType::Dahai => DISCARD,
            ActionType::RiichiDahai => RIICHI,
            ActionType::Chi | ActionType::Pon | ActionType::Daiminkan => 2,
            ActionType::Ankan | ActionType::Kakan => 3,
            ActionType::TsumoAgari => 4,
            ActionType::RonAgari => 5,
            ActionType::KyushuKyuhai => 6,
            ActionType::Pass => PASS,
        }
    }
}

macro_rules! fields {
    ($module:ident, $table:ident, [$($index:literal $field:ident = $spec:expr),* $(,)?]) => {
        pub mod $module {
            $(pub const $field: usize = $index;)*
        }
        pub const $table: &[FieldSpec] = &[$($spec),*];
    };
}

fields!(round, ROUND_FIELDS, [
    0 DECISION_KIND = of("DECISION_KIND", DECISION_KINDS),
    1 ROUND_WIND = of("ROUND_WIND", WINDS),
    2 KYOKU = ids("KYOKU", 11 + 1),
    3 HONBA = count("HONBA", STICK_SATURATION),
    4 KYOTAKU = count("KYOTAKU", STICK_SATURATION),
    5 DRAWS_LEFT = count("DRAWS_LEFT", MAX_DRAWS_PER_SEAT),
    6 KANS = count("KANS", MAX_KANS),
    7 LAST_LIVE_TILE = flag("LAST_LIVE_TILE"),
    8 FIRST_CYCLE = flag("FIRST_CYCLE"),
    9 CALL_MADE = flag("CALL_MADE"),
    10 WEST_POSSIBLE = flag("WEST_POSSIBLE"),
    11 FURITEN_DISCARD = flag("FURITEN_DISCARD"),
    12 FURITEN_TEMPORARY = flag("FURITEN_TEMPORARY"),
    13 FURITEN_RIICHI = flag("FURITEN_RIICHI"),
    14 LAST_EVENT = of("LAST_EVENT", LAST_EVENTS),
    15 LAST_EVENT_SEAT = ids("LAST_EVENT_SEAT", SEATS as i32),
    16 LAST_EVENT_TILE = ids("LAST_EVENT_TILE", TILES as i32),
    17 LAST_EVENT_AKA = flag("LAST_EVENT_AKA"),
    18 LAST_EVENT_RINSHAN = flag("LAST_EVENT_RINSHAN"),
    19 LAST_KAN_KIND = of("LAST_KAN_KIND", KAN_KINDS),
    20 DEFERRED_DORA = flag("DEFERRED_DORA"),
]);

fields!(seat, SEAT_FIELDS, [
    0 RELATIVE_SEAT = ids("RELATIVE_SEAT", SEATS as i32),
    1 WIND = of("WIND", WINDS),
    2 RANK = ids("RANK", SEATS as i32),
    3 RIICHI = of("RIICHI", RIICHI_STATES),
    4 IPPATSU = flag("IPPATSU"),
    5 MENZEN = flag("MENZEN"),
    6 BEFORE_FIRST_DISCARD = flag("BEFORE_FIRST_DISCARD"),
    7 MELDS = count("MELDS", MAX_MELDS),
    8 KANS = count("KANS", MAX_KANS),
    9 DISCARDS = count("DISCARDS", MAX_DISCARDS as i32),
    10 OPEN_YAKUHAI_HAN = count("OPEN_YAKUHAI_HAN", MAX_OPEN_YAKUHAI_HAN),
    11 OPEN_SUIT = of("OPEN_SUIT", OPEN_SUITS),
    12 OPEN_TANYAO = flag("OPEN_TANYAO"),
    13 OPEN_TRIPLETS = flag("OPEN_TRIPLETS"),
    14 OPEN_DORA = count("OPEN_DORA", LIMIT_DORA),
    15 NAGASHI = flag("NAGASHI"),
    16 PASS_BY_DIRECT_RON = of("PASS_BY_DIRECT_RON", PASS_GRADES),
    17 PASS_BY_OTHER_RON = of("PASS_BY_OTHER_RON", PASS_GRADES),
    18 PASS_BY_TSUMO = of("PASS_BY_TSUMO", PASS_GRADES),
    19 PASSED_BY_RON = of("PASSED_BY_RON", PASS_GRADES),
    20 PASSED_BY_TSUMO = of("PASSED_BY_TSUMO", PASS_GRADES),
]);

fields!(tile, TILE_FIELDS, [
    0 TILE = ids("TILE", TILES as i32),
    1 HAND = count("HAND", TILES_PER_TYPE as i32),
    2 HAND_AKA = flag("HAND_AKA"),
    3 DRAWN = flag("DRAWN"),
    4 VISIBLE = count("VISIBLE", TILES_PER_TYPE as i32),
    5 UNSEEN = count("UNSEEN", TILES_PER_TYPE as i32),
    6 DORA = count("DORA", TILES_PER_TYPE as i32),
    7 UNSEEN_AKA = flag("UNSEEN_AKA"),
    8 OWN_RIVER = flag("OWN_RIVER"),
    9 SAFETY = times(of("SAFETY", SAFETIES as i32), SEATS as i32 - 1),
    10 YAKUHAI = times(count("YAKUHAI", 2), SEATS as i32),
    11 CURRENT_WAIT = flag("CURRENT_WAIT"),
    12 CURRENT_UKEIRE = flag("CURRENT_UKEIRE"),
]);

fields!(event, EVENT_FIELDS, [
    0 KIND = of("KIND", PUBLIC_EVENTS),
    1 AUTHOR = ids("AUTHOR", SEATS as i32),
    2 TILE = ids("TILE", TILES as i32),
    3 AKA = flag("AKA"),
    4 TSUMOGIRI = flag("TSUMOGIRI"),
    5 RIICHI_DECLARATION = flag("RIICHI_DECLARATION"),
    6 CALLED_BY = ids("CALLED_BY", SEATS as i32),
    7 CALLED_TILE = ids("CALLED_TILE", TILES as i32),
    8 SOURCE = ids("SOURCE", SEATS as i32),
    9 AKA_SOURCE = of("AKA_SOURCE", AKA_SOURCES),
    10 DISCARD_INDEX = ids("DISCARD_INDEX", MAX_DISCARDS as i32),
    11 AUTHOR_IN_RIICHI = flag("AUTHOR_IN_RIICHI"),
]);

fields!(transition, TRANSITION_FIELDS, [
    0 ACTION = of("ACTION", ACTION_TYPES),
    1 MAIN_TILE = ids("MAIN_TILE", TILES as i32),
    2 TILE_SELECTION = of("TILE_SELECTION", TILE_SELECTIONS),
    3 CALL_DISCARD = ids("CALL_DISCARD", TILES as i32),
    4 CALL_DISCARD_AKA = flag("CALL_DISCARD_AKA"),
    5 MENZEN = flag("MENZEN"),
    6 SHANTEN = ids("SHANTEN", MAX_SHANTEN + 1),
    7 STANDARD_SHANTEN = ids("STANDARD_SHANTEN", MAX_STANDARD_SHANTEN + 1),
    8 CHIITOI_SHANTEN = ids("CHIITOI_SHANTEN", MAX_CHIITOI_SHANTEN + 1),
    9 KOKUSHI_SHANTEN = ids("KOKUSHI_SHANTEN", MAX_KOKUSHI_SHANTEN + 1),
    10 UKEIRE_KINDS = count("UKEIRE_KINDS", TILES as i32),
    11 WAIT_KINDS = count("WAIT_KINDS", MAX_WAIT_KINDS as i32),
    12 FURITEN = of("FURITEN", FURITENS),
    13 DORA = count("DORA", LIMIT_DORA),
    14 WIN_HAN = count("WIN_HAN", HAN_SATURATION),
    15 WIN_FU = FieldSpec { name: "WIN_FU", coding: Coding::Count, vocabulary: 0, repeats: 1, unit: 1 },
    16 WIN_YAKUMAN = FieldSpec { name: "WIN_YAKUMAN", coding: Coding::Count, vocabulary: 0, repeats: 1, unit: 1 },
    17 URA_INDICATORS = count("URA_INDICATORS", MAX_INDICATORS as i32),
]);

// The tile tokens of the v4 input: no tile id but its rank, suit and honor, every seat's melds, and what discarding the
// tile would leave (`DISCARD_*`, zero for a tile that cannot be discarded).
pub const PROBABILITY_LEVELS: i32 = 128;
const MAX_LIVE_WAITS: i32 = MAX_WAIT_KINDS as i32 * TILES_PER_TYPE as i32;
const LIVE_TILE_UNIT: i32 = LIVE_TILE_SCALE as i32;
pub const PASSED_ABORTS: i32 = 3;
const TILE_GROUPS: i32 = 5;

fields!(tile4, TILE4_FIELDS, [
    0 HAND = count("HAND", TILES_PER_TYPE as i32),
    1 HAND_AKA = flag("HAND_AKA"),
    2 DRAWN = flag("DRAWN"),
    3 VISIBLE = count("VISIBLE", TILES_PER_TYPE as i32),
    4 UNSEEN = count("UNSEEN", TILES_PER_TYPE as i32),
    5 DORA = count("DORA", TILES_PER_TYPE as i32),
    6 UNSEEN_AKA = flag("UNSEEN_AKA"),
    7 OWN_RIVER = flag("OWN_RIVER"),
    8 SAFETY = times(of("SAFETY", SAFETIES as i32), SEATS as i32 - 1),
    9 YAKUHAI = times(count("YAKUHAI", 2), SEATS as i32),
    10 CURRENT_WAIT = flag("CURRENT_WAIT"),
    11 CURRENT_UKEIRE = flag("CURRENT_UKEIRE"),
    12 RANK = ids("RANK", crate::tile::TILE_TYPES_PER_SUIT),
    13 SUIT = ids("SUIT", TILE_GROUPS),
    14 HONOR = ids("HONOR", TILES as i32 - crate::tile::TON),
    15 MELDS = times(count("MELDS", 7), SEATS as i32),
    16 GREEN = flag("GREEN"),
    17 PASSED_SINCE_CHANGE = times(flag("PASSED_SINCE_CHANGE"), SEATS as i32 - 1),
    18 DISCARD_SHANTEN = ids("DISCARD_SHANTEN", MAX_SHANTEN + 1),
    19 DISCARD_UKEIRE_KINDS = count("DISCARD_UKEIRE_KINDS", TILES as i32),
    20 DISCARD_WAIT_KINDS = count("DISCARD_WAIT_KINDS", MAX_WAIT_KINDS as i32),
    21 DISCARD_FURITEN = of("DISCARD_FURITEN", FURITENS),
    22 DISCARD_DORA = count("DISCARD_DORA", LIMIT_DORA),
    23 DISCARD_TENPAI = flag("DISCARD_TENPAI"),
    24 DISCARD_RIICHI = flag("DISCARD_RIICHI"),
    25 DISCARD_HIT_WITHIN = times(level("DISCARD_HIT_WITHIN", PROBABILITY_LEVELS, PROBABILITY_LEVELS), 3),
    26 DISCARD_LIVE_WAITS = level("DISCARD_LIVE_WAITS", MAX_LIVE_WAITS, LIVE_TILE_UNIT),
    27 DISCARD_LIVE_RON_YAKU_WAITS = level("DISCARD_LIVE_RON_YAKU_WAITS", MAX_LIVE_WAITS, LIVE_TILE_UNIT),
    28 DISCARD_LIVE_TSUMO_YAKU_WAITS = level("DISCARD_LIVE_TSUMO_YAKU_WAITS", MAX_LIVE_WAITS, LIVE_TILE_UNIT),
]);

// `SEAT_FIELDS` without the facts read from the seat's melds (the same indices up to DISCARDS).
fields!(seat4, SEAT4_FIELDS, [
    0 RELATIVE_SEAT = SEAT_FIELDS[0],
    1 WIND = SEAT_FIELDS[1],
    2 RANK = SEAT_FIELDS[2],
    3 RIICHI = SEAT_FIELDS[3],
    4 IPPATSU = SEAT_FIELDS[4],
    5 MENZEN = SEAT_FIELDS[5],
    6 BEFORE_FIRST_DISCARD = SEAT_FIELDS[6],
    7 MELDS = SEAT_FIELDS[7],
    8 KANS = SEAT_FIELDS[8],
    9 DISCARDS = SEAT_FIELDS[9],
    10 NAGASHI = SEAT_FIELDS[seat::NAGASHI],
    11 PASS_BY_DIRECT_RON = SEAT_FIELDS[seat::PASS_BY_DIRECT_RON],
    12 PASS_BY_OTHER_RON = SEAT_FIELDS[seat::PASS_BY_OTHER_RON],
    13 PASS_BY_TSUMO = SEAT_FIELDS[seat::PASS_BY_TSUMO],
    14 PASSED_BY_RON = SEAT_FIELDS[seat::PASSED_BY_RON],
    15 PASSED_BY_TSUMO = SEAT_FIELDS[seat::PASSED_BY_TSUMO],
]);

/// `TRANSITION_FIELDS` and the abortive draw the discard causes if nobody wins on it.
pub const TRANSITION4_FIELDS: &[FieldSpec] = &{
    let mut fields = [of("ABORTS", PASSED_ABORTS); 19];
    let mut f = 0;
    while f < TRANSITION_FIELDS.len() {
        fields[f] = TRANSITION_FIELDS[f];
        f += 1;
    }
    fields
};
pub const TRANSITION4_ABORTS: usize = TRANSITION_FIELDS.len();

fields!(relation, RELATION_FIELDS, [
    0 TILE = ids("TILE", TILES as i32),
    1 OWNER = ids("OWNER", SEATS as i32),
    2 EVENT = ids("EVENT", MAX_EVENT_TOKENS as i32 + 1),
    3 OWNER_RIICHI_EVENT = ids("OWNER_RIICHI_EVENT", MAX_EVENT_TOKENS as i32),
    4 OWNER_LAST_DISCARD_EVENT = ids("OWNER_LAST_DISCARD_EVENT", MAX_EVENT_TOKENS as i32),
    5 LINK = ids("LINK", MAX_EVENT_TOKENS as i32),
    6 SAFETY = times(of("SAFETY", SAFETIES as i32), SEATS as i32 - 1),
]);

/// A token type: its field table and columns as constants, so that a write of a known field is a range check and a store.
pub trait Token {
    const NAME: &'static str;
    const FIELDS: &'static [FieldSpec];
    const FIRST: [usize; MAX_FIELDS];
    const WIDTH: usize;
}
const MAX_FIELDS: usize = 32;

const fn first_columns(fields: &[FieldSpec]) -> [usize; MAX_FIELDS] {
    let mut first = [0; MAX_FIELDS];
    let (mut f, mut column) = (0, 0);
    while f < fields.len() {
        first[f] = column;
        column += fields[f].repeats as usize;
        f += 1;
    }
    first
}
const fn width(fields: &[FieldSpec]) -> usize {
    let last = fields.len() - 1;
    first_columns(fields)[last] + fields[last].repeats as usize
}

macro_rules! token {
    ($name:ident, $label:literal, $table:ident) => {
        pub struct $name;
        impl Token for $name {
            const NAME: &'static str = $label;
            const FIELDS: &'static [FieldSpec] = $table;
            const FIRST: [usize; MAX_FIELDS] = first_columns($table);
            const WIDTH: usize = width($table);
        }
    };
}
token!(RoundToken, "RoundField", ROUND_FIELDS);
token!(SeatToken, "SeatField", SEAT_FIELDS);
token!(TileToken, "TileField", TILE_FIELDS);
token!(EventToken, "EventField", EVENT_FIELDS);
token!(TransitionToken, "TransitionField", TRANSITION_FIELDS);
token!(RelationToken, "RelationAttribute", RELATION_FIELDS);
token!(SeatToken4, "SeatField", SEAT4_FIELDS);
token!(TileToken4, "TileField", TILE4_FIELDS);
token!(TransitionToken4, "TransitionField", TRANSITION4_FIELDS);

/// `InputGeneration`, as a type: which input the encoder writes. Round, event and relation tokens have the same columns in
/// both. Epsilon-Prism v760 reads [`V2`], Epsilon-Prism v4.0 reads [`V4`].
pub trait Format: 'static {
    const V4: bool;
    /// `InputGeneration.utility`: what ending the game in each place is worth in the exact fields.
    const UTILITY: [f64; SEATS];
    type Seat: Token;
    type Tile: Token;
    type Transition: Token;
    /// Fields of [`tile`] before HAND and of [`seat`] between DISCARDS and NAGASHI that this input does not have: the
    /// indices of the shared fields after them are this much lower.
    const TILE_SKIPPED: usize;
    const SEAT_SKIPPED: usize;
    /// Codes per transition: one per fixed token, then (v4) one per tile for each [`segment`].
    const CODES: usize;
}
pub struct V2;
pub struct V4;
impl Format for V2 {
    const V4: bool = false;
    const UTILITY: [f64; SEATS] = UTILITY;
    type Seat = SeatToken;
    type Tile = TileToken;
    type Transition = TransitionToken;
    const TILE_SKIPPED: usize = 0;
    const SEAT_SKIPPED: usize = 0;
    const CODES: usize = key_block::KEYS;
}
impl Format for V4 {
    const V4: bool = true;
    const UTILITY: [f64; SEATS] = [1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0];
    type Seat = SeatToken4;
    type Tile = TileToken4;
    type Transition = TransitionToken4;
    const TILE_SKIPPED: usize = tile::HAND - tile4::HAND;
    const SEAT_SKIPPED: usize = seat::NAGASHI - seat4::NAGASHI;
    const CODES: usize = key_block::KEYS + segment::COUNT * TILES;
}

/// The same choice as a value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Generation {
    #[default]
    V2,
    V4,
}

/// `CandidateCodes` (v4): what each tile is to the board (the low digits, the same for a whole decision) and to the
/// transition (the high digits), one code per tile in six segments.
pub mod segment {
    use super::SEATS;
    /// ukeire(2) x own river(2)
    pub const RIVER: usize = 0;
    /// ukeire(2) x dora copies(5)
    pub const DORA: usize = 1;
    /// per relative seat: wait(2) x discarded(2) x safety(4) x riichi(2)
    pub const SEAT: usize = 2;
    pub const COUNT: usize = SEAT + SEATS;
    pub const ROWS: [usize; COUNT] = [4, 10, 32, 32, 32, 32];
    pub const RIVER_UKEIRE: u8 = 2;
    pub const DORA_UKEIRE: u8 = 5;
    pub const SEAT_WAIT: u8 = 16;
    pub const SEAT_DISCARDED: u8 = 8;
    pub const SEAT_SAFETY: u8 = 2;
}

/// One token type: its fields (with the runtime-sized WIN_FU / WIN_YAKUMAN filled in) and `TokenLayout`'s columns.
#[derive(Clone, Debug)]
pub struct TokenLayout {
    pub name: &'static str,
    pub fields: Vec<FieldSpec>,
    pub first_column: Vec<usize>,
    pub width: usize,
}

impl TokenLayout {
    /// A token type's fields, with the vocabularies that are only known at run time.
    pub fn of(name: &'static str, table: &[FieldSpec]) -> TokenLayout {
        let mut fields = table.to_vec();
        for f in &mut fields {
            if f.vocabulary == 0 {
                // Limits.MAX_FU_CODE / MAX_YAKUMAN are computed from the scoring tables at run time
                *f = count(f.name, if f.name == "WIN_FU" { max_fu_code() } else { max_yakuman() });
            }
            assert!(f.vocabulary >= 2 && f.vocabulary <= MAX_VOCABULARY && f.repeats >= 1, "invalid field spec");
        }
        let mut first_column = Vec::with_capacity(fields.len());
        let mut columns = 0usize;
        for f in &fields {
            first_column.push(columns);
            columns += f.repeats as usize;
        }
        TokenLayout { name, fields, first_column, width: columns }
    }

    /// The `InputSchema.descriptor()` line of this type: `NAME:CODING:VOCABxREPEATS,` per field.
    pub fn describe(&self) -> String {
        let mut out = format!("InputSchema${}=", self.name);
        for f in &self.fields {
            out += &format!("{}:{}:{}x{},", f.name, f.coding.name(), f.vocabulary, f.repeats);
        }
        out
    }
}

pub struct Layouts {
    pub round: TokenLayout,
    pub seat: TokenLayout,
    pub tile: TokenLayout,
    pub event: TokenLayout,
    pub transition: TokenLayout,
    pub relation: TokenLayout,
}

pub fn layouts() -> &'static Layouts {
    static L: std::sync::OnceLock<Layouts> = std::sync::OnceLock::new();
    L.get_or_init(|| Layouts {
        round: TokenLayout::of("RoundField", ROUND_FIELDS),
        seat: TokenLayout::of("SeatField", SEAT_FIELDS),
        tile: TokenLayout::of("TileField", TILE_FIELDS),
        event: TokenLayout::of("EventField", EVENT_FIELDS),
        transition: TokenLayout::of("TransitionField", TRANSITION_FIELDS),
        relation: TokenLayout::of("RelationAttribute", RELATION_FIELDS),
    })
}

/// Scalar and exact field scales (`RoundScalar`, `SeatScalar`, `EventScalar`, `TransitionScalar`, `DiscardExact`,
/// `WinExact`, `RiichiExact`), as index modules plus a scale table.
pub mod scalar {
    pub const ROUND_WALL: f32 = 70.0;
    pub const SEAT_SCORE: usize = 0;
    pub const SEAT_GAP_TO_SELF: usize = 1;
    pub const SEAT_SCALES: [f32; 2] = [100_000.0, super::POINT_SCALE];
    pub const EVENT_AGE: f32 = super::EVENT_CAPACITY as f32;
    pub const LIVE_UKEIRE: usize = 0;
    pub const HIT_WITHIN_1: usize = 1;
    pub const LIVE_RON_YAKU_WAITS: usize = 4;
    pub const LIVE_TSUMO_YAKU_WAITS: usize = 5;
    pub const TRANSITION_SCALES: [f32; 6] = [34.0, 1.0, 1.0, 1.0, super::LIVE_TILE_SCALE, super::LIVE_TILE_SCALE];
}

/// `DiscardExact`, in order.
pub mod discard_exact {
    pub const TENPAI: usize = 0;
    pub const LIVE_WAITS: usize = 1;
    pub const RON_ENDS: usize = 2;
    pub const RON_UTILITY: usize = 3;
    pub const RON_POINTS: usize = 4;
    pub const TSUMO_ENDS: usize = 5;
    pub const TSUMO_UTILITY: usize = 6;
    pub const TSUMO_POINTS: usize = 7;
    pub const COUNT: usize = 8;
    pub const SCALES: [f32; COUNT] = [1.0, super::LIVE_TILE_SCALE, 1.0, 1.0, super::POINT_SCALE, 1.0, 1.0, super::POINT_SCALE];
}

/// `WinExact`, in order.
pub mod win_exact {
    pub const ENDS: usize = 0;
    pub const UTILITY: usize = 1;
    pub const RANK_1: usize = 2;
    pub const POINTS: usize = 6;
    pub const RENCHAN: usize = 7;
    pub const PAO: usize = 8;
    pub const URA_ELIGIBLE: usize = 9;
    pub const COUNT: usize = 10;
    pub const SCALES: [f32; COUNT] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, super::POINT_SCALE, 1.0, 1.0, 1.0];
}

/// `RiichiExact`: the `DiscardExact` field each one is the riichi-minus-dama delta of.
pub mod riichi_exact {
    use super::discard_exact as d;
    pub const COUNT: usize = 6;
    pub const SOURCE: [usize; COUNT] = [d::RON_ENDS, d::RON_UTILITY, d::RON_POINTS, d::TSUMO_ENDS, d::TSUMO_UTILITY, d::TSUMO_POINTS];
}

/// `ActionColumn` / `RowColumn` widths.
pub const ACTION_COLUMNS: usize = 6;
pub const ROW_COLUMNS: usize = 7;
pub const ACTION_EXACTS: usize = if win_exact::COUNT > riichi_exact::COUNT { win_exact::COUNT } else { riichi_exact::COUNT };

/// `KeyBlock`: ROUND(1 key, 1 code), SEAT(4, 8), TILE(34, 5*2*5*2).
pub mod key_block {
    use super::{SEATS, TILES};
    pub const ROUND_KEYS: usize = 1;
    pub const SEAT_KEYS: usize = SEATS;
    pub const TILE_KEYS: usize = TILES;
    pub const KEYS: usize = ROUND_KEYS + SEAT_KEYS + TILE_KEYS;
    pub const ROUND_FIRST_KEY: usize = 0;
    pub const SEAT_FIRST_KEY: usize = ROUND_KEYS;
    pub const TILE_FIRST_KEY: usize = ROUND_KEYS + SEAT_KEYS;
    const ROUND_CODES: i32 = 1;
    const SEAT_CODES: i32 = SEATS as i32 * 2;
    const WAIT_DIGITS: i32 = super::WAIT_CLASSES + 1;
    pub const TILE_CODES: i32 = (crate::tile::TILES_PER_TYPE as i32 + 1) * 2 * WAIT_DIGITS * 2;
    pub const CODES: i32 = ROUND_CODES + SEAT_CODES + TILE_CODES;
    pub const ROUND_FIRST_CODE: i32 = 0;
    pub const SEAT_FIRST_CODE: i32 = ROUND_CODES;
    pub const TILE_FIRST_CODE: i32 = ROUND_CODES + SEAT_CODES;

    pub fn seat_code(relative_seat: usize, involved: bool) -> u8 {
        (SEAT_FIRST_CODE + relative_seat as i32 * 2 + involved as i32) as u8
    }
    /// `tileCode(afterCount, ukeire, wait, discarded)`; `wait` is a `WaitClass` ordinal or -1.
    pub fn tile_code(after_count: i32, ukeire: bool, wait: i32, discarded: bool) -> Result<u8, String> {
        if !(0..=crate::tile::TILES_PER_TYPE as i32).contains(&after_count) {
            return Err(format!("Index {after_count} out of bounds for length 5"));
        }
        let mut code = after_count;
        code = code * 2 + ukeire as i32;
        code = code * WAIT_DIGITS + super::ids_of(wait);
        code = code * 2 + discarded as i32;
        Ok((TILE_FIRST_CODE + code) as u8)
    }
}

/// `Axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Row,
    Seat,
    Tile,
    Event,
    Token,
    Transition,
    Action,
}

/// `Tensor`, in block order: (name, axis, element bytes).
pub const TENSORS: [(&str, Axis, usize); 15] = [
    ("ROUND_CATEGORY", Axis::Row, 1),
    ("ROUND_SCALAR", Axis::Row, 2),
    ("SEAT_CATEGORY", Axis::Seat, 1),
    ("SEAT_SCALAR", Axis::Seat, 2),
    ("TILE_CATEGORY", Axis::Tile, 1),
    ("EVENT_CATEGORY", Axis::Event, 1),
    ("EVENT_SCALAR", Axis::Event, 2),
    ("RELATION", Axis::Token, 1),
    ("TRANSITION_CATEGORY", Axis::Transition, 1),
    ("TRANSITION_SCALAR", Axis::Transition, 2),
    ("TRANSITION_CODE", Axis::Transition, 1),
    ("DISCARD_EXACT", Axis::Transition, 4),
    ("ACTION_COLUMN", Axis::Action, 4),
    ("ACTION_EXACT", Axis::Action, 4),
    ("ROW_COLUMN", Axis::Row, 4),
];

/// `Tensor.width()` of every tensor.
pub fn tensor_widths(generation: Generation) -> [usize; TENSORS.len()] {
    fn change<F: Format>(mut w: [usize; TENSORS.len()]) -> [usize; TENSORS.len()] {
        (w[2], w[4], w[8], w[10]) = (F::Seat::WIDTH, F::Tile::WIDTH, F::Transition::WIDTH, F::CODES);
        w
    }
    let w = std::array::from_fn(tensor_width);
    match generation {
        Generation::V2 => w,
        Generation::V4 => change::<V4>(w),
    }
}

/// `Tensor.width()` of the v760 input.
pub fn tensor_width(index: usize) -> usize {
    let l = layouts();
    match index {
        0 => l.round.width,
        1 => 1,
        2 => l.seat.width,
        3 => scalar::SEAT_SCALES.len(),
        4 => l.tile.width,
        5 => l.event.width,
        6 => 1,
        7 => l.relation.width,
        8 => l.transition.width,
        9 => scalar::TRANSITION_SCALES.len(),
        10 => key_block::KEYS,
        11 => discard_exact::COUNT,
        12 => ACTION_COLUMNS,
        13 => ACTION_EXACTS,
        14 => ROW_COLUMNS,
        _ => panic!("no tensor {index}"),
    }
}

/// `Ids.of(enum)` for an ordinal (`-1` is `null`).
pub fn ids_of(ordinal: i32) -> i32 {
    if ordinal < 0 {
        0
    } else {
        ordinal + 1
    }
}

/// `Ids.saturated`.
pub fn saturated(value: i32, saturation: i32) -> Res<i32> {
    if value < 0 {
        return Err(format!("negative count: {value}"));
    }
    Ok(value.min(saturation))
}

/// `Bfloat16.fromFloat`: round to nearest even, refusing values whose bfloat16 is not finite.
pub fn bf16(value: f32) -> Res<u16> {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1) >> 16;
    if rounded & 0x7F80 == 0x7F80 {
        return Err(format!("value is not finite in bfloat16: {value}"));
    }
    Ok(rounded as u16)
}

/// `PriorFeatures`.
pub fn prior_shanten(minimum_shanten: i32) -> f32 {
    let normalized = (minimum_shanten as f32 + 1.0f32) / 9.0f32;
    9.0f32 * normalized - 1f32
}
pub fn prior_ukeire(live_ukeire: i32) -> f32 {
    let scale = TILES as f32 * TILES_PER_TYPE as f32;
    let normalized = live_ukeire as f32 / scale;
    scale * normalized
}

/// `EpsilonUtilityProfile.TENHOU` (`InputSchema.UTILITY`).
pub const UTILITY: [f64; 4] = [2.0 / 3.0, 1.0 / 3.0, 0.0, -1.0];

#[cfg(test)]
mod tests {
    use super::bf16;

    /// `Bfloat16.fromFloat` rounds to nearest, ties to even; the corpus has no exact tie, so it is pinned here.
    #[test]
    fn bf16_rounds_ties_to_even() {
        let of = |bits: u32| bf16(f32::from_bits(bits)).unwrap();
        assert_eq!(of(0x3F80_0000), 0x3F80);
        assert_eq!(of(0x3F80_7FFF), 0x3F80);
        assert_eq!(of(0x3F80_8000), 0x3F80);
        assert_eq!(of(0x3F81_8000), 0x3F82);
        assert_eq!(of(0x3F80_8001), 0x3F81);
        assert_eq!(of(0xBF80_8000), 0xBF80);
        assert!(bf16(f32::INFINITY).is_err() && bf16(f32::NAN).is_err() && bf16(f32::MAX).is_err());
    }
}
