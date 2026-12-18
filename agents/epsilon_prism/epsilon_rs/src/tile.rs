// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/Tile.java` (tile type / physical id constants and helpers).
//!
//! Tile type ids (0-33) and physical ids (0-135, `id / 4` = type, red fives 16/52/88) coincide with riichienv-core's
//! (checked in `tests/tile_mjai.rs`), so [`physical_to_mjai`] / [`mjai_to_physical`] are thin wrappers over riichienv's
//! `parser::tid_to_mjai` / `mjai_to_tid`. Epsilon's own kanji display names (used by `Action::to_string`) are kept here.
//! Helpers that throw in Java (`isHonor`, `name`, ... on an out-of-range type) return `Err` here; `name_of` is
//! crate-private and assumes a valid type.

pub const NUM_TILE_TYPES: usize = 34;
pub const NUM_TILES: usize = 136;
pub const TILES_PER_TYPE: usize = 4;
pub const TILE_TYPES_PER_SUIT: i32 = 9;

pub const SUIT_MAN: i32 = 0;
pub const SUIT_PIN: i32 = 1;
pub const SUIT_SOU: i32 = 2;
pub const SUIT_HONOR: i32 = 3;

pub const M1: i32 = 0;
pub const M5: i32 = 4;
pub const M9: i32 = 8;
pub const P1: i32 = 9;
pub const P5: i32 = 13;
pub const P9: i32 = 17;
pub const S1: i32 = 18;
pub const S5: i32 = 22;
pub const S9: i32 = 26;
pub const TON: i32 = 27;
pub const NAN: i32 = 28;
pub const SHA: i32 = 29;
pub const PEI: i32 = 30;
pub const HAKU: i32 = 31;
pub const HATSU: i32 = 32;
pub const CHUN: i32 = 33;

/// Terminal-or-honor tile types as a 34-bit mask.
pub const TERMINAL_OR_HONOR_TYPE_MASK: u64 = (1 << M1)
    | (1 << M9)
    | (1 << P1)
    | (1 << P9)
    | (1 << S1)
    | (1 << S9)
    | (1 << TON)
    | (1 << NAN)
    | (1 << SHA)
    | (1 << PEI)
    | (1 << HAKU)
    | (1 << HATSU)
    | (1 << CHUN);

pub const AKA_M5_ID: i32 = M5 * TILES_PER_TYPE as i32;
pub const AKA_P5_ID: i32 = P5 * TILES_PER_TYPE as i32;
pub const AKA_S5_ID: i32 = S5 * TILES_PER_TYPE as i32;

const TILE_NAMES: [&str; NUM_TILE_TYPES] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p",
    "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "東", "南", "西", "北", "白", "發", "中",
];

pub fn is_valid_type(tile_type: i32) -> bool {
    (0..NUM_TILE_TYPES as i32).contains(&tile_type)
}

/// `Tile.requireValidType`: Java throws IllegalArgumentException; here an `Err` carrying the same message.
pub fn require_valid_type(tile_type: i32, name: &str) -> Result<(), String> {
    if is_valid_type(tile_type) {
        Ok(())
    } else {
        Err(format!("{name} must be 0-{}, got {tile_type}", NUM_TILE_TYPES - 1))
    }
}

pub fn type_of(tile_id: i32) -> i32 {
    tile_id >> 2
}

pub fn suit_of(tile_type: i32) -> i32 {
    if tile_type >= 27 {
        SUIT_HONOR
    } else {
        tile_type / 9
    }
}

pub fn number_of(tile_type: i32) -> i32 {
    if tile_type >= 27 {
        tile_type - 27
    } else {
        tile_type % 9
    }
}

pub fn is_number_tile(tile_type: i32) -> bool {
    tile_type < 27
}

/// Java indexes a table here and throws on an out-of-range type.
pub fn is_honor(tile_type: i32) -> Result<bool, String> {
    require_valid_type(tile_type, "tileType")?;
    Ok(tile_type >= TON)
}

pub fn is_terminal(tile_type: i32) -> Result<bool, String> {
    require_valid_type(tile_type, "tileType")?;
    Ok(tile_type < 27 && matches!(tile_type % 9, 0 | 8))
}

pub fn is_terminal_or_honor(tile_type: i32) -> Result<bool, String> {
    Ok(is_terminal(tile_type)? || is_honor(tile_type)?)
}

pub fn is_dragon(tile_type: i32) -> bool {
    (HAKU..=CHUN).contains(&tile_type)
}

pub fn is_wind(tile_type: i32) -> bool {
    (TON..=PEI).contains(&tile_type)
}

pub fn name(tile_type: i32) -> Result<&'static str, String> {
    require_valid_type(tile_type, "tileType")?;
    Ok(TILE_NAMES[tile_type as usize])
}

/// Display name of a tile type known to be valid.
pub(crate) fn name_of(tile_type: i32) -> &'static str {
    TILE_NAMES[tile_type as usize]
}

pub fn is_aka(physical_tile_id: i32) -> bool {
    physical_tile_id == AKA_M5_ID || physical_tile_id == AKA_P5_ID || physical_tile_id == AKA_S5_ID
}

pub fn can_be_aka(tile_type: i32) -> bool {
    tile_type == M5 || tile_type == P5 || tile_type == S5
}

pub fn dora_from(indicator: i32) -> i32 {
    if indicator >= 27 {
        if indicator <= PEI {
            TON + (indicator - TON + 1) % 4
        } else {
            HAKU + (indicator - HAKU + 1) % 3
        }
    } else {
        suit_of(indicator) * 9 + (number_of(indicator) + 1) % 9
    }
}

/// mjai string of a physical tile id (red fives as `5mr`, ...), via riichienv-core.
pub fn physical_to_mjai(tile_id: i32) -> String {
    riichienv_core::parser::tid_to_mjai(tile_id as u8)
}

/// Physical tile id of an mjai tile string (the lowest copy; red fives map to 16/52/88), via riichienv-core.
pub fn mjai_to_physical(mjai: &str) -> Option<i32> {
    riichienv_core::parser::mjai_to_tid(mjai).map(i32::from)
}

/// Unchecked forms of the predicates above for a tile type already known to be valid.
pub(crate) fn is_terminal_of(tile_type: i32) -> bool {
    tile_type < 27 && matches!(tile_type % 9, 0 | 8)
}

pub(crate) fn is_terminal_or_honor_of(tile_type: i32) -> bool {
    is_terminal_of(tile_type) || tile_type >= TON
}
