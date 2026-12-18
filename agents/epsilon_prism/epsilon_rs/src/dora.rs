// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/DoraState.java`: revealed dora indicators, the dora they point at, and the ura-dora row, as packed
//! 6-bit tile types in display order. Scoring reads the packed rows. (The Java mutators are package-private; they are
//! public here so tests and later slices can build states.)
use crate::aka_tile_mask as aka;
use crate::tile::{self, NUM_TILE_TYPES};

pub const MAX_INDICATORS: usize = 5;
const TILE_BITS: u32 = 6;
const TILE_MASK: u64 = (1 << TILE_BITS) - 1;

#[derive(Clone, Debug)]
pub struct DoraState {
    dora_multiplicity: [u8; NUM_TILE_TYPES],
    indicator_multiplicity: [u8; NUM_TILE_TYPES],
    indicator_tile_types_packed: u64,
    dora_tile_types_packed: u64,
    ura_dora_tile_types_packed: u64,
    indicator_count: i32,
    visible_indicator_aka_mask: i32,
    ura_known_mask: i32,
}

impl Default for DoraState {
    fn default() -> Self {
        DoraState {
            dora_multiplicity: [0; NUM_TILE_TYPES],
            indicator_multiplicity: [0; NUM_TILE_TYPES],
            indicator_tile_types_packed: 0,
            dora_tile_types_packed: 0,
            ura_dora_tile_types_packed: 0,
            indicator_count: 0,
            visible_indicator_aka_mask: 0,
            ura_known_mask: 0,
        }
    }
}

impl DoraState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn indicator_count(&self) -> i32 {
        self.indicator_count
    }
    pub fn indicator_tile_type(&self, index: i32) -> Result<i32, String> {
        self.require_revealed(index)?;
        packed_tile(self.indicator_tile_types_packed, index)
    }
    pub fn dora_tile_type(&self, index: i32) -> Result<i32, String> {
        self.require_revealed(index)?;
        packed_tile(self.dora_tile_types_packed, index)
    }
    pub fn dora_multiplicity(&self, tile_type: i32) -> Result<i32, String> {
        tile::require_valid_type(tile_type, "tileType")?;
        Ok(self.dora_multiplicity[tile_type as usize] as i32)
    }
    pub fn indicator_multiplicity(&self, tile_type: i32) -> Result<i32, String> {
        tile::require_valid_type(tile_type, "tileType")?;
        Ok(self.indicator_multiplicity[tile_type as usize] as i32)
    }
    pub fn visible_indicator_aka_mask(&self) -> i32 {
        self.visible_indicator_aka_mask
    }
    pub fn dora_tile_types_packed(&self) -> u64 {
        self.dora_tile_types_packed
    }
    /// Private information: only for scoring and settlement, never for player input.
    pub fn ura_dora_tile_types_packed(&self) -> u64 {
        self.ura_dora_tile_types_packed
    }
    pub fn ura_known_mask(&self) -> i32 {
        self.ura_known_mask
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn reveal(
        &mut self,
        indicator_tile_type: i32,
        indicator_is_aka: bool,
        ura_indicator_tile_type: i32,
        ura_known: bool,
    ) -> Result<(), String> {
        if self.indicator_count as usize >= MAX_INDICATORS {
            return Err("too many dora indicators".into());
        }
        require_tile_type(indicator_tile_type)?;
        if ura_known {
            require_tile_type(ura_indicator_tile_type)?;
        }
        let index = self.indicator_count;
        let dora = tile::dora_from(indicator_tile_type);
        self.indicator_tile_types_packed |= (indicator_tile_type as u64) << (index as u32 * TILE_BITS);
        self.dora_tile_types_packed |= (dora as u64) << (index as u32 * TILE_BITS);
        self.indicator_multiplicity[indicator_tile_type as usize] += 1;
        self.dora_multiplicity[dora as usize] += 1;
        if indicator_is_aka {
            self.visible_indicator_aka_mask = aka::include_tile(self.visible_indicator_aka_mask, indicator_tile_type)?;
        }
        if ura_known {
            self.ura_dora_tile_types_packed |= (tile::dora_from(ura_indicator_tile_type) as u64) << (index as u32 * TILE_BITS);
            self.ura_known_mask |= 1 << index;
        }
        self.indicator_count = index + 1;
        Ok(())
    }

    fn require_revealed(&self, index: i32) -> Result<(), String> {
        if index < 0 || index >= self.indicator_count {
            return Err(format!("Index {index} out of bounds for length {}", self.indicator_count));
        }
        Ok(())
    }
}

fn require_tile_type(tile_type: i32) -> Result<(), String> {
    if tile::is_valid_type(tile_type) {
        Ok(())
    } else {
        Err(format!("invalid tile type: {tile_type}"))
    }
}

/// Tile type at a display position of a packed row. Positions are 0..=10 (a `u64` holds eleven 6-bit tiles); Java
/// shifts modulo 64 for any other index, which no caller means, so here it is an error.
pub fn packed_tile(packed: u64, index: i32) -> Result<i32, String> {
    if !(0..=10).contains(&index) {
        return Err(format!("Index {index} out of bounds for length 11"));
    }
    Ok(((packed >> (index as u32 * TILE_BITS)) & TILE_MASK) as i32)
}

/// Inverse of [`packed_tile`]: the row with `tile_type` written at `index`.
pub fn pack_tile(packed: u64, index: i32, tile_type: i32) -> Result<u64, String> {
    if index < 0 || index as usize >= MAX_INDICATORS {
        return Err(format!("Index {index} out of bounds"));
    }
    require_tile_type(tile_type)?;
    let shift = index as u32 * TILE_BITS;
    Ok(packed & !(TILE_MASK << shift) | (tile_type as u64) << shift)
}
