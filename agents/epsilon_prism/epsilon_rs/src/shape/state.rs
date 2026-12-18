// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/shape/HandShapeState.java` (+ `TileCountBuffer`) and `HandShapeCursor.java`.
//! Java packs the counts into 3-bit lanes and base-5 suit codes to index Epsilon's `hand-shape-v4.bin`; the Rust
//! analyzer asks riichienv-core for shanten instead, so only the observable behaviour (counts, masks, meld count and
//! the exceptions) is kept: the packed codes and `packedConcealedTileCounts*` are intentionally not ported.
use super::view::HandShapeView;
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandShapeState {
    counts: [u8; NUM_TILE_TYPES],
    tile_count: i32,
    fixed_melds: i32,
    types: u64,
    pairs: u64,
}

fn require_meld_count(count: i32) -> Result<(), String> {
    if (0..=4).contains(&count) {
        Ok(())
    } else {
        Err("meld count must be between zero and four".into())
    }
}

impl Default for HandShapeState {
    fn default() -> Self {
        HandShapeState { counts: [0; NUM_TILE_TYPES], tile_count: 0, fixed_melds: 0, types: 0, pairs: 0 }
    }
}

impl HandShapeState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load(&mut self, source: &dyn HandShapeView) {
        source.copy_shape_into(self);
    }

    /// `load(int[] counts, int meldCount)`: validates first and leaves the state untouched on error.
    pub fn load_counts(&mut self, counts: &[i32], meld_count: i32) -> Result<(), String> {
        require_meld_count(meld_count)?;
        if counts.len() != NUM_TILE_TYPES {
            return Err("counts must contain 34 entries".into());
        }
        let mut total = 0;
        for &c in counts {
            if !(0..=TILES_PER_TYPE as i32).contains(&c) {
                return Err("tile count must be between zero and four".into());
            }
            total += c;
        }
        if total + 3 * meld_count > 14 {
            return Err("hand must contain at most 14 effective tiles".into());
        }
        self.clear();
        self.fixed_melds = meld_count;
        for (t, &c) in counts.iter().enumerate() {
            if c != 0 {
                self.set_count(t, c as u8);
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn set_meld_count(&mut self, count: i32) -> Result<(), String> {
        require_meld_count(count)?;
        self.fixed_melds = count;
        Ok(())
    }

    pub fn add(&mut self, tile_type: i32) -> Result<(), String> {
        tile::require_valid_type(tile_type, "tileType")?;
        let previous = self.counts[tile_type as usize];
        if previous as usize == TILES_PER_TYPE {
            return Err(format!("Cannot add fifth copy of {}", tile::name_of(tile_type)));
        }
        self.set_count(tile_type as usize, previous + 1);
        Ok(())
    }

    pub fn remove(&mut self, tile_type: i32) -> Result<(), String> {
        tile::require_valid_type(tile_type, "tileType")?;
        let previous = self.counts[tile_type as usize];
        if previous == 0 {
            return Err(format!("Tile is not in hand: {}", tile::name_of(tile_type)));
        }
        self.set_count(tile_type as usize, previous - 1);
        Ok(())
    }

    fn set_count(&mut self, t: usize, after: u8) {
        let before = self.counts[t];
        self.counts[t] = after;
        self.tile_count += after as i32 - before as i32;
        let bit = 1u64 << t;
        self.types = if after == 0 { self.types & !bit } else { self.types | bit };
        self.pairs = if after < 2 { self.pairs & !bit } else { self.pairs | bit };
    }

    fn suit_code(&self, from: usize, len: usize) -> i32 {
        const POW5: [i32; 9] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625];
        (0..len).map(|r| self.counts[from + r] as i32 * POW5[r]).sum()
    }

    /// Base-5 count code of the manzu / pinzu / souzu / honor tiles (Java's table index).
    pub fn manzu_count_code(&self) -> i32 {
        self.suit_code(0, 9)
    }
    pub fn pinzu_count_code(&self) -> i32 {
        self.suit_code(9, 9)
    }
    pub fn souzu_count_code(&self) -> i32 {
        self.suit_code(18, 9)
    }
    pub fn honor_count_code(&self) -> i32 {
        self.suit_code(27, 7)
    }

    /// Counts of tile types 0-20 in 3-bit lanes (`packedConcealedTileCountsLow`).
    pub fn packed_concealed_tile_counts_low(&self) -> i64 {
        (0..21).map(|t| (self.counts[t] as i64) << (t * 3)).sum()
    }
    /// Counts of tile types 21-33 in 3-bit lanes (`packedConcealedTileCountsHigh`).
    pub fn packed_concealed_tile_counts_high(&self) -> i64 {
        (21..34).map(|t| (self.counts[t] as i64) << ((t - 21) * 3)).sum()
    }

    /// The raw count array (what riichienv-core's shanten / agari functions take).
    pub fn counts(&self) -> &[u8; NUM_TILE_TYPES] {
        &self.counts
    }
}

impl HandShapeView for HandShapeState {
    fn copy_shape_into(&self, destination: &mut HandShapeState) {
        destination.clone_from(self);
    }
    fn copy_tile_counts_into(&self, destination: &mut TileCountBuffer) -> Result<(), String> {
        // Java copies the packed lanes and rejects a lane above four; `set_count` can never produce one.
        destination.counts = self.counts;
        Ok(())
    }
    fn count(&self, tile_type: i32) -> i32 {
        self.counts[tile_type as usize] as i32
    }
    fn concealed_tile_count(&self) -> i32 {
        self.tile_count
    }
    fn meld_count(&self) -> i32 {
        self.fixed_melds
    }
    fn concealed_tile_type_mask(&self) -> u64 {
        self.types
    }
    fn concealed_pair_tile_type_mask(&self) -> u64 {
        self.pairs
    }
}

/// Physical count aggregation buffer (`HandShapeState.TileCountBuffer`).
#[derive(Clone, Debug)]
pub struct TileCountBuffer {
    counts: [u8; NUM_TILE_TYPES],
}

impl Default for TileCountBuffer {
    fn default() -> Self {
        TileCountBuffer { counts: [0; NUM_TILE_TYPES] }
    }
}

impl TileCountBuffer {
    pub fn count(&self, tile_type: i32) -> i32 {
        self.counts[tile_type as usize] as i32
    }
    pub fn add(&mut self, tile_type: i32) -> Result<(), String> {
        if self.count(tile_type) >= TILES_PER_TYPE as i32 {
            return Err(format!("more than four physical tiles of type {tile_type}"));
        }
        self.counts[tile_type as usize] += 1;
        Ok(())
    }
}

/// `HandShapeCursor`: a reusable scratch hand for searches.
#[derive(Clone, Debug, Default)]
pub struct HandShapeCursor {
    state: HandShapeState,
}

impl HandShapeCursor {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn load(&mut self, source: &dyn HandShapeView) {
        self.state.load(source);
    }
    pub fn load_counts(&mut self, counts: &[i32], meld_count: i32) -> Result<(), String> {
        self.state.load_counts(counts, meld_count)
    }
    pub fn set_meld_count(&mut self, meld_count: i32) -> Result<(), String> {
        self.state.set_meld_count(meld_count)
    }
    pub fn add(&mut self, tile_type: i32) -> Result<(), String> {
        self.state.add(tile_type)
    }
    pub fn remove(&mut self, tile_type: i32) -> Result<(), String> {
        self.state.remove(tile_type)
    }
}

impl HandShapeView for HandShapeCursor {
    fn copy_shape_into(&self, destination: &mut HandShapeState) {
        self.state.copy_shape_into(destination);
    }
    fn copy_tile_counts_into(&self, destination: &mut TileCountBuffer) -> Result<(), String> {
        self.state.copy_tile_counts_into(destination)
    }
    fn count(&self, tile_type: i32) -> i32 {
        self.state.count(tile_type)
    }
    fn concealed_tile_count(&self) -> i32 {
        self.state.concealed_tile_count()
    }
    fn meld_count(&self) -> i32 {
        self.state.meld_count()
    }
    fn concealed_tile_type_mask(&self) -> u64 {
        self.state.concealed_tile_type_mask()
    }
    fn concealed_pair_tile_type_mask(&self) -> u64 {
        self.state.concealed_pair_tile_type_mask()
    }
}
