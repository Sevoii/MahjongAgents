// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/shape/HandShapeView.java`: the read-only contract between a hand and the shape analyzer.
//! (Java's `copyShapeInto(HandShapeState)` exists to hand over packed table keys; here the state is a plain
//! count array, so it is a copy.)
use super::state::{HandShapeState, TileCountBuffer};
use crate::tile;

pub trait HandShapeView {
    fn copy_shape_into(&self, destination: &mut HandShapeState);
    fn copy_tile_counts_into(&self, destination: &mut TileCountBuffer) -> Result<(), String>;
    fn count(&self, tile_type: i32) -> i32;
    fn concealed_tile_count(&self) -> i32;
    fn meld_count(&self) -> i32;
    fn concealed_tile_type_mask(&self) -> u64;
    fn concealed_pair_tile_type_mask(&self) -> u64;

    fn distinct_concealed_tile_type_count(&self) -> i32 {
        self.concealed_tile_type_mask().count_ones() as i32
    }
    fn concealed_pair_tile_type_count(&self) -> i32 {
        self.concealed_pair_tile_type_mask().count_ones() as i32
    }
    fn kokushi_tile_type_count(&self) -> i32 {
        (self.concealed_tile_type_mask() & tile::TERMINAL_OR_HONOR_TYPE_MASK).count_ones() as i32
    }
    fn kokushi_pair_tile_type_count(&self) -> i32 {
        (self.concealed_pair_tile_type_mask() & tile::TERMINAL_OR_HONOR_TYPE_MASK).count_ones() as i32
    }
    fn effective_tile_count(&self) -> i32 {
        self.concealed_tile_count() + 3 * self.meld_count()
    }
    fn copy_concealed_tile_counts(&self) -> [i32; tile::NUM_TILE_TYPES] {
        let mut r = [0; tile::NUM_TILE_TYPES];
        for (t, c) in r.iter_mut().enumerate() {
            *c = self.count(t as i32);
        }
        r
    }
}
