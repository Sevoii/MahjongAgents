// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/AkaTileMask.java`: ownership of the three red fives as a 3-bit mask.
use crate::tile;

pub const EMPTY: i32 = 0;
const M5_BIT: i32 = 1;
const P5_BIT: i32 = 1 << 1;
const S5_BIT: i32 = 1 << 2;

fn bit(tile_type: i32) -> i32 {
    match tile_type {
        tile::M5 => M5_BIT,
        tile::P5 => P5_BIT,
        tile::S5 => S5_BIT,
        _ => 0,
    }
}

fn require_bit(tile_type: i32) -> Result<i32, String> {
    match bit(tile_type) {
        0 => Err(format!("not an aka-capable tile type: {tile_type}")),
        b => Ok(b),
    }
}

pub fn include_tile(mask: i32, tile_type: i32) -> Result<i32, String> {
    Ok(mask | require_bit(tile_type)?)
}

pub fn include_tile_if_aka(mask: i32, tile_type: i32, is_aka_tile: bool) -> Result<i32, String> {
    if is_aka_tile {
        include_tile(mask, tile_type)
    } else {
        Ok(mask)
    }
}

pub fn exclude_tile(mask: i32, tile_type: i32) -> Result<i32, String> {
    Ok(mask & !require_bit(tile_type)?)
}

pub fn contains_tile(mask: i32, tile_type: i32) -> bool {
    let b = bit(tile_type);
    b != 0 && (mask & b) != 0
}
