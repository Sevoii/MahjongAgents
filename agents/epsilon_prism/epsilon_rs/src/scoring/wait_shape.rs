// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/scoring/WaitShape.java`: the wait a winning tile completes in a decomposition.
//! The ordinal is the bit index in the cursor's `machiTypeMask`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitShape {
    Tanki,
    Shanpon,
    Ryanmen,
    Kanchan,
    Penchan,
}

impl WaitShape {
    pub const ALL: [WaitShape; 5] = [WaitShape::Tanki, WaitShape::Shanpon, WaitShape::Ryanmen, WaitShape::Kanchan, WaitShape::Penchan];

    pub fn ordinal(self) -> usize {
        self as usize
    }
    pub fn wait_fu(self) -> i32 {
        match self {
            WaitShape::Tanki | WaitShape::Kanchan | WaitShape::Penchan => 2,
            WaitShape::Shanpon | WaitShape::Ryanmen => 0,
        }
    }
    /// A ron on a shanpon wait makes the completed triplet open.
    pub fn opens_triplet_on_ron(self) -> bool {
        self == WaitShape::Shanpon
    }
    pub fn from_ordinal(ordinal: i32) -> Result<WaitShape, String> {
        usize::try_from(ordinal).ok().and_then(|o| Self::ALL.get(o).copied()).ok_or_else(|| format!("Index {ordinal} out of bounds for length 5"))
    }
    /// The wait of a sequence starting at `first_tile` completed by `win_tile`.
    pub fn sequence(first_tile: i32, win_tile: i32) -> WaitShape {
        if win_tile == first_tile + 1 {
            WaitShape::Kanchan
        } else if first_tile % 9 == 0 && win_tile == first_tile + 2 || first_tile % 9 == 6 && win_tile == first_tile {
            WaitShape::Penchan
        } else {
            WaitShape::Ryanmen
        }
    }
}
