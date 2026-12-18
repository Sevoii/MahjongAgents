// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/Hand.java` (+ `HandView.java`): concealed tile counts, physical copies, red-five ownership and
//! melds. Differences from Java:
//!  * the shape part is the plain-count [`HandShapeState`] (see there);
//!  * `meldCallAfterRiverIndex` / `meldKanAfterRiverIndex` read Java's `PublicEventLog`, which belongs to slice 3
//!    (round state); the raw event numbers (`meld_creation_event`, `meld_kakan_event`) are kept so slice 3 can add
//!    them on top;
//!  * `addMeld` / `replacePonWithKakan` are package-private in Java (called by `GameState`); they are `pub` here for the
//!    same reason and for the oracle test;
//!  * failures that Java reports as `IllegalStateException` / `IllegalArgumentException` are `Err(String)`.
use crate::aka_tile_mask as aka;
use crate::meld::{Meld, MeldKind};
use crate::shape::{HandShapeState, HandShapeView, TileCountBuffer};
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};

const NO_EVENT: i8 = -1;
const MELD_ID_BITS: i64 = 14;
const MAX_MELDS: usize = 4;

type Res<T> = Result<T, String>;

#[derive(Clone, Debug)]
pub struct Hand {
    shape: HandShapeState,
    concealed_physical_copy_masks: [u8; NUM_TILE_TYPES],
    melds: [Option<Meld>; MAX_MELDS],
    meld_events: [i8; MAX_MELDS],
    kakan_events: [i8; MAX_MELDS],
    concealed_aka_mask: i32,
    open_meld_count: i32,
    kan_count: i32,
    owned_aka_mask: i32,
    canonical_meld_signature: i64,
}

impl Default for Hand {
    fn default() -> Self {
        Hand::new()
    }
}

impl Hand {
    pub fn new() -> Hand {
        Hand {
            shape: HandShapeState::new(),
            concealed_physical_copy_masks: [0; NUM_TILE_TYPES],
            melds: [None; MAX_MELDS],
            meld_events: [NO_EVENT; MAX_MELDS],
            kakan_events: [NO_EVENT; MAX_MELDS],
            concealed_aka_mask: aka::EMPTY,
            open_meld_count: 0,
            kan_count: 0,
            owned_aka_mask: aka::EMPTY,
            canonical_meld_signature: 0,
        }
    }

    pub fn add(&mut self, tile_type: i32) -> Res<()> {
        self.shape.add(tile_type)
    }

    pub fn snapshot_copy(&self) -> Hand {
        self.clone()
    }

    pub fn add_physical_tile(&mut self, physical_tile_id: i32) -> Res<()> {
        let tile_type = tile::type_of(physical_tile_id);
        let copy_bit = 1u8 << (physical_tile_id & (TILES_PER_TYPE as i32 - 1));
        if !(0..NUM_TILE_TYPES as i32).contains(&tile_type) {
            return Err(format!("tile id out of range: {physical_tile_id}"));
        }
        if self.concealed_physical_copy_masks[tile_type as usize] & copy_bit != 0 {
            return Err(format!("Physical tile already exists in hand: {physical_tile_id}"));
        }
        let is_aka = tile::is_aka(physical_tile_id);
        if is_aka && aka::contains_tile(self.owned_aka_mask, tile_type) {
            return Err(format!("Aka tile already exists in hand: {}", tile::name_of(tile_type)));
        }
        self.shape.add(tile_type)?;
        self.concealed_physical_copy_masks[tile_type as usize] |= copy_bit;
        if is_aka {
            self.concealed_aka_mask = aka::include_tile(self.concealed_aka_mask, tile_type)?;
            self.owned_aka_mask = aka::include_tile(self.owned_aka_mask, tile_type)?;
        }
        Ok(())
    }

    /// Removes a non-red copy if there is one, otherwise the red five.
    pub fn remove(&mut self, tile_type: i32) -> Res<()> {
        if self.has_non_aka_tile(tile_type) {
            self.remove_non_aka(tile_type)
        } else {
            self.remove_aka(tile_type)
        }
    }

    pub fn remove_physical_tile(&mut self, physical_tile_id: i32) -> Res<()> {
        let tile_type = tile::type_of(physical_tile_id);
        let copy_bit = 1u8 << (physical_tile_id & (TILES_PER_TYPE as i32 - 1));
        if !(0..NUM_TILE_TYPES as i32).contains(&tile_type) {
            return Err(format!("tile id out of range: {physical_tile_id}"));
        }
        if self.concealed_physical_copy_masks[tile_type as usize] & copy_bit == 0 {
            if !tile::is_aka(physical_tile_id) && self.has_non_aka_tile(tile_type) {
                // anonymous plain tile of a hand built from tile types only
                return self.remove_non_aka(tile_type);
            }
            return Err(format!("Physical tile is not in hand: {physical_tile_id}"));
        }
        self.concealed_physical_copy_masks[tile_type as usize] &= !copy_bit;
        self.shape.remove(tile_type)?;
        if tile::is_aka(physical_tile_id) {
            self.concealed_aka_mask = aka::exclude_tile(self.concealed_aka_mask, tile_type)?;
            self.owned_aka_mask = aka::exclude_tile(self.owned_aka_mask, tile_type)?;
        }
        Ok(())
    }

    pub fn remove_aka(&mut self, tile_type: i32) -> Res<()> {
        if !self.has_aka_tile(tile_type) {
            return Err(format!("Cannot remove aka tile not in hand: {}", tile::name_of(tile_type)));
        }
        self.concealed_physical_copy_masks[tile_type as usize] &= !1u8;
        self.shape.remove(tile_type)?;
        self.concealed_aka_mask = aka::exclude_tile(self.concealed_aka_mask, tile_type)?;
        self.owned_aka_mask = aka::exclude_tile(self.owned_aka_mask, tile_type)?;
        Ok(())
    }

    pub fn remove_non_aka(&mut self, tile_type: i32) -> Res<()> {
        if !self.has_non_aka_tile(tile_type) {
            return Err(format!("Cannot remove non-aka tile not in hand: {}", tile::name_of(tile_type)));
        }
        let mask = self.concealed_physical_copy_masks[tile_type as usize];
        let non_aka_mask = if tile::can_be_aka(tile_type) { mask & 0b1110 } else { mask & 0x0f };
        if non_aka_mask != 0 {
            self.concealed_physical_copy_masks[tile_type as usize] &= !(non_aka_mask & non_aka_mask.wrapping_neg());
        }
        self.shape.remove(tile_type)
    }

    pub fn has_aka_tile(&self, tile_type: i32) -> bool {
        aka::contains_tile(self.concealed_aka_mask, tile_type)
    }

    pub fn has_non_aka_tile(&self, tile_type: i32) -> bool {
        let n = self.shape.count(tile_type);
        if self.has_aka_tile(tile_type) {
            n > 1
        } else {
            n > 0
        }
    }

    pub fn has_multiple_non_aka_tiles(&self, tile_type: i32) -> bool {
        let n = self.shape.count(tile_type);
        if self.has_aka_tile(tile_type) {
            n > 2
        } else {
            n > 1
        }
    }

    pub fn contains_physical_tile(&self, physical_tile_id: i32) -> bool {
        let tile_type = tile::type_of(physical_tile_id);
        let bit = 1u8 << (physical_tile_id & (TILES_PER_TYPE as i32 - 1));
        self.concealed_physical_copy_masks[tile_type as usize] & bit != 0
    }

    pub fn physical_tile_id(&self, tile_type: i32, want_aka: bool, ordinal: i32) -> Res<i32> {
        if ordinal < 0 {
            return Err(format!("index out of bounds: {ordinal}"));
        }
        let remaining = self.concealed_physical_copy_masks[tile_type as usize] & 0x0f;
        let mut ordinal = ordinal;
        for copy in 0..TILES_PER_TYPE as i32 {
            let id = tile_type * TILES_PER_TYPE as i32 + copy;
            if remaining & (1 << copy) != 0 && tile::is_aka(id) == want_aka {
                if ordinal == 0 {
                    return Ok(id);
                }
                ordinal -= 1;
            }
        }
        Err(format!("Not enough matching physical tiles: {} aka={want_aka}", tile::name_of(tile_type)))
    }

    pub fn first_physical_tile_id(&self, tile_type: i32) -> Res<i32> {
        let mask = self.concealed_physical_copy_masks[tile_type as usize] & 0x0f;
        if mask == 0 {
            return Err(format!("No physical tile in hand: {}", tile::name_of(tile_type)));
        }
        Ok(tile_type * TILES_PER_TYPE as i32 + mask.trailing_zeros() as i32)
    }

    pub fn reset_physical_tiles(&mut self, ids: &[i32]) -> Res<()> {
        self.clear();
        for &id in ids {
            self.add_physical_tile(id)?;
        }
        Ok(())
    }

    /// `copyConcealedTileCountsTo(int[])`: the destination must hold at least 34 entries.
    pub fn copy_concealed_tile_counts_to(&self, destination: &mut [i32]) -> Res<()> {
        if destination.len() < NUM_TILE_TYPES {
            return Err("destination must contain 34 entries".into());
        }
        destination[..NUM_TILE_TYPES].copy_from_slice(&self.copy_concealed_tile_counts());
        Ok(())
    }

    pub fn concealed_aka_mask(&self) -> i32 {
        self.concealed_aka_mask
    }
    pub fn owned_aka_mask(&self) -> i32 {
        self.owned_aka_mask
    }
    pub fn canonical_meld_signature(&self) -> i64 {
        self.canonical_meld_signature
    }
    pub fn kan_count(&self) -> i32 {
        self.kan_count
    }
    pub fn is_menzen(&self) -> bool {
        self.open_meld_count == 0
    }

    pub fn meld(&self, meld_index: i32) -> Res<Meld> {
        if meld_index < 0 || meld_index >= self.meld_count() {
            return Err(format!("Index {meld_index} out of bounds for length {}", self.meld_count()));
        }
        Ok(self.melds[meld_index as usize].expect("meld slot filled"))
    }

    /// Adds a meld other than a kakan (`GameState.addMeld` in Java); `event` is the round log's meld number.
    pub fn add_meld(&mut self, meld: Meld, event: i32) -> Res<()> {
        if self.meld_count() as usize >= MAX_MELDS {
            return Err("a hand cannot contain more than four melds".into());
        }
        if meld.contains_aka_tile() {
            self.require_aka_tile_not_owned(meld.aka_tile_type())?;
        }
        let index = self.meld_count();
        self.shape.set_meld_count(index + 1)?;
        self.melds[index as usize] = Some(meld);
        self.meld_events[index as usize] = event as i8;
        self.canonical_meld_signature |= (meld.canonical_id() as i64) << (index as i64 * MELD_ID_BITS);
        if !meld.preserves_menzen() {
            self.open_meld_count += 1;
        }
        if meld.is_kan() {
            self.kan_count += 1;
        }
        if meld.contains_aka_tile() {
            self.owned_aka_mask = aka::include_tile(self.owned_aka_mask, meld.aka_tile_type())?;
        }
        Ok(())
    }

    pub fn meld_creation_event(&self, meld_index: i32) -> Res<i32> {
        self.meld(meld_index)?;
        Ok(self.meld_events[meld_index as usize] as i32)
    }

    pub fn meld_kakan_event(&self, meld_index: i32) -> Res<i32> {
        self.meld(meld_index)?;
        Ok(self.kakan_events[meld_index as usize] as i32)
    }

    pub fn require_pon(&self, tile_type: i32) -> Res<Meld> {
        for i in 0..self.meld_count() {
            let m = self.meld(i)?;
            if m.kind() == MeldKind::Pon && m.base_tile_type() == tile_type {
                return Ok(m);
            }
        }
        Err(format!("PON meld not found for tileType: {}", tile::name_of(tile_type)))
    }

    /// `requirePonIndex`: the index of `pon` among the melds (Java compares identity; two equal pons cannot coexist).
    pub fn require_pon_index(&self, pon: &Meld) -> Res<i32> {
        if pon.kind() != MeldKind::Pon {
            return Err("replace source must be PON".into());
        }
        for i in 0..self.meld_count() {
            if self.meld(i)? == *pon {
                return Ok(i);
            }
        }
        Err("PON meld not found".into())
    }

    /// Replaces the pon at `meld_index` by the kakan built from it (`GameState.replacePonWithKakan` in Java).
    pub fn replace_pon_with_kakan(&mut self, meld_index: i32, kakan_meld: Meld, kakan_event: i32) -> Res<()> {
        let pon = self.meld(meld_index)?;
        if !kakan_meld.is_kakan_upgrade_of(&pon) {
            return Err("replacement KAKAN must be derived from source PON".into());
        }
        if kakan_meld.added_tile_is_aka() {
            self.require_aka_tile_not_owned(kakan_meld.base_tile_type())?;
        }
        self.melds[meld_index as usize] = Some(kakan_meld);
        self.kakan_events[meld_index as usize] = kakan_event as i8;
        let meld_mask = ((1i64 << MELD_ID_BITS) - 1) << (meld_index as i64 * MELD_ID_BITS);
        self.canonical_meld_signature =
            (self.canonical_meld_signature & !meld_mask) | (kakan_meld.canonical_id() as i64) << (meld_index as i64 * MELD_ID_BITS);
        self.kan_count += 1;
        if kakan_meld.added_tile_is_aka() {
            self.owned_aka_mask = aka::include_tile(self.owned_aka_mask, kakan_meld.base_tile_type())?;
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        *self = Hand::new();
    }

    fn require_aka_tile_not_owned(&self, tile_type: i32) -> Res<()> {
        if aka::contains_tile(self.owned_aka_mask, tile_type) {
            Err(format!("Aka tile already exists in hand: {}", tile::name_of(tile_type)))
        } else {
            Ok(())
        }
    }

    pub fn shape(&self) -> &HandShapeState {
        &self.shape
    }
}

impl HandShapeView for Hand {
    fn copy_shape_into(&self, destination: &mut HandShapeState) {
        self.shape.copy_shape_into(destination);
    }
    fn copy_tile_counts_into(&self, destination: &mut TileCountBuffer) -> Res<()> {
        self.shape.copy_tile_counts_into(destination)
    }
    fn count(&self, tile_type: i32) -> i32 {
        self.shape.count(tile_type)
    }
    fn concealed_tile_count(&self) -> i32 {
        self.shape.concealed_tile_count()
    }
    fn meld_count(&self) -> i32 {
        self.shape.meld_count()
    }
    fn concealed_tile_type_mask(&self) -> u64 {
        self.shape.concealed_tile_type_mask()
    }
    fn concealed_pair_tile_type_mask(&self) -> u64 {
        self.shape.concealed_pair_tile_type_mask()
    }
}

impl std::fmt::Display for Hand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for t in 0..NUM_TILE_TYPES as i32 {
            for _ in 0..self.shape.count(t) {
                write!(f, "{}", tile::name_of(t))?;
            }
        }
        if self.meld_count() != 0 {
            write!(f, " | ")?;
            for i in 0..self.meld_count() {
                if i > 0 {
                    write!(f, " ")?;
                }
                write!(f, "{}", self.melds[i as usize].unwrap())?;
            }
        }
        Ok(())
    }
}

/// Port of `core/HandView.java`: a real hand or a hypothetical hand after a candidate action, read-only. Scoring takes
/// this so that search code can score without copying hands.
pub trait HandView: HandShapeView {
    fn has_aka_tile(&self, tile_type: i32) -> bool;
    fn concealed_aka_mask(&self) -> i32;
    fn owned_aka_mask(&self) -> i32;
    fn meld(&self, meld_index: i32) -> Result<Meld, String>;
    fn is_menzen(&self) -> bool;
    fn kan_count(&self) -> i32;
    fn canonical_meld_signature(&self) -> i64;
}

impl HandView for Hand {
    fn has_aka_tile(&self, tile_type: i32) -> bool {
        Hand::has_aka_tile(self, tile_type)
    }
    fn concealed_aka_mask(&self) -> i32 {
        Hand::concealed_aka_mask(self)
    }
    fn owned_aka_mask(&self) -> i32 {
        Hand::owned_aka_mask(self)
    }
    fn meld(&self, meld_index: i32) -> Result<Meld, String> {
        Hand::meld(self, meld_index)
    }
    fn is_menzen(&self) -> bool {
        Hand::is_menzen(self)
    }
    fn kan_count(&self) -> i32 {
        Hand::kan_count(self)
    }
    fn canonical_meld_signature(&self) -> i64 {
        Hand::canonical_meld_signature(self)
    }
}
