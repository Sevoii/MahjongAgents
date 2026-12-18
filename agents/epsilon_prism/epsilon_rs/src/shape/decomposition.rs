// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/shape/WinningDecompositionCursor.java`: enumeration of the standard winning decompositions of a
//! completed hand, as a product of per-suit tables (man x pin x sou x honors, honors innermost).
//!
//! The enumeration ORDER matters downstream (the scorer keeps the earliest of equal candidates, and callers read mentsu by
//! index), and the feature packets / wait matrices are table data, so this reads Epsilon's table ([`super::table`])
//! rather than riichienv-core's `find_divisions` (which has neither order nor features, and lists each decomposition
//! once per mentsu permutation). `find_divisions` is used as an independent cross-check of the decomposition *set* in
//! `tests/oracle_diff.rs`.
use super::state::HandShapeState;
use super::table as dt;
use super::view::HandShapeView;
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};

type Res<T> = Result<T, String>;

const GROUP_BITS: i64 = 7;
const GROUP_MASK: i64 = 0x7f;
const TILE_MASK: i64 = 0x3f;
const SEQUENCE_FLAG: i64 = 1 << 6;
const GROUPS_SHIFT: i64 = 9;
const BASE5_POWERS: [i32; 9] = [1, 5, 25, 125, 625, 3_125, 15_625, 78_125, 390_625];

#[derive(Debug, Default)]
pub struct WinningDecompositionCursor {
    shape: HandShapeState,
    man_index: i32,
    man_end: i32,
    pin_index: i32,
    pin_start: i32,
    pin_end: i32,
    sou_index: i32,
    sou_start: i32,
    sou_end: i32,
    honor_index: i32,
    honor_start: i32,
    honor_end: i32,
    current_man_index: i32,
    current_pin_index: i32,
    current_sou_index: i32,
    current_honor_index: i32,
    current_man: i32,
    current_pin: i32,
    current_sou: i32,
    current_honor: i32,
    man_features: u64,
    pin_features: u64,
    sou_features: u64,
    honor_features: u64,
    jantou_tile: i32,
    active: bool,
    packed_pattern_ready: bool,
    packed_pattern: i64,
}

fn validate_size(concealed: i32, fixed_melds: i32, expected: i32) -> Res<()> {
    if !(0..=4).contains(&fixed_melds) || concealed + fixed_melds * 3 != expected {
        return Err(format!("Expected {expected} tiles including fixed melds"));
    }
    Ok(())
}

impl WinningDecompositionCursor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_completed(&mut self, hand: &dyn HandShapeView) -> Res<&mut Self> {
        hand.copy_shape_into(&mut self.shape);
        validate_size(hand.concealed_tile_count(), hand.meld_count(), 14)?;
        let (m, p, s, h) = (
            self.shape.manzu_count_code(),
            self.shape.pinzu_count_code(),
            self.shape.souzu_count_code(),
            self.shape.honor_count_code(),
        );
        self.bind_codes(m, p, s, h)
    }

    pub fn bind_after_adding(&mut self, hand: &dyn HandShapeView, tile_type: i32) -> Res<&mut Self> {
        hand.copy_shape_into(&mut self.shape);
        if !(0..NUM_TILE_TYPES as i32).contains(&tile_type) {
            return Err(format!("invalid tile type: {tile_type}"));
        }
        if hand.count(tile_type) >= TILES_PER_TYPE as i32 {
            return Err(format!("cannot add a fifth tile to completed-hand analysis: {}", tile::name_of(tile_type)));
        }
        validate_size(hand.concealed_tile_count(), hand.meld_count(), 13)?;
        let (mut man, mut pin, mut sou, mut honor) = (
            self.shape.manzu_count_code(),
            self.shape.pinzu_count_code(),
            self.shape.souzu_count_code(),
            self.shape.honor_count_code(),
        );
        let power = BASE5_POWERS[(tile_type % 9) as usize];
        match tile_type / 9 {
            0 => man += power,
            1 => pin += power,
            2 => sou += power,
            _ => honor += power,
        }
        self.bind_codes(man, pin, sou, honor)
    }

    /// `bind(int[] tileCounts, int fixedMeldCount)`: tile counts of the hand without its fixed melds.
    pub fn bind(&mut self, tile_counts: &[i32], fixed_meld_count: i32) -> Res<&mut Self> {
        if tile_counts.len() != NUM_TILE_TYPES {
            return Err(format!("tileCounts length must be {NUM_TILE_TYPES}: {}", tile_counts.len()));
        }
        validate_size(tile_counts.iter().sum(), fixed_meld_count, 14)?;
        let m = dt::suit_count_code(tile_counts, tile::M1 as usize)?;
        let p = dt::suit_count_code(tile_counts, tile::P1 as usize)?;
        let s = dt::suit_count_code(tile_counts, tile::S1 as usize)?;
        let h = dt::honor_count_code(tile_counts)?;
        self.bind_codes(m, p, s, h)
    }

    fn bind_codes(&mut self, man_code: i32, pin_code: i32, sou_code: i32, honor_code: i32) -> Res<&mut Self> {
        let man_range = dt::suit_pattern_range(man_code)?;
        let pin_range = dt::suit_pattern_range(pin_code)?;
        let sou_range = dt::suit_pattern_range(sou_code)?;
        let honor_range = dt::honor_pattern_range(honor_code)?;
        let man_count = dt::pattern_count(man_range);
        let pin_count = dt::pattern_count(pin_range);
        let sou_count = dt::pattern_count(sou_range);
        let honor_count = dt::pattern_count(honor_range);
        self.man_index = dt::pattern_start(man_range);
        self.man_end = self.man_index + man_count;
        self.pin_start = dt::pattern_start(pin_range);
        self.pin_index = self.pin_start;
        self.pin_end = self.pin_start + pin_count;
        self.sou_start = dt::pattern_start(sou_range);
        self.sou_index = self.sou_start;
        self.sou_end = self.sou_start + sou_count;
        self.honor_start = dt::pattern_start(honor_range);
        self.honor_index = self.honor_start;
        self.honor_end = self.honor_start + honor_count;
        // the top bit of each range says "has a pair"; shift them apart to count the components with a pair at once
        let pair_components = (man_range as u32 >> 31) | (pin_range as u32 >> 30) | (sou_range as u32 >> 29) | (honor_range as u32 >> 28);
        self.active = man_count != 0 && pin_count != 0 && sou_count != 0 && honor_count != 0 && pair_components.count_ones() == 1;
        self.jantou_tile = 0;
        self.packed_pattern = 0;
        self.packed_pattern_ready = true;
        Ok(self)
    }

    pub fn next(&mut self) -> bool {
        if !self.active {
            return false;
        }
        self.current_man_index = self.man_index;
        self.current_pin_index = self.pin_index;
        self.current_sou_index = self.sou_index;
        self.current_honor_index = self.honor_index;
        self.current_man = dt::suit_pattern(self.man_index);
        self.current_pin = dt::suit_pattern(self.pin_index);
        self.current_sou = dt::suit_pattern(self.sou_index);
        self.current_honor = dt::honor_pattern(self.honor_index);
        self.man_features = dt::suit_feature_packet(self.man_index) as u64;
        self.pin_features = dt::suit_feature_packet(self.pin_index) as u64;
        self.sou_features = dt::suit_feature_packet(self.sou_index) as u64;
        self.honor_features = dt::honor_feature_packet(self.honor_index) as u64;
        self.jantou_tile = local_jantou_tile(self.current_man, self.current_pin, self.current_sou, self.current_honor);
        self.packed_pattern_ready = false;
        self.advance_combination();
        true
    }

    pub fn packed_pattern(&mut self) -> i64 {
        if !self.packed_pattern_ready {
            self.packed_pattern = pack(self.jantou_tile, self.current_man, self.current_pin, self.current_sou, self.current_honor);
            self.packed_pattern_ready = true;
        }
        self.packed_pattern
    }

    pub fn jantou_tile(&self) -> i32 {
        self.jantou_tile
    }

    pub fn mentsu_count(&mut self) -> i32 {
        Self::mentsu_count_of(self.packed_pattern())
    }

    pub fn mentsu_tile(&mut self, mentsu_index: i32) -> Res<i32> {
        Self::mentsu_tile_of(self.packed_pattern(), mentsu_index)
    }

    pub fn is_shuntsu(&mut self, mentsu_index: i32) -> Res<bool> {
        Self::is_shuntsu_of(self.packed_pattern(), mentsu_index)
    }

    /// Wait shapes the agari tile can take in the current decomposition, as a `WaitShape`-ordinal bit set.
    pub fn machi_type_mask(&self, agari_tile: i32) -> Res<i32> {
        let matrix = match agari_tile / 9 {
            0 => dt::suit_machi_type_matrix(self.current_man_index),
            1 => dt::suit_machi_type_matrix(self.current_pin_index),
            2 => dt::suit_machi_type_matrix(self.current_sou_index),
            3 => dt::honor_machi_type_matrix(self.current_honor_index),
            _ => return Err(format!("invalid tile type: {agari_tile}")),
        };
        // 45 bits = 9 numbers x 5 wait shapes; Java's long shift uses the low six bits of the count
        Ok(((matrix as u64 >> ((agari_tile % 9 * 5) & 63)) as i32) & 0x1f)
    }

    pub fn concealed_shuntsu_mask(&self) -> i32 {
        (self.man_features & 0x7f) as i32 | ((self.pin_features & 0x7f) as i32) << 7 | ((self.sou_features & 0x7f) as i32) << 14
    }

    pub fn anko_tile_mask(&self) -> i64 {
        ((self.man_features >> 7 & 0x1ff) | (self.pin_features >> 7 & 0x1ff) << 9 | (self.sou_features >> 7 & 0x1ff) << 18 | (self.honor_features >> 7 & 0x7f) << 27)
            as i64
    }

    pub fn concealed_ittsu_mask(&self) -> i32 {
        (self.man_features >> 16 & 7) as i32 | ((self.pin_features >> 16 & 7) as i32) << 3 | ((self.sou_features >> 16 & 7) as i32) << 6
    }

    pub fn concealed_shuntsu_count(&self) -> i32 {
        self.feature_sum(19, 7)
    }
    pub fn anko_count(&self) -> i32 {
        self.feature_sum(22, 7)
    }
    pub fn peikou_count(&self) -> i32 {
        self.feature_sum(25, 3)
    }
    pub fn every_mentsu_contains_terminal_or_honor(&self) -> bool {
        (self.man_features & self.pin_features & self.sou_features & self.honor_features) & (1 << 27) != 0
    }
    pub fn every_mentsu_contains_terminal(&self) -> bool {
        (self.man_features & self.pin_features & self.sou_features & self.honor_features) & (1 << 28) != 0
    }
    pub fn anko_fu(&self) -> i32 {
        self.feature_sum(29, 0x3f)
    }

    fn feature_sum(&self, shift: u32, mask: u64) -> i32 {
        ((self.man_features >> shift & mask) + (self.pin_features >> shift & mask) + (self.sou_features >> shift & mask) + (self.honor_features >> shift & mask)) as i32
    }

    fn advance_combination(&mut self) {
        self.honor_index += 1;
        if self.honor_index < self.honor_end {
            return;
        }
        self.honor_index = self.honor_start;
        self.sou_index += 1;
        if self.sou_index < self.sou_end {
            return;
        }
        self.sou_index = self.sou_start;
        self.pin_index += 1;
        if self.pin_index < self.pin_end {
            return;
        }
        self.pin_index = self.pin_start;
        self.man_index += 1;
        if self.man_index < self.man_end {
            return;
        }
        self.active = false;
    }

    pub fn jantou_tile_of(code: i64) -> i32 {
        (code & TILE_MASK) as i32
    }
    pub fn mentsu_count_of(code: i64) -> i32 {
        ((code >> 6) & 7) as i32
    }
    fn packed_mentsu(code: i64, i: i32) -> Res<i64> {
        if i < 0 || i >= Self::mentsu_count_of(code) {
            return Err(format!("index out of bounds: {i}"));
        }
        Ok((code >> (GROUPS_SHIFT + i as i64 * GROUP_BITS)) & GROUP_MASK)
    }
    pub fn mentsu_tile_of(code: i64, i: i32) -> Res<i32> {
        Ok((Self::packed_mentsu(code, i)? & TILE_MASK) as i32)
    }
    pub fn is_shuntsu_of(code: i64, i: i32) -> Res<bool> {
        Ok(Self::packed_mentsu(code, i)? & SEQUENCE_FLAG != 0)
    }
}

fn local_mentsu_count(local: i32) -> i32 {
    (local as u32 >> 24) as i32
}

fn local_jantou(local: i32) -> i32 {
    ((local as u32 >> 20 & 0x0f) as i32) - 1
}

fn local_jantou_tile(man: i32, pin: i32, sou: i32, honors: i32) -> i32 {
    let mut pair = local_jantou(man);
    if pair >= 0 {
        return tile::M1 + pair;
    }
    pair = local_jantou(pin);
    if pair >= 0 {
        return tile::P1 + pair;
    }
    pair = local_jantou(sou);
    if pair >= 0 {
        return tile::S1 + pair;
    }
    tile::TON + local_jantou(honors)
}

fn append_local_groups(mut code: i64, group_offset: i32, local: i32, tile_offset: i32) -> i64 {
    let count = local_mentsu_count(local);
    for group_index in 0..count {
        let local_group = (local as u32 >> (group_index * 5) & 0x1f) as i32;
        let mut group = tile_offset + (local_group & 0x0f);
        if local_group & 0x10 != 0 {
            group |= SEQUENCE_FLAG as i32;
        }
        code |= (group as i64) << (GROUPS_SHIFT + (group_offset + group_index) as i64 * GROUP_BITS);
    }
    code
}

fn pack(jantou_tile: i32, man: i32, pin: i32, sou: i32, honors: i32) -> i64 {
    let mut code = jantou_tile as i64;
    let mut offset = 0;
    code = append_local_groups(code, offset, man, tile::M1);
    offset += local_mentsu_count(man);
    code = append_local_groups(code, offset, pin, tile::P1);
    offset += local_mentsu_count(pin);
    code = append_local_groups(code, offset, sou, tile::S1);
    offset += local_mentsu_count(sou);
    code = append_local_groups(code, offset, honors, tile::TON);
    offset += local_mentsu_count(honors);
    code | (offset as i64) << 6
}
