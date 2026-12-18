// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `WinningHandFacts.java` and `DecompositionFacts.java`: features computed once per evaluation (whole hand
//! plus fixed melds) and once per decomposition. Java caches the fixed-meld part by meld signature; here it is
//! recomputed on every load (same values, no cache to invalidate).
use super::win_conditions::WinConditions;
use crate::dora::packed_tile;
use crate::hand::HandView;
use crate::meld::MeldKind;
use crate::shape::{HandShapeView, TileCountBuffer, WinningDecompositionCursor};
use crate::tile::{self, NUM_TILE_TYPES};

type Res<T> = Result<T, String>;

const GREEN_TILES: u64 = 1 << 19 | 1 << 20 | 1 << 21 | 1 << 23 | 1 << 25 | 1 << tile::HATSU;
const SHUNTSU_START_MASK: u64 = 0x7f | 0x7f << tile::P1 | 0x7f << tile::S1;

#[derive(Clone, Debug)]
pub(crate) struct WinningHandFacts {
    full_counts: TileCountBuffer,
    full_tile_type_mask: u64,
    fixed_tile_type_mask: u64,
    pub omote_dora_count: i32,
    pub ura_dora_count: i32,
    pub fixed_aka_mask: i32,

    pub context: WinConditions,
    pub menzen: bool,
    pub seven_pairs_complete: bool,
    pub thirteen_orphans_complete: bool,
    pub standard_pattern_may_exist: bool,
    pub suit_mask: i32,
    pub has_honor: bool,
    pub tanyao: bool,
    pub honroutou: bool,
    pub ryuuiisou: bool,
    pub kan_count: i32,
    pub sequence_mask: i32,
    pub triplet_mask: u64,
    pub ittsu_mask: i32,
    pub declared_sequence_count: i32,
    pub anko_count: i32,
    pub declared_meld_fu: i32,
    pub every_mentsu_contains_terminal_or_honor: bool,
    pub every_mentsu_contains_terminal: bool,
}

impl WinningHandFacts {
    pub fn new(context: WinConditions) -> Self {
        WinningHandFacts {
            full_counts: TileCountBuffer::default(),
            full_tile_type_mask: 0,
            fixed_tile_type_mask: 0,
            omote_dora_count: 0,
            ura_dora_count: 0,
            fixed_aka_mask: 0,
            context,
            menzen: false,
            seven_pairs_complete: false,
            thirteen_orphans_complete: false,
            standard_pattern_may_exist: false,
            suit_mask: 0,
            has_honor: false,
            tanyao: false,
            honroutou: false,
            ryuuiisou: false,
            kan_count: 0,
            sequence_mask: 0,
            triplet_mask: 0,
            ittsu_mask: 0,
            declared_sequence_count: 0,
            anko_count: 0,
            declared_meld_fu: 0,
            every_mentsu_contains_terminal_or_honor: true,
            every_mentsu_contains_terminal: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        &mut self,
        shape: &dyn HandShapeView,
        hand: &dyn HandView,
        added_agari_tile: i32,
        context: WinConditions,
        dora_tile_types_packed: u64,
        dora_tile_type_count: i32,
        ura_dora_tile_types_packed: u64,
        ura_known_mask: i32,
    ) -> Res<()> {
        self.full_counts = TileCountBuffer::default();
        shape.copy_tile_counts_into(&mut self.full_counts)?;
        let mut concealed_mask = shape.concealed_tile_type_mask();
        let mut pair_mask = shape.concealed_pair_tile_type_mask();
        let mut concealed_count = shape.concealed_tile_count();
        let mut kokushi_types = shape.kokushi_tile_type_count();
        let mut kokushi_pairs = shape.kokushi_pair_tile_type_count();
        if added_agari_tile >= 0 {
            let previous = shape.count(added_agari_tile);
            self.full_counts.add(added_agari_tile)?;
            concealed_count += 1;
            let bit = 1u64 << added_agari_tile;
            if previous == 0 {
                concealed_mask |= bit;
                if tile::is_terminal_or_honor_of(added_agari_tile) {
                    kokushi_types += 1;
                }
            } else if previous == 1 {
                pair_mask |= bit;
                if tile::is_terminal_or_honor_of(added_agari_tile) {
                    kokushi_pairs += 1;
                }
            }
        }

        self.context = context;
        self.menzen = hand.is_menzen();
        self.seven_pairs_complete = self.menzen && hand.meld_count() == 0 && concealed_count == 14 && pair_mask.count_ones() == 7;
        self.thirteen_orphans_complete = self.menzen
            && hand.meld_count() == 0
            && concealed_count == 14
            && kokushi_types == 13
            && kokushi_pairs == 1
            && concealed_mask & !tile::TERMINAL_OR_HONOR_TYPE_MASK == 0;
        self.standard_pattern_may_exist = true;
        if self.seven_pairs_complete {
            // Seven pairs doubles as a standard hand only with at least two sequence start positions (four sequences).
            let shuntsu_starts = pair_mask & pair_mask >> 1 & pair_mask >> 2 & SHUNTSU_START_MASK;
            self.standard_pattern_may_exist = shuntsu_starts.count_ones() >= 2;
        }

        let meld_count = hand.meld_count();
        self.prepare_fixed_meld_facts(hand, meld_count)?;
        self.full_tile_type_mask = concealed_mask | self.fixed_tile_type_mask;
        // Whatever the fixed facts, the total with the concealed tiles must stay within four copies.
        for meld_index in 0..meld_count {
            let meld = hand.meld(meld_index)?;
            for tile_index in 0..meld.size() {
                self.full_counts.add(meld.tile_at(tile_index)?)?;
            }
        }

        self.suit_mask = if self.full_tile_type_mask & 0x1ff != 0 { 1 } else { 0 };
        if self.full_tile_type_mask & (0x1ff << 9) != 0 {
            self.suit_mask |= 2;
        }
        if self.full_tile_type_mask & (0x1ff << 18) != 0 {
            self.suit_mask |= 4;
        }
        self.has_honor = self.full_tile_type_mask & (0x7f << 27) != 0;
        self.tanyao = self.full_tile_type_mask & tile::TERMINAL_OR_HONOR_TYPE_MASK == 0;
        self.honroutou = self.full_tile_type_mask & !tile::TERMINAL_OR_HONOR_TYPE_MASK == 0;
        self.ryuuiisou = self.full_tile_type_mask & !GREEN_TILES == 0;
        self.omote_dora_count = self.count_dora(dora_tile_types_packed, dora_tile_type_count, -1)?;
        self.ura_dora_count = self.count_dora(ura_dora_tile_types_packed, dora_tile_type_count, ura_known_mask)?;
        Ok(())
    }

    /// Features that depend only on the fixed melds.
    fn prepare_fixed_meld_facts(&mut self, hand: &dyn HandView, meld_count: i32) -> Res<()> {
        self.kan_count = hand.kan_count();
        self.fixed_tile_type_mask = 0;
        self.fixed_aka_mask = 0;
        self.sequence_mask = 0;
        self.triplet_mask = 0;
        self.ittsu_mask = 0;
        self.declared_sequence_count = 0;
        self.anko_count = 0;
        self.declared_meld_fu = 0;
        self.every_mentsu_contains_terminal_or_honor = true;
        self.every_mentsu_contains_terminal = true;

        for meld_index in 0..meld_count {
            let meld = hand.meld(meld_index)?;
            let t = meld.base_tile_type();
            self.fixed_tile_type_mask |= meld.tile_type_mask();
            if meld.aka_source() != crate::meld::AkaSource::None {
                self.fixed_aka_mask |= 1 << (t / 9);
            }
            let terminal_or_honor = tile::is_terminal_or_honor_of(t);
            if meld.kind() == MeldKind::Chi {
                self.declared_sequence_count += 1;
                self.sequence_mask |= 1 << sequence_mask_index(t);
                self.ittsu_mask |= ittsu_bit(t);
                let number = t % 9;
                if number != 0 && number != 6 {
                    self.every_mentsu_contains_terminal_or_honor = false;
                    self.every_mentsu_contains_terminal = false;
                }
            } else {
                self.triplet_mask |= 1u64 << t;
                if meld.preserves_menzen() {
                    self.anko_count += 1;
                }
                if !terminal_or_honor {
                    self.every_mentsu_contains_terminal_or_honor = false;
                    self.every_mentsu_contains_terminal = false;
                } else if !tile::is_terminal_of(t) {
                    self.every_mentsu_contains_terminal = false;
                }
            }
            self.declared_meld_fu += match meld.kind() {
                MeldKind::Chi => 0,
                MeldKind::Pon => {
                    if terminal_or_honor {
                        4
                    } else {
                        2
                    }
                }
                MeldKind::Daiminkan | MeldKind::Kakan => {
                    if terminal_or_honor {
                        16
                    } else {
                        8
                    }
                }
                MeldKind::Ankan => {
                    if terminal_or_honor {
                        32
                    } else {
                        16
                    }
                }
            };
        }
        Ok(())
    }

    pub fn full_tile_count(&self, tile_type: i32) -> i32 {
        self.full_counts.count(tile_type)
    }

    pub fn is_honitsu(&self) -> bool {
        self.suit_mask.count_ones() == 1 && self.has_honor
    }
    pub fn is_chinitsu(&self) -> bool {
        self.suit_mask.count_ones() == 1 && !self.has_honor
    }
    pub fn is_tsuuiisou(&self) -> bool {
        self.suit_mask == 0
    }
    pub fn has_daisangen(&self) -> bool {
        self.full_tile_count(tile::HAKU) >= 3 && self.full_tile_count(tile::HATSU) >= 3 && self.full_tile_count(tile::CHUN) >= 3
    }
    pub fn wind_triplets(&self) -> i32 {
        (tile::TON..=tile::PEI).filter(|&t| self.full_tile_count(t) >= 3).count() as i32
    }
    pub fn has_wind_pair(&self) -> bool {
        (tile::TON..=tile::PEI).any(|t| self.full_tile_count(t) == 2)
    }

    fn count_dora(&self, packed: u64, count: i32, known_mask: i32) -> Res<i32> {
        let mut total = 0;
        for index in 0..count {
            if known_mask < 0 || known_mask & (1 << index) != 0 {
                let t = packed_tile(packed, index)?;
                if t as usize >= NUM_TILE_TYPES {
                    return Err(format!("Index {t} out of bounds for length {NUM_TILE_TYPES}"));
                }
                total += self.full_tile_count(t);
            }
        }
        Ok(total)
    }
}

pub(crate) fn sequence_mask_index(t: i32) -> i32 {
    (t / 9) * 7 + t % 9
}

pub(crate) fn ittsu_bit(t: i32) -> i32 {
    let number = t % 9;
    let suit = t / 9;
    match number {
        0 => 1 << (suit * 3),
        3 => 1 << (suit * 3 + 1),
        6 => 1 << (suit * 3 + 2),
        _ => 0,
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct DecompositionFacts {
    pub jantou_tile: i32,
    pub pair_fu: i32,
    pub pair_dragon: bool,
    pub sequence_mask: i32,
    pub triplet_mask: u64,
    pub ittsu_mask: i32,
    pub total_sequence_count: i32,
    pub anko_count: i32,
    pub peikou_count: i32,
    pub every_mentsu_contains_terminal_or_honor: bool,
    pub every_mentsu_contains_terminal: bool,
    pub machi_type_mask: i32,
    pub anko_fu: i32,
}

impl DecompositionFacts {
    /// Reads the cursor's current decomposition; returns the wait-shape mask of `agari_tile`.
    pub fn load(&mut self, hand: &WinningHandFacts, pattern: &WinningDecompositionCursor, agari_tile: i32) -> Res<i32> {
        self.jantou_tile = pattern.jantou_tile();
        self.pair_dragon = tile::is_dragon(self.jantou_tile);
        self.pair_fu = (if self.jantou_tile == hand.context.jikaze() { 2 } else { 0 })
            + (if self.jantou_tile == hand.context.bakaze() { 2 } else { 0 })
            + (if self.pair_dragon { 2 } else { 0 });
        self.sequence_mask = hand.sequence_mask | pattern.concealed_shuntsu_mask();
        self.triplet_mask = hand.triplet_mask | pattern.anko_tile_mask() as u64;
        self.ittsu_mask = hand.ittsu_mask | pattern.concealed_ittsu_mask();
        self.total_sequence_count = hand.declared_sequence_count + pattern.concealed_shuntsu_count();
        self.anko_count = hand.anko_count + pattern.anko_count();
        self.peikou_count = pattern.peikou_count();
        self.every_mentsu_contains_terminal_or_honor =
            hand.every_mentsu_contains_terminal_or_honor && pattern.every_mentsu_contains_terminal_or_honor();
        self.every_mentsu_contains_terminal = hand.every_mentsu_contains_terminal && pattern.every_mentsu_contains_terminal();
        self.machi_type_mask = pattern.machi_type_mask(agari_tile)?;
        self.anko_fu = pattern.anko_fu();
        Ok(self.machi_type_mask)
    }

    pub fn pair_is_valueless(&self) -> bool {
        self.pair_fu == 0
    }
    pub fn has_triplet(&self, t: i32) -> bool {
        self.triplet_mask & (1u64 << t) != 0
    }
    pub fn dragon_triplet_count(&self) -> i32 {
        let dragons = 1u64 << tile::HAKU | 1u64 << tile::HATSU | 1u64 << tile::CHUN;
        (self.triplet_mask & dragons).count_ones() as i32
    }
    pub fn has_sanshoku_doujun(&self) -> bool {
        self.sequence_mask & self.sequence_mask >> 7 & self.sequence_mask >> 14 & 0x7f != 0
    }
    pub fn has_sanshoku_doukou(&self) -> bool {
        self.triplet_mask & self.triplet_mask >> 9 & self.triplet_mask >> 18 & 0x1ff != 0
    }
    pub fn has_ittsu(&self) -> bool {
        (0..3).any(|suit| {
            let bits = 7 << (suit * 3);
            self.ittsu_mask & bits == bits
        })
    }
}

