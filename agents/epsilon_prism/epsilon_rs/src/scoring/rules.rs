// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `YakuRules.java` and `FuCalculator.java`: yaku sets from hand facts, decomposition facts and context, and
//! fu of one decomposition/wait placement. This replaces riichienv-core's `yaku::calculate_yaku` and fu logic because
//! Epsilon's yaku set differs (see `tests/riichienv_gaps.rs`) and the best-candidate choice has to be made over the
//! slice-1 cursor order, which riichienv's `find_divisions` does not reproduce.
use super::facts::{DecompositionFacts, WinningHandFacts};
use super::wait_shape::WaitShape;
use super::win_conditions::{RiichiState, WinConditions, WinMethod, WinSource};
use super::yaku::{yaku_bits as yb, ScoringYaku as Y};
use crate::tile;

pub(crate) fn evaluate_hand_yaku_mask(hand: &WinningHandFacts) -> u64 {
    let mut bits = yb::when(Y::Tanyao, hand.tanyao);
    bits |= yb::when(Y::Honroutou, hand.honroutou);
    if hand.is_chinitsu() {
        bits |= Y::Chinitsu.bit();
    } else if hand.is_honitsu() {
        bits |= Y::Honitsu.bit();
    }
    bits |= yb::when(Y::Sankantsu, hand.kan_count == 3);
    bits
}

pub(crate) fn evaluate_context_yaku_mask(menzen: bool, method: WinMethod, conditions: &WinConditions) -> u64 {
    let mut bits = 0u64;
    if menzen {
        bits |= match conditions.riichi_status() {
            RiichiState::None => 0,
            RiichiState::Riichi => Y::Riichi.bit(),
            RiichiState::DoubleRiichi => Y::DoubleRiichi.bit(),
        };
    }
    bits |= yb::when(Y::Ippatsu, menzen && conditions.riichi_status() != RiichiState::None && conditions.ippatsu());
    bits |= yb::when(Y::MenzenTsumo, menzen && method == WinMethod::Tsumo);
    bits |= yb::when(Y::Rinshan, method == WinMethod::Tsumo && conditions.source() == WinSource::Rinshan);
    bits |= yb::when(Y::Chankan, method == WinMethod::Ron && conditions.source() == WinSource::Chankan);
    if conditions.source() == WinSource::LastTile {
        bits |= if method == WinMethod::Tsumo { Y::Haitei.bit() } else { Y::Houtei.bit() };
    }
    bits
}

pub(crate) fn evaluate_hand_yakuman_mask(hand: &WinningHandFacts) -> u64 {
    // A completed thirteen orphans does not combine with any other yakuman.
    // Tenhou/chiihou are decided from the context and combined by the caller.
    if hand.thirteen_orphans_complete {
        return Y::Kokushi.bit();
    }
    let mut bits = yb::when(Y::Chuuren, hand.menzen && is_chuuren(hand));
    bits |= yb::when(Y::Daisangen, hand.has_daisangen());
    bits |= yb::when(Y::Tsuuiisou, hand.is_tsuuiisou());
    bits |= yb::when(Y::Ryuuiisou, hand.ryuuiisou);
    bits |= yb::when(Y::Chinroutou, hand.honroutou && !hand.has_honor);
    let wind_triplets = hand.wind_triplets();
    if wind_triplets == 4 {
        bits |= Y::Daisuushii.bit();
    } else if wind_triplets == 3 && hand.has_wind_pair() {
        bits |= Y::Shousuushii.bit();
    }
    bits |= yb::when(Y::Suukantsu, hand.kan_count == 4);
    bits
}

pub(crate) fn evaluate_context_yakuman_mask(method: WinMethod, conditions: &WinConditions) -> u64 {
    if method == WinMethod::Tsumo && conditions.uninterrupted_first_draw() && conditions.source() != WinSource::Rinshan {
        return if conditions.oya() { Y::Tenhou.bit() } else { Y::Chiihou.bit() };
    }
    0
}

pub(crate) fn evaluate_pattern_yaku_mask(hand: &WinningHandFacts, c: &DecompositionFacts) -> u64 {
    let mut bits = yb::when(Y::YakuhaiHaku, c.has_triplet(tile::HAKU))
        | yb::when(Y::YakuhaiHatsu, c.has_triplet(tile::HATSU))
        | yb::when(Y::YakuhaiChun, c.has_triplet(tile::CHUN))
        | yb::when(Y::YakuhaiSeat, c.has_triplet(hand.context.jikaze()))
        | yb::when(Y::YakuhaiRound, c.has_triplet(hand.context.bakaze()));
    if hand.menzen {
        if c.peikou_count >= 2 {
            bits |= Y::Ryanpeikou.bit();
        } else if c.peikou_count == 1 {
            bits |= Y::Ipeikou.bit();
        }
    }
    bits |= yb::when(Y::Sanshoku, c.has_sanshoku_doujun());
    bits |= yb::when(Y::SanshokuDoukou, c.has_sanshoku_doukou());
    bits |= yb::when(Y::Ittsu, c.has_ittsu());
    bits |= yb::when(Y::Toitoi, c.total_sequence_count == 0);
    bits |= yb::when(Y::Shousangen, c.pair_dragon && c.dragon_triplet_count() == 2);
    if c.total_sequence_count != 0 && c.every_mentsu_contains_terminal_or_honor && tile::is_terminal_or_honor_of(c.jantou_tile) {
        bits |= if c.every_mentsu_contains_terminal && tile::is_terminal_of(c.jantou_tile) { Y::Junchan.bit() } else { Y::Chanta.bit() };
    }
    bits
}

pub(crate) fn evaluate_candidate_yaku_mask(
    hand: &WinningHandFacts,
    c: &DecompositionFacts,
    method: WinMethod,
    shape: WaitShape,
    hand_yaku_mask: u64,
    hand_yakuman_mask: u64,
    pattern_yaku_mask: u64,
) -> u64 {
    let mut yakuman = hand_yakuman_mask;
    let opens_triplet = method == WinMethod::Ron && shape.opens_triplet_on_ron();
    yakuman |= yb::when(Y::Suuankou, hand.menzen && c.total_sequence_count == 0 && c.anko_count == 4 && !opens_triplet);
    if yakuman != 0 {
        return yakuman;
    }
    let placement = yb::when(Y::Sanankou, c.anko_count - (if opens_triplet { 1 } else { 0 }) >= 3)
        | yb::when(Y::Pinfu, hand.menzen && c.anko_count == 0 && c.pair_is_valueless() && shape == WaitShape::Ryanmen);
    yb::effective(hand_yaku_mask | pattern_yaku_mask | placement, hand.menzen)
}

fn is_chuuren(hand: &WinningHandFacts) -> bool {
    if !hand.is_chinitsu() {
        return false;
    }
    for suit in 0..3 {
        let base = suit * 9;
        if hand.full_tile_count(base) == 0 {
            continue;
        }
        let mut total = 0;
        let mut valid = true;
        for number in 0..9 {
            let count = hand.full_tile_count(base + number);
            total += count;
            if if number == 0 || number == 8 { count < 3 } else { count < 1 } {
                valid = false;
                break;
            }
        }
        if valid && total == 14 {
            return true;
        }
    }
    false
}

/// Fu of one decomposition and wait placement (`FuCalculator.calculate`).
pub(crate) fn calculate_fu(
    hand: &WinningHandFacts,
    candidate: &DecompositionFacts,
    method: WinMethod,
    machi_type: WaitShape,
    agari_tile: i32,
    yaku_mask: u64,
) -> i32 {
    if yb::contains(yaku_mask, Y::Pinfu) {
        return if method == WinMethod::Tsumo { 20 } else { 30 };
    }
    // rawFu = 20 + pair + melds + wait + (tsumo, or menzen ron)
    let mut raw_fu = 20 + candidate.pair_fu + candidate.anko_fu + hand.declared_meld_fu + machi_type.wait_fu();
    if method == WinMethod::Tsumo {
        raw_fu += 2;
    } else if hand.menzen {
        raw_fu += 10;
    }
    // A concealed triplet completed by the ron tile counts as an open one.
    if method == WinMethod::Ron && machi_type.opens_triplet_on_ron() && candidate.has_triplet(agari_tile) {
        raw_fu -= if tile::is_terminal_or_honor_of(agari_tile) { 4 } else { 2 };
    }
    30.max((raw_fu + 9) / 10 * 10)
}
