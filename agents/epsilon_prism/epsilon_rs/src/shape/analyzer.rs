// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/shape/HandShapeAnalyzer.java`, `HandShapeAnalysisBuffer.java`, `ImprovingTilesBuffer.java`.
//!
//! Java answers every query from the precomputed `hand-shape-v4.bin` tables; this port answers them from
//! riichienv-core instead (decision: reuse riichienv before porting Epsilon code, Java stays the oracle):
//!
//! * shanten of the best form (`calculateMinimum`, the `minimumShanten` field, `calculateAfterAdding`, ...):
//!   `riichienv_core::shanten::calc_shanten_from_counts` (nyanten tables) with `len_div3 = 4 - meldCount`.
//! * agari tests / winning tiles: `riichienv_core::agari::{is_agari, is_standard_agari, is_chiitoitsu, is_kokushi}`.
//! * improving tiles (ukeire masks): riichienv-core only has them behind its `python` feature (and returns counts, not
//!   masks), so they are a loop over the shanten above: a draw improves iff the best-form shanten after it drops
//!   below the threshold (this is what Java's per-form shortcuts compute).
//!
//! Remainders ported from Epsilon because riichienv-core does not expose them (all private to `shanten.rs`):
//!   * chiitoitsu / kokushi shanten on their own (3-line formulas),
//!   * the standard-form shanten on its own for a closed hand (`calc_normal` is private; `calc_shanten_from_counts`
//!     only returns the minimum over the three forms) -> `standard_fallback`, a small recursive search used only
//!     when the minimum is not attributable to the standard form,
//!   * a defensive `min` with those two special forms in `minimum_of`: `calc_shanten_from_counts` returns early when
//!     the standard shanten is <= 0, which could hide a completed chiitoitsu/kokushi (no such input was found).
//! Documented riichienv difference (pinned in `tests/riichienv_gaps.rs`): duplicate decompositions from
//! `find_divisions`.
//! Errors that are `IllegalArgumentException` in Java (bad sizes, impossible draws) are `Err(String)` here.
use super::state::HandShapeState;
use super::view::HandShapeView;
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};
use riichienv_core::agari;
use riichienv_core::shanten::{calc_normal_shanten, calc_shanten_from_counts, DrawShanten};
use riichienv_core::types::Hand as RiichiHand;

type Counts = [u8; NUM_TILE_TYPES];
const ALL_TILES: u64 = (1 << NUM_TILE_TYPES) - 1;

#[derive(Clone, Debug, Default)]
pub struct HandShapeAnalysisBuffer {
    pub minimum_shanten: i32,
    pub standard_shanten: i32,
    pub chiitoitsu_shanten: i32,
    pub kokushi_shanten: i32,
    pub special_hands_available: bool,
    pub ukeire_tile_type_mask: u64,
    pub agari_tile_type_mask: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ImprovingTilesBuffer {
    pub remaining_tile_count: i32,
    pub tile_type_count: i32,
    pub tile_type_mask: u64,
}

fn seven_pairs(distinct: i32, pairs: i32) -> i32 {
    6 - pairs + 0.max(7 - distinct)
}

fn thirteen_orphans(distinct: i32, pair: bool) -> i32 {
    13 - distinct - pair as i32
}

fn counts_of(hand: &dyn HandShapeView) -> Counts {
    let mut c = [0u8; NUM_TILE_TYPES];
    for (t, v) in c.iter_mut().enumerate() {
        *v = hand.count(t as i32) as u8;
    }
    c
}

fn chiitoitsu_of(counts: &Counts) -> i32 {
    let mut distinct = 0;
    let mut pairs = 0;
    for &c in counts {
        distinct += (c > 0) as i32;
        pairs += (c >= 2) as i32;
    }
    seven_pairs(distinct, pairs)
}

fn kokushi_of(counts: &Counts) -> i32 {
    let mut distinct = 0;
    let mut pair = false;
    for t in 0..NUM_TILE_TYPES {
        if tile::TERMINAL_OR_HONOR_TYPE_MASK >> t & 1 == 1 {
            distinct += (counts[t] > 0) as i32;
            pair |= counts[t] >= 2;
        }
    }
    thirteen_orphans(distinct, pair)
}

/// Best-form shanten (`calculateMinimum`): min(standard, chiitoitsu, kokushi) for a closed hand, standard otherwise.
fn minimum_of(counts: &Counts, melds: i32) -> i32 {
    let r = calc_shanten_from_counts(counts, (4 - melds) as u8) as i32;
    if melds == 0 {
        r.min(chiitoitsu_of(counts)).min(kokushi_of(counts))
    } else {
        r
    }
}

/// Standard-form shanten alone (`calculateStandard`).
fn standard_of(counts: &Counts, melds: i32) -> i32 {
    let r = calc_shanten_from_counts(counts, (4 - melds) as u8) as i32;
    if melds > 0 {
        return r;
    }
    // r = min(standard, chiitoitsu, kokushi) (or exactly the standard value if that is <= 0): it is the standard
    // shanten whenever it is below both special forms.
    if r < chiitoitsu_of(counts).min(kokushi_of(counts)) {
        return r;
    }
    // Without a 4-copy type the table form equals the exhaustive search (tested); with one, the search's semantics
    // (it may count on a 5th copy) differ, so only those hands take the slow path.
    if !counts.iter().any(|&v| v == 4) {
        return calc_normal_shanten(counts, 4) as i32;
    }
    standard_fallback(counts, melds)
}

/// Exhaustive standard-form shanten with Epsilon's semantics: (tiles still needed for a 14-tile agari) - 1, i.e.
/// 13 - 3*melds - (most tiles of the hand that can stay in a final shape of 4-melds sets + a pair).
fn standard_fallback(counts: &Counts, melds: i32) -> i32 {
    let mut c = *counts;
    let n: i32 = c.iter().map(|&v| v as i32).sum();
    let target = 4 - melds;
    let mut best_retained = 0;
    retain_search(&mut c, 0, 0, 0, false, n, target, &mut best_retained);
    13 - 3 * melds - best_retained
}

#[allow(clippy::too_many_arguments)]
fn retain_search(c: &mut Counts, from: usize, sets: i32, taatsu: i32, head: bool, n: i32, target: i32, best: &mut i32) {
    let mut i = from;
    while i < NUM_TILE_TYPES && c[i] == 0 {
        i += 1;
    }
    if i == NUM_TILE_TYPES {
        let used = 3 * sets + 2 * taatsu + 2 * head as i32;
        let free_slots = target - sets - taatsu;
        let singles = (n - used).min(free_slots + if head { 0 } else { 1 });
        *best = (*best).max(used + singles);
        return;
    }
    let suited = i < 27;
    let pos = i % 9;
    if c[i] >= 3 && sets + taatsu < target {
        c[i] -= 3;
        retain_search(c, i, sets + 1, taatsu, head, n, target, best);
        c[i] += 3;
    }
    if suited && pos <= 6 && c[i + 1] > 0 && c[i + 2] > 0 && sets + taatsu < target {
        c[i] -= 1;
        c[i + 1] -= 1;
        c[i + 2] -= 1;
        retain_search(c, i, sets + 1, taatsu, head, n, target, best);
        c[i] += 1;
        c[i + 1] += 1;
        c[i + 2] += 1;
    }
    if c[i] >= 2 {
        c[i] -= 2;
        if !head {
            retain_search(c, i, sets, taatsu, true, n, target, best);
        }
        if sets + taatsu < target {
            retain_search(c, i, sets, taatsu + 1, head, n, target, best);
        }
        c[i] += 2;
    }
    if sets + taatsu < target {
        if suited && pos <= 7 && c[i + 1] > 0 {
            c[i] -= 1;
            c[i + 1] -= 1;
            retain_search(c, i, sets, taatsu + 1, head, n, target, best);
            c[i] += 1;
            c[i + 1] += 1;
        }
        if suited && pos <= 6 && c[i + 2] > 0 {
            c[i] -= 1;
            c[i + 2] -= 1;
            retain_search(c, i, sets, taatsu + 1, head, n, target, best);
            c[i] += 1;
            c[i + 2] += 1;
        }
    }
    // the tile stays a loose tile
    c[i] -= 1;
    retain_search(c, i, sets, taatsu, head, n, target, best);
    c[i] += 1;
}

fn is_agari_counts(counts: &Counts) -> bool {
    let mut h = RiichiHand { counts: *counts };
    agari::is_agari(&mut h)
}

/// Tiles that complete a 13-effective-tile hand (riichienv `is_agari` after adding each tile).
fn agari_mask_of(counts: &Counts) -> u64 {
    let mut mask = 0u64;
    let mut c = *counts;
    for t in 0..NUM_TILE_TYPES {
        if (c[t] as usize) < TILES_PER_TYPE {
            c[t] += 1;
            if is_agari_counts(&c) {
                mask |= 1 << t;
            }
            c[t] -= 1;
        }
    }
    mask
}

/// The chiitoitsu and kokushi shanten of a closed hand.
fn special_of(hand: &dyn HandShapeView) -> Option<(i32, i32)> {
    (hand.meld_count() == 0).then(|| {
        (
            seven_pairs(hand.distinct_concealed_tile_type_count(), hand.concealed_pair_tile_type_count()),
            thirteen_orphans(hand.kokushi_tile_type_count(), hand.kokushi_pair_tile_type_count() > 0),
        )
    })
}

/// Draws that bring the best form's shanten below `threshold` (never for 14 effective tiles): the standard form's from
/// `keys` (loaded with the hand), and a special form's (`special_of`), which a draw lowers by one at most.
fn improving_mask_of(keys: &DrawShanten, hand: &dyn HandShapeView, special: Option<(i32, i32)>, threshold: i32) -> u64 {
    if hand.effective_tile_count() == 14 {
        return 0;
    }
    let sets = (4 - hand.meld_count()) as u8;
    let mut mask = keys.draws_below(sets, threshold.clamp(-2, i8::MAX as i32) as i8);
    if let Some((pairs, orphans)) = special {
        if pairs.min(orphans) < threshold {
            return keys.draws_below(sets, i8::MAX); // (every draw there is)
        }
        let (held, paired) = (hand.concealed_tile_type_mask(), hand.concealed_pair_tile_type_mask());
        let (new, single) = (ALL_TILES & !held, held & !paired);
        if pairs - 1 < threshold {
            mask |= single | if held.count_ones() < 7 { new } else { 0 };
        }
        if orphans - 1 < threshold {
            let pair = paired & tile::TERMINAL_OR_HONOR_TYPE_MASK != 0;
            mask |= tile::TERMINAL_OR_HONOR_TYPE_MASK & (new | if pair { 0 } else { single });
        }
    }
    mask
}

/// The loop form of `improving_mask_of` (reference for its test).
#[cfg(test)]
fn improving_mask_reference(counts: &Counts, melds: i32, effective: i32, threshold: i32) -> u64 {
    if effective == 14 {
        return 0;
    }
    let mut mask = 0u64;
    let mut c = *counts;
    for t in 0..NUM_TILE_TYPES {
        if (c[t] as usize) < TILES_PER_TYPE {
            c[t] += 1;
            if minimum_of(&c, melds) < threshold {
                mask |= 1 << t;
            }
            c[t] -= 1;
        }
    }
    mask
}

type Res<T> = Result<T, String>;

fn validate_shape(hand: &dyn HandShapeView) -> Res<()> {
    if hand.meld_count() < 0 || hand.meld_count() > 4 || hand.concealed_tile_count() < 0 || hand.effective_tile_count() > 14 {
        return Err("invalid hand shape size".into());
    }
    Ok(())
}

fn require_effective_tiles(hand: &dyn HandShapeView, expected: i32) -> Res<()> {
    validate_shape(hand)?;
    if hand.effective_tile_count() != expected {
        return Err(format!("expected {expected} effective tiles, got {}", hand.effective_tile_count()));
    }
    Ok(())
}

fn require_count_array(counts: Option<&[i32]>, nullable: bool) -> Res<()> {
    match counts {
        None if nullable => Ok(()),
        Some(c) if c.len() == NUM_TILE_TYPES => Ok(()),
        _ => Err("counts must contain 34 entries".into()),
    }
}

fn loaded(counts: &[i32], meld_count: i32) -> Res<HandShapeState> {
    let mut s = HandShapeState::new();
    s.load_counts(counts, meld_count)?;
    Ok(s)
}

/// Java's `HandShapeAnalyzer`. Contract violations (`IllegalArgumentException` in Java) are `Err`.
#[derive(Debug, Default)]
pub struct HandShapeAnalyzer {
    keys: DrawShanten,
}

impl HandShapeAnalyzer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn analyze_into(&mut self, hand: &dyn HandShapeView, destination: &mut HandShapeAnalysisBuffer) -> Res<()> {
        validate_shape(hand)?;
        let counts = counts_of(hand);
        let melds = hand.meld_count();
        let special = melds == 0;
        let (pairs, orphans) = special_of(hand).unwrap_or((0, 0));
        self.keys.load(&counts);
        let table = self.keys.shanten((4 - melds) as u8) as i32;
        // (`standard_of`)
        let standard = if special && table >= pairs.min(orphans) && counts.contains(&4) {
            standard_fallback(&counts, melds)
        } else {
            table
        };
        let minimum = if special { standard.min(pairs).min(orphans) } else { standard };
        let effective = hand.effective_tile_count();
        let improving = improving_mask_of(&self.keys, hand, special_of(hand), minimum);
        destination.minimum_shanten = minimum;
        destination.standard_shanten = standard;
        destination.chiitoitsu_shanten = pairs;
        destination.kokushi_shanten = orphans;
        destination.special_hands_available = special;
        destination.ukeire_tile_type_mask = improving;
        destination.agari_tile_type_mask = if minimum == 0 && effective == 13 { agari_mask_of(&counts) } else { 0 };
        Ok(())
    }

    pub fn calculate_minimum(&mut self, hand: &dyn HandShapeView) -> Res<i32> {
        validate_shape(hand)?;
        Ok(minimum_of(&counts_of(hand), hand.meld_count()))
    }

    pub fn calculate_minimum_counts(&mut self, counts: &[i32], meld_count: i32) -> Res<i32> {
        self.calculate_minimum(&loaded(counts, meld_count)?)
    }

    pub fn calculate_standard(&mut self, hand: &dyn HandShapeView) -> Res<i32> {
        validate_shape(hand)?;
        Ok(standard_of(&counts_of(hand), hand.meld_count()))
    }

    /// The second argument is the number of fixed melds, not the number of remaining melds.
    pub fn calculate_standard_counts(&mut self, counts: &[i32], meld_count: i32) -> Res<i32> {
        self.calculate_standard(&loaded(counts, meld_count)?)
    }

    pub fn calculate_chiitoitsu(&mut self, hand: &dyn HandShapeView) -> Res<i32> {
        validate_shape(hand)?;
        Ok(if hand.meld_count() == 0 {
            seven_pairs(hand.distinct_concealed_tile_type_count(), hand.concealed_pair_tile_type_count())
        } else {
            i32::MAX
        })
    }

    pub fn calculate_chiitoitsu_counts(&mut self, counts: &[i32]) -> Res<i32> {
        self.calculate_chiitoitsu(&loaded(counts, 0)?)
    }

    pub fn calculate_kokushi(&mut self, hand: &dyn HandShapeView) -> Res<i32> {
        validate_shape(hand)?;
        Ok(if hand.meld_count() == 0 {
            thirteen_orphans(hand.kokushi_tile_type_count(), hand.kokushi_pair_tile_type_count() > 0)
        } else {
            i32::MAX
        })
    }

    pub fn calculate_kokushi_counts(&mut self, counts: &[i32]) -> Res<i32> {
        self.calculate_kokushi(&loaded(counts, 0)?)
    }

    pub fn calculate_after_adding(&mut self, hand: &dyn HandShapeView, tile_type: i32) -> Res<i32> {
        validate_shape(hand)?;
        tile::require_valid_type(tile_type, "tileType")?;
        if hand.effective_tile_count() >= 14 || hand.count(tile_type) >= TILES_PER_TYPE as i32 {
            return Err("draw exceeds the hand or tile capacity".into());
        }
        let mut c = counts_of(hand);
        c[tile_type as usize] += 1;
        Ok(minimum_of(&c, hand.meld_count()))
    }

    pub fn calculate_minimum_after_removing(&mut self, hand: &dyn HandShapeView, tile_type: i32) -> Res<i32> {
        validate_shape(hand)?;
        let mut removal = HandShapeState::new();
        removal.load(hand);
        removal.remove(tile_type)?;
        self.calculate_minimum(&removal)
    }

    pub fn is_agari(&mut self, hand: &dyn HandShapeView) -> Res<bool> {
        require_effective_tiles(hand, 14)?;
        // A completed hand is the only hand with shanten -1; riichienv's agari test says the same.
        Ok(is_agari_counts(&counts_of(hand)))
    }

    pub fn is_agari_counts(&mut self, counts: &[i32]) -> Res<bool> {
        self.is_agari(&loaded(counts, 0)?)
    }

    pub fn is_standard_agari(&mut self, hand: &dyn HandShapeView) -> Res<bool> {
        require_effective_tiles(hand, 14)?;
        Ok(agari::is_standard_agari(&mut RiichiHand { counts: counts_of(hand) }))
    }

    pub fn is_standard_agari_counts(&mut self, counts: &[i32]) -> Res<bool> {
        self.is_standard_agari(&loaded(counts, 0)?)
    }

    pub fn is_chiitoitsu_counts(&mut self, counts: &[i32]) -> Res<bool> {
        let s = loaded(counts, 0)?;
        require_effective_tiles(&s, 14)?;
        Ok(agari::is_chiitoitsu(&RiichiHand { counts: counts_of(&s) }))
    }

    pub fn is_kokushi_counts(&mut self, counts: &[i32]) -> Res<bool> {
        let s = loaded(counts, 0)?;
        require_effective_tiles(&s, 14)?;
        Ok(agari::is_kokushi(&RiichiHand { counts: counts_of(&s) }))
    }

    /// Winning tile types of a 13-effective-tile hand, ignoring yaku, furiten and remaining copies.
    pub fn agari_tile_type_mask(&mut self, hand: &dyn HandShapeView) -> Res<u64> {
        require_effective_tiles(hand, 13)?;
        Ok(agari_mask_of(&counts_of(hand)))
    }

    pub fn agari_tile_type_mask_counts(&mut self, counts: &[i32], meld_count: i32) -> Res<u64> {
        self.agari_tile_type_mask(&loaded(counts, meld_count)?)
    }

    pub fn agari_tile_type_mask_after_removing(
        &mut self,
        hand: &dyn HandShapeView,
        tile_type: i32,
        remove_count: i32,
        meld_count_after_removal: i32,
    ) -> Res<u64> {
        validate_shape(hand)?;
        tile::require_valid_type(tile_type, "tileType")?;
        if remove_count < 1 || remove_count > hand.count(tile_type) {
            return Err(format!("invalid removal count: {remove_count}"));
        }
        let mut removal = HandShapeState::new();
        removal.load(hand);
        removal.set_meld_count(meld_count_after_removal)?;
        for _ in 0..remove_count {
            removal.remove(tile_type)?;
        }
        self.agari_tile_type_mask(&removal)
    }

    /// Draws that lower the best form's shanten below `current_shanten`, ignoring remaining copies; zero for 14
    /// effective tiles.
    pub fn improving_tile_type_mask(&mut self, hand: &dyn HandShapeView, current_shanten: i32) -> Res<u64> {
        validate_shape(hand)?;
        self.keys.load(&counts_of(hand));
        Ok(improving_mask_of(&self.keys, hand, special_of(hand), current_shanten))
    }

    /// Writes the improving tile types not exhausted by the hand and `visible_counts` (which excludes the own hand),
    /// ascending; returns how many were written.
    pub fn write_improving_tile_types(
        &mut self,
        hand: &dyn HandShapeView,
        visible_counts: Option<&[i32]>,
        current_shanten: i32,
        destination: &mut [i32],
    ) -> Res<usize> {
        require_count_array(visible_counts, true)?;
        let mut mask = self.improving_tile_type_mask(hand, current_shanten)?;
        let mut written = 0;
        while mask != 0 {
            let t = mask.trailing_zeros() as usize;
            let visible = visible_counts.map_or(0, |v| v[t]);
            if TILES_PER_TYPE as i32 - hand.count(t as i32) - visible > 0 {
                *destination.get_mut(written).ok_or("destination too short")? = t as i32;
                written += 1;
            }
            mask &= mask - 1;
        }
        Ok(written)
    }

    pub fn summarize_improvements_into(
        &mut self,
        hand: &dyn HandShapeView,
        remaining_counts: &[i32],
        current_shanten: i32,
        destination: &mut ImprovingTilesBuffer,
    ) -> Res<()> {
        require_count_array(Some(remaining_counts), false)?;
        let mut mask = self.improving_tile_type_mask(hand, current_shanten)?;
        let mut live = 0u64;
        let mut count = 0;
        while mask != 0 {
            let t = mask.trailing_zeros() as usize;
            if remaining_counts[t] > 0 {
                live |= 1 << t;
                count += remaining_counts[t];
            }
            mask &= mask - 1;
        }
        destination.tile_type_mask = live;
        destination.tile_type_count = live.count_ones() as i32;
        destination.remaining_tile_count = count;
        Ok(())
    }

    pub fn remaining_improvement_tile_count(
        &mut self,
        hand: &dyn HandShapeView,
        remaining_counts: &[i32],
        current_shanten: i32,
    ) -> Res<i32> {
        require_count_array(Some(remaining_counts), false)?;
        let mut mask = self.improving_tile_type_mask(hand, current_shanten)?;
        let mut count = 0;
        while mask != 0 {
            count += 0.max(remaining_counts[mask.trailing_zeros() as usize]);
            mask &= mask - 1;
        }
        Ok(count)
    }

    pub fn count_tiles(counts: &[i32]) -> Res<i32> {
        if counts.len() != NUM_TILE_TYPES {
            return Err("counts must contain 34 entries".into());
        }
        let mut total = 0;
        for &c in counts {
            if !(0..=TILES_PER_TYPE as i32).contains(&c) {
                return Err(format!("invalid tile count: {c}"));
            }
            total += c;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod nyanten_equivalence {
    use super::*;

    /// xorshift64*: deterministic, no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// A random concealed hand of `size` tiles (at most 4 copies of a type), drawn from `kinds` tile types.
    fn hand(rng: &mut Rng, size: usize, kinds: &[usize]) -> Counts {
        let mut c = [0u8; NUM_TILE_TYPES];
        let mut placed = 0;
        while placed < size {
            let t = kinds[rng.below(kinds.len())];
            if c[t] < 4 {
                c[t] += 1;
                placed += 1;
            }
        }
        c
    }

    /// The nyanten standard form equals the exhaustive `standard_fallback` (Epsilon's semantics) and the per-suit keys
    /// (which carry over from hand to hand) give the same, over random hands of every meld count, 3k+1 and 3k+2 sizes, half of them
    /// concentrated on few types (quads, 4-copy limits).
    #[test]
    fn standard_form_and_suit_keys_match() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let all: Vec<usize> = (0..NUM_TILE_TYPES).collect();
        let mut keys = DrawShanten::default();
        let (mut tested, mut quads, mut quad_diff) = (0u32, 0u32, 0u32);
        for i in 0..3_000_000u32 {
            let melds = (i % 5) as i32;
            let size = (13 - 3 * melds) as usize + (i / 5 % 2) as usize;
            let kinds: Vec<usize> = if i % 2 == 0 {
                all.clone()
            } else {
                let n = 2 + rng.below(9);
                let base = rng.below(NUM_TILE_TYPES);
                let mut v: Vec<usize> = (0..n).map(|k| (base + k * (1 + rng.below(3))) % NUM_TILE_TYPES).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            if kinds.len() * 4 < size {
                continue;
            }
            let c = hand(&mut rng, size, &kinds);
            let want = standard_fallback(&c, melds);
            let got = calc_normal_shanten(&c, (4 - melds) as u8) as i32;
            let quad = c.iter().any(|&v| v == 4);
            if quad {
                quads += 1;
                quad_diff += (got != want) as u32;
            } else {
                tested += 1;
                assert_eq!(got, want, "standard form differs for {c:?} with {melds} melds");
            }
            keys.load(&c);
            assert_eq!(keys.shanten((4 - melds) as u8) as i32, got);
        }
        eprintln!("no-quad hands equal: {tested}; quad hands {quads}, differing {quad_diff}");
    }

    /// `analyze_into` equals the loop over `minimum_of` and `standard_of`, on hands that share suits with the last one
    /// (a run of discards) and on fresh ones.
    #[test]
    fn improving_mask_matches_reference() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let all: Vec<usize> = (0..NUM_TILE_TYPES).collect();
        let mut analyzer = HandShapeAnalyzer::new();
        let mut out = HandShapeAnalysisBuffer::default();
        for i in 0..300_000u32 {
            let melds = (i % 5) as i32;
            let size = (14 - 3 * melds) as usize;
            let kinds: Vec<usize> = if i % 2 == 0 {
                all.clone()
            } else {
                let n = 4 + rng.below(9);
                let base = rng.below(NUM_TILE_TYPES);
                let mut v: Vec<usize> = (0..n).map(|k| (base + k * (1 + rng.below(3))) % NUM_TILE_TYPES).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            if kinds.len() * 4 < size {
                continue;
            }
            let mut c = hand(&mut rng, size, &kinds);
            for t in 0..NUM_TILE_TYPES {
                if c[t] == 0 {
                    continue;
                }
                c[t] -= 1;
                let state = loaded(&c.map(i32::from), melds).unwrap();
                analyzer.analyze_into(&state, &mut out).unwrap();
                let want = (minimum_of(&c, melds), standard_of(&c, melds));
                assert_eq!((out.minimum_shanten, out.standard_shanten), want, "{c:?} melds {melds}");
                let threshold = i as i32 % 9 - 1;
                let any = analyzer.improving_tile_type_mask(&state, threshold).unwrap();
                assert_eq!(any, improving_mask_reference(&c, melds, size as i32 - 1, threshold), "{c:?} melds {melds} below {threshold}");
                assert_eq!(out.ukeire_tile_type_mask, improving_mask_reference(&c, melds, size as i32 - 1, want.0), "{c:?} melds {melds}");
                c[t] += 1;
            }
        }
    }
}
