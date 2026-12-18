// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/scoring/HandScoreEvaluator.java`: yaku, fu and score of a winning hand.
//!
//! Why this is ported instead of calling riichienv-core's `HandEvaluator::calc` (details and mismatch examples in
//! `tests/riichienv_gaps.rs`): the best of several decompositions is chosen by `consider`, which keeps the EARLIER
//! candidate on equal points/han/fu, so the stored yaku bits depend on the enumeration order of
//! [`WinningDecompositionCursor`] (table order, honors innermost). riichienv enumerates in its own order, has its own
//! yaku set (double yakuman, kokushi 13-wait, ura/aka as yaku) and rounds fu per its own rules.
//!
//! One evaluator belongs to one worker (it owns scratch state). Furiten and settlement are not its job.
use super::buffers::{HandScoreBatchBuffer, HandScoreBuffer};
use super::facts::{DecompositionFacts, WinningHandFacts};
use super::rules;
use super::score_math;
use super::wait_shape::WaitShape;
use super::win_conditions::{RiichiState, WinConditions, WinMethod};
use super::yaku::{yaku_bits as yb, ScoringYaku};
use crate::dora::{self, DoraState};
use crate::hand::HandView;
use crate::shape::{HandShapeView, WinningDecompositionCursor};
use crate::tile::{self, NUM_TILE_TYPES};

type Res<T> = Result<T, String>;

pub const RON: i32 = 1;
pub const TSUMO: i32 = 2;
pub const BOTH: i32 = RON | TSUMO;

/// Dora rows in the form the evaluator consumes (`doraTileTypesPacked`, count, ura row, ura known mask).
#[derive(Clone, Copy, Debug, Default)]
struct DoraRows {
    dora: u64,
    count: i32,
    ura: u64,
    ura_known: i32,
}

fn dora_rows(dora: Option<&DoraState>, include_ura: bool) -> DoraRows {
    match dora {
        None => DoraRows::default(),
        Some(d) => DoraRows {
            dora: d.dora_tile_types_packed(),
            count: d.indicator_count(),
            ura: if include_ura { d.ura_dora_tile_types_packed() } else { 0 },
            ura_known: if include_ura { d.ura_known_mask() } else { 0 },
        },
    }
}

pub struct HandScoreEvaluator {
    hand: WinningHandFacts,
    decomposition: DecompositionFacts,
    cursor: WinningDecompositionCursor,
    hand_yaku: Vec<u64>,
    hand_yakuman: Vec<u64>,
    red_counts: Vec<i32>,
    ura_counts: Vec<i32>,
    remaining_placements: i32,
    current_wait: WaitShape,
    current_pattern_yaku: u64,
    #[cfg(feature = "diagnostics")]
    equal_candidates: u64,
    #[cfg(feature = "diagnostics")]
    equal_candidates_different_bits: u64,
}

impl Default for HandScoreEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

impl HandScoreEvaluator {
    pub fn new() -> Self {
        let any = WinConditions::public_decision(tile::TON, tile::TON, RiichiState::None).expect("valid winds");
        HandScoreEvaluator {
            hand: WinningHandFacts::new(any),
            decomposition: DecompositionFacts::default(),
            cursor: WinningDecompositionCursor::new(),
            hand_yaku: vec![0; 8],
            hand_yakuman: vec![0; 8],
            red_counts: vec![0; 8],
            ura_counts: vec![0; 8],
            remaining_placements: 0,
            current_wait: WaitShape::Tanki,
            current_pattern_yaku: 0,
            #[cfg(feature = "diagnostics")]
            equal_candidates: 0,
            #[cfg(feature = "diagnostics")]
            equal_candidates_different_bits: 0,
        }
    }

    /// Informational counters of the tie-break in `consider` (feature `diagnostics`): later candidates that equalled
    /// the stored one in points, han and fu (the earlier one is kept), and how many of those also differed in yaku bits.
    #[cfg(feature = "diagnostics")]
    pub fn tie_break_counts(&self) -> (u64, u64) {
        (self.equal_candidates, self.equal_candidates_different_bits)
    }

    /// Scores a completed hand (14 effective tiles, `tile` held). The output is cleared first and stays clear when
    /// the hand has no yaku.
    #[allow(clippy::too_many_arguments)]
    pub fn score_completed(
        &mut self,
        source: &dyn HandView,
        tile: i32,
        method: WinMethod,
        conditions: &WinConditions,
        dora: Option<&DoraState>,
        include_ura: bool,
        owned_aka_mask: i32,
        output: &mut HandScoreBuffer,
    ) -> Res<bool> {
        self.score_single(source, tile, false, method, conditions, dora, include_ura, owned_aka_mask, output)
    }

    /// Scores a 13-effective-tile hand with `tile` virtually added; the input is not changed.
    #[allow(clippy::too_many_arguments)]
    pub fn score_after_adding(
        &mut self,
        source: &dyn HandView,
        tile: i32,
        method: WinMethod,
        conditions: &WinConditions,
        dora: Option<&DoraState>,
        include_ura: bool,
        owned_aka_mask: i32,
        output: &mut HandScoreBuffer,
    ) -> Res<bool> {
        self.score_single(source, tile, true, method, conditions, dora, include_ura, owned_aka_mask, output)
    }

    /// Decomposes a completed hand once and finds the best result for each configured condition.
    pub fn score_completed_batch(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        dora: Option<&DoraState>,
        include_ura: bool,
        output: &mut HandScoreBatchBuffer,
    ) -> Res<()> {
        self.score(shape, fixed_hand, tile, false, dora_rows(dora, include_ura), output)
    }

    /// Like [`Self::score_completed_batch`] for a 13-tile shape with `tile` added virtually. All conditions must share
    /// the seat and round winds; each owned-aka mask includes the fixed melds' reds and needs the matching fives.
    pub fn score_after_adding_batch(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        dora: Option<&DoraState>,
        include_ura: bool,
        output: &mut HandScoreBatchBuffer,
    ) -> Res<()> {
        self.score(shape, fixed_hand, tile, true, dora_rows(dora, include_ura), output)
    }

    /// Same scoring with the omote dora given as primitives (for callers that cannot build a `DoraState`); ura dora is
    /// not counted.
    pub fn score_after_adding_batch_packed(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        dora_tile_types_packed: u64,
        dora_count: i32,
        output: &mut HandScoreBatchBuffer,
    ) -> Res<()> {
        require_dora(dora_tile_types_packed, dora_count)?;
        let rows = DoraRows { dora: dora_tile_types_packed, count: dora_count, ura: 0, ura_known: 0 };
        self.score(shape, fixed_hand, tile, true, rows, output)
    }

    /// Which of the requested methods ([`RON`] / [`TSUMO`] bits) have a yaku with a completed hand.
    pub fn probe_completed(&mut self, source: &dyn HandView, tile: i32, requested_methods: i32, conditions: &WinConditions) -> Res<i32> {
        self.probe(source, source, tile, false, requested_methods, conditions)
    }

    pub fn probe_after_adding(&mut self, source: &dyn HandView, tile: i32, requested_methods: i32, conditions: &WinConditions) -> Res<i32> {
        self.probe(source, source, tile, true, requested_methods, conditions)
    }

    /// Yaku-existence test (no fu, no dora) that also works on a search cursor holding only the shape.
    pub fn probe_after_adding_shape(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        requested_methods: i32,
        conditions: &WinConditions,
    ) -> Res<i32> {
        self.probe(shape, fixed_hand, tile, true, requested_methods, conditions)
    }

    #[allow(clippy::too_many_arguments)]
    fn score_single(
        &mut self,
        source: &dyn HandView,
        tile: i32,
        adding: bool,
        method: WinMethod,
        conditions: &WinConditions,
        dora: Option<&DoraState>,
        include_ura: bool,
        owned_aka_mask: i32,
        output: &mut HandScoreBuffer,
    ) -> Res<bool> {
        output.clear();
        self.load(source, source, tile, adding, conditions, dora_rows(dora, include_ura))?;
        self.validate_aka_mask(owned_aka_mask, source, if adding { tile } else { -1 })?;
        let yakuman = rules::evaluate_hand_yakuman_mask(&self.hand) | rules::evaluate_context_yakuman_mask(method, conditions);
        let normal_yaku = if yakuman == 0 {
            rules::evaluate_hand_yaku_mask(&self.hand) | rules::evaluate_context_yaku_mask(self.hand.menzen, method, conditions)
        } else {
            0
        };
        let red = owned_aka_mask.count_ones() as i32;
        let ura = self.ura_count(conditions);
        if self.hand.thirteen_orphans_complete || self.hand.seven_pairs_complete {
            let bits = self.special_yaku(normal_yaku, yakuman);
            self.consider(output, bits, if self.hand.seven_pairs_complete { 25 } else { 0 }, red, ura)?;
        }
        if self.hand.thirteen_orphans_complete || !self.hand.standard_pattern_may_exist {
            return Ok(output.available());
        }
        self.bind(source, tile, adding)?;
        while self.next_placement(tile)? {
            let bits = self.candidate_yaku(method, normal_yaku, yakuman);
            if bits != 0 {
                let fu = self.candidate_fu(method, tile, bits);
                self.consider(output, bits, fu, red, ura)?;
            }
        }
        Ok(output.available())
    }

    fn score(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        adding: bool,
        rows: DoraRows,
        output: &mut HandScoreBatchBuffer,
    ) -> Res<()> {
        for result in output.results.iter_mut() {
            result.clear();
        }
        if output.size == 0 {
            return Err("empty scoring batch".into());
        }
        let common = output.conditions[0].ok_or("unconfigured condition")?;
        self.load(shape, fixed_hand, tile, adding, &common, rows)?;
        let size = output.size;
        if self.hand.thirteen_orphans_complete || self.hand.seven_pairs_complete && !self.hand.standard_pattern_may_exist {
            for i in 0..size {
                self.validate_condition(output, i, shape, if adding { tile } else { -1 }, &common)?;
            }
            return self.score_special_batch(output);
        }
        self.ensure_capacity(size);
        let structural_yakuman = rules::evaluate_hand_yakuman_mask(&self.hand);
        let mut common_yaku = 0u64;
        let mut common_yaku_prepared = false;
        for i in 0..size {
            let conditions = self.validate_condition(output, i, shape, if adding { tile } else { -1 }, &common)?;
            let context_yaku = if self.hand.menzen { output.closed_context_yaku_masks[i] } else { output.open_context_yaku_masks[i] };
            self.hand_yakuman[i] = structural_yakuman | output.context_yakuman_masks[i];
            if self.hand_yakuman[i] == 0 {
                if !common_yaku_prepared {
                    common_yaku = rules::evaluate_hand_yaku_mask(&self.hand);
                    common_yaku_prepared = true;
                }
                self.hand_yaku[i] = common_yaku | context_yaku;
            } else {
                self.hand_yaku[i] = 0;
            }
            self.red_counts[i] = output.owned_aka_masks[i].count_ones() as i32;
            self.ura_counts[i] = self.ura_count(&conditions);
        }

        // Special forms are also checked for completion first: tile types and context alone never make a yakuman.
        if self.hand.thirteen_orphans_complete || self.hand.seven_pairs_complete {
            for i in 0..size {
                let bits = self.special_yaku(self.hand_yaku[i], self.hand_yakuman[i]);
                let fu = if self.hand.seven_pairs_complete { 25 } else { 0 };
                let (red, ura) = (self.red_counts[i], self.ura_counts[i]);
                self.consider(&mut output.results[i], bits, fu, red, ura)?;
            }
        }

        if self.hand.thirteen_orphans_complete || !self.hand.standard_pattern_may_exist {
            return Ok(());
        }
        self.bind(shape, tile, adding)?;
        while self.next_placement(tile)? {
            for i in 0..size {
                let method = output.methods[i].ok_or("unconfigured method")?;
                let bits = self.candidate_yaku(method, self.hand_yaku[i], self.hand_yakuman[i]);
                if bits != 0 {
                    let fu = self.candidate_fu(method, tile, bits);
                    let (red, ura) = (self.red_counts[i], self.ura_counts[i]);
                    self.consider(&mut output.results[i], bits, fu, red, ura)?;
                }
            }
        }
        Ok(())
    }

    fn validate_condition(
        &self,
        output: &HandScoreBatchBuffer,
        index: usize,
        shape: &dyn HandShapeView,
        added_tile: i32,
        common: &WinConditions,
    ) -> Res<WinConditions> {
        let conditions = output.conditions[index].ok_or("unconfigured condition")?;
        output.methods[index].ok_or("unconfigured method")?;
        if conditions.jikaze() != common.jikaze() || conditions.bakaze() != common.bakaze() {
            return Err("batch winds must match".into());
        }
        self.validate_aka_mask(output.owned_aka_masks[index], shape, added_tile)?;
        Ok(conditions)
    }

    /// Special forms that do not compete with a standard form are scored after every condition has been validated.
    fn score_special_batch(&mut self, output: &mut HandScoreBatchBuffer) -> Res<()> {
        let structural_yakuman = rules::evaluate_hand_yakuman_mask(&self.hand);
        let mut common_yaku = 0u64;
        let mut common_yaku_prepared = false;
        let fu = if self.hand.seven_pairs_complete { 25 } else { 0 };
        for i in 0..output.size {
            let context_yaku = if self.hand.menzen { output.closed_context_yaku_masks[i] } else { output.open_context_yaku_masks[i] };
            let yakuman = structural_yakuman | output.context_yakuman_masks[i];
            let mut normal_yaku = 0u64;
            if yakuman == 0 {
                if !common_yaku_prepared {
                    common_yaku = rules::evaluate_hand_yaku_mask(&self.hand);
                    common_yaku_prepared = true;
                }
                normal_yaku = common_yaku | context_yaku;
            }
            let bits = self.special_yaku(normal_yaku, yakuman);
            let red = output.owned_aka_masks[i].count_ones() as i32;
            let ura = self.ura_count(&output.conditions[i].ok_or("unconfigured condition")?);
            self.consider(&mut output.results[i], bits, fu, red, ura)?;
        }
        Ok(())
    }

    fn special_yaku(&self, normal_yaku: u64, yakuman: u64) -> u64 {
        if yakuman != 0 {
            yakuman
        } else {
            yb::effective(normal_yaku | ScoringYaku::Chiitoitsu.bit(), self.hand.menzen)
        }
    }

    /// Reads one decomposition and hands out each wait placement of the winning tile in turn.
    fn next_placement(&mut self, tile: i32) -> Res<bool> {
        while self.remaining_placements == 0 {
            if !self.cursor.next() {
                return Ok(false);
            }
            self.remaining_placements = self.decomposition.load(&self.hand, &self.cursor, tile)?;
            if self.remaining_placements != 0 {
                self.current_pattern_yaku = rules::evaluate_pattern_yaku_mask(&self.hand, &self.decomposition);
            }
        }
        self.current_wait = WaitShape::from_ordinal(self.remaining_placements.trailing_zeros() as i32)?;
        self.remaining_placements &= self.remaining_placements - 1;
        Ok(true)
    }

    fn candidate_yaku(&self, method: WinMethod, normal_yaku: u64, yakuman: u64) -> u64 {
        rules::evaluate_candidate_yaku_mask(&self.hand, &self.decomposition, method, self.current_wait, normal_yaku, yakuman, self.current_pattern_yaku)
    }

    fn candidate_fu(&self, method: WinMethod, tile: i32, bits: u64) -> i32 {
        if yb::has_yakuman(bits) {
            0
        } else {
            rules::calculate_fu(&self.hand, &self.decomposition, method, self.current_wait, tile, bits)
        }
    }

    fn ura_count(&self, conditions: &WinConditions) -> i32 {
        if self.hand.menzen && conditions.riichi_status() != RiichiState::None {
            self.hand.ura_dora_count
        } else {
            0
        }
    }

    fn probe(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        adding: bool,
        requested_methods: i32,
        conditions: &WinConditions,
    ) -> Res<i32> {
        if requested_methods == 0 || requested_methods & !BOTH != 0 {
            return Err("invalid requested method mask".into());
        }
        self.load(shape, fixed_hand, tile, adding, conditions, DoraRows::default())?;
        if self.hand.thirteen_orphans_complete || self.hand.seven_pairs_complete {
            return Ok(requested_methods);
        }
        if !self.hand.standard_pattern_may_exist {
            return Ok(0);
        }
        let structural_yakuman = rules::evaluate_hand_yakuman_mask(&self.hand);
        let (mut ron_yaku, mut ron_yakuman, mut tsumo_yaku, mut tsumo_yakuman) = (0u64, 0u64, 0u64, 0u64);
        if requested_methods & RON != 0 {
            ron_yakuman = structural_yakuman | rules::evaluate_context_yakuman_mask(WinMethod::Ron, conditions);
        }
        if requested_methods & TSUMO != 0 {
            tsumo_yakuman = structural_yakuman | rules::evaluate_context_yakuman_mask(WinMethod::Tsumo, conditions);
        }
        if (requested_methods & RON != 0 && ron_yakuman == 0) || (requested_methods & TSUMO != 0 && tsumo_yakuman == 0) {
            let common_yaku = rules::evaluate_hand_yaku_mask(&self.hand);
            if requested_methods & RON != 0 && ron_yakuman == 0 {
                ron_yaku = common_yaku | rules::evaluate_context_yaku_mask(self.hand.menzen, WinMethod::Ron, conditions);
            }
            if requested_methods & TSUMO != 0 && tsumo_yakuman == 0 {
                tsumo_yaku = common_yaku | rules::evaluate_context_yaku_mask(self.hand.menzen, WinMethod::Tsumo, conditions);
            }
        }
        let mut found = 0;
        self.bind(shape, tile, adding)?;
        while self.next_placement(tile)? {
            let remaining = requested_methods & !found;
            if remaining & RON != 0 && self.candidate_yaku(WinMethod::Ron, ron_yaku, ron_yakuman) != 0 {
                found |= RON;
            }
            if remaining & TSUMO != 0 && self.candidate_yaku(WinMethod::Tsumo, tsumo_yaku, tsumo_yakuman) != 0 {
                found |= TSUMO;
            }
            if found == requested_methods {
                return Ok(found);
            }
        }
        Ok(found)
    }

    /// Keeps the best candidate: yakuman beats normal; then base points, han, fu must be STRICTLY better than the
    /// stored one, so an equal candidate found later in cursor order never replaces the earlier one.
    fn consider(&mut self, best: &mut HandScoreBuffer, bits: u64, fu: i32, red_count: i32, ura_count: i32) -> Res<()> {
        if bits == 0 {
            return Ok(());
        }
        let hand = &self.hand;
        let multiplier = yb::yakuman_count(bits);
        let omote = if multiplier == 0 { hand.omote_dora_count } else { 0 };
        let aka = if multiplier == 0 { red_count } else { 0 };
        let ura = if multiplier == 0 { ura_count } else { 0 };
        let han = if multiplier == 0 { yb::han(bits, hand.menzen)? + omote + aka + ura } else { 0 };
        let normalized_fu = if multiplier == 0 { fu } else { 0 };
        let points = if multiplier > 0 { 8000 * multiplier } else { score_math::normal_base_points(han, normalized_fu)? };
        if best.available() {
            if (multiplier > 0) != best.is_yakuman() {
                if multiplier == 0 {
                    return Ok(());
                }
            } else if points < best.base_points()
                || points == best.base_points() && (han < best.han() || han == best.han() && normalized_fu <= best.fu())
            {
                #[cfg(feature = "diagnostics")]
                if (multiplier > 0) == best.is_yakuman() && points == best.base_points() && han == best.han() && normalized_fu == best.fu() {
                    self.equal_candidates += 1;
                    if bits != best.yaku_bits() {
                        self.equal_candidates_different_bits += 1;
                    }
                }
                return Ok(());
            }
        }
        best.accept(hand.menzen, bits, han, normalized_fu, omote, aka, ura, multiplier, points);
        Ok(())
    }

    fn load(
        &mut self,
        shape: &dyn HandShapeView,
        fixed_hand: &dyn HandView,
        tile: i32,
        adding: bool,
        conditions: &WinConditions,
        rows: DoraRows,
    ) -> Res<()> {
        if tile < 0 || tile >= NUM_TILE_TYPES as i32 {
            return Err("invalid winning tile".into());
        }
        if shape.meld_count() != fixed_hand.meld_count() || shape.meld_count() < 0 || shape.meld_count() > 4 {
            return Err("fixed meld count does not match shape".into());
        }
        let effective = shape.concealed_tile_count() + 3 * shape.meld_count();
        if effective != if adding { 13 } else { 14 } {
            return Err(format!("expected {} effective tiles", if adding { 13 } else { 14 }));
        }
        if !adding && shape.count(tile) == 0 {
            return Err("winning tile absent".into());
        }
        if adding && shape.count(tile) >= 4 {
            return Err("cannot add a fifth tile".into());
        }
        self.hand.load(shape, fixed_hand, if adding { tile } else { -1 }, *conditions, rows.dora, rows.count, rows.ura, rows.ura_known)
    }

    fn validate_aka_mask(&self, mask: i32, shape: &dyn HandShapeView, added_tile: i32) -> Res<()> {
        if mask & !7 != 0 || mask & self.hand.fixed_aka_mask != self.hand.fixed_aka_mask {
            return Err("invalid red tile mask".into());
        }
        let mut concealed_reds = mask & !self.hand.fixed_aka_mask;
        while concealed_reds != 0 {
            // A fixed meld's plain five must not be replaced by a virtual red five.
            let five = concealed_reds.trailing_zeros() as i32 * 9 + 4;
            if shape.count(five) + if added_tile == five { 1 } else { 0 } == 0 {
                return Err("red tile absent from concealed shape".into());
            }
            concealed_reds &= concealed_reds - 1;
        }
        Ok(())
    }

    fn bind(&mut self, shape: &dyn HandShapeView, tile: i32, adding: bool) -> Res<()> {
        self.remaining_placements = 0;
        if adding {
            self.cursor.bind_after_adding(shape, tile)?;
        } else {
            self.cursor.bind_completed(shape)?;
        }
        Ok(())
    }

    fn ensure_capacity(&mut self, size: usize) {
        if size <= self.hand_yaku.len() {
            return;
        }
        let capacity = size.max(self.hand_yaku.len() * 2);
        self.hand_yaku = vec![0; capacity];
        self.hand_yakuman = vec![0; capacity];
        self.red_counts = vec![0; capacity];
        self.ura_counts = vec![0; capacity];
    }
}

fn require_dora(packed: u64, count: i32) -> Res<()> {
    if count < 0 || count > dora::MAX_INDICATORS as i32 {
        return Err(format!("invalid dora count: {count}"));
    }
    for index in 0..count {
        if dora::packed_tile(packed, index)? >= NUM_TILE_TYPES as i32 {
            return Err(format!("invalid dora tile at {index}"));
        }
    }
    Ok(())
}

