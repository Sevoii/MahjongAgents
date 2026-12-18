// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of the legal-move part of `engine/`: `ActionGenerator`, `TurnActionGenerator`, `ResponseActionGenerator`,
//! `WinLegality`, `PossibleDrawsLookup`, `PostCallDiscards` and `PostCallDahaiRestriction`.
//!
//! The order of the generated list is the network's output-column order, so every loop keeps Java's order (tile types
//! ascending by mask bit, red variant before plain, tsumogiri last, then kyushu; responses: ron, pon, daiminkan, chi
//! low/middle/high, pass). riichienv-core's `legal_actions.rs` works on a full-information simulator state and has its
//! own action set and order, so it cannot supply this list.
//!
//! Winning hands are scored with the slice-2 evaluator exactly as Java does (`scoreCompleted` / `scoreAfterAdding` for
//! the generated list, `probeAfterAdding` for the observe-only ron probe), so a no-yaku shape is told apart the same
//! way.
use crate::action::Action;
use crate::aka_tile_mask as aka;
use crate::hand::{Hand, HandView};
use crate::meld::{Meld, MeldKind};
use crate::round::{Draw, GameState, KanKind, ResponseSource, TurnEvent};
use crate::scoring::{HandScoreBuffer, HandScoreEvaluator, RiichiState, WinConditions, WinMethod, WinSource, RON};
use crate::shape::{HandShapeAnalyzer, HandShapeView};
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};

pub mod projection;
pub use projection::{
    project_call_into, DecisionKind, SettlementAssumption, VisibleHandScore, WinSettlementProjection,
};

type Res<T> = Result<T, String>;

pub const MAX_ACTIONS: usize = 32;
pub const RIICHI_COST: i32 = 1000;

/// `WinLegality.RonStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RonStatus {
    Unavailable,
    Furiten,
    NoYaku,
    Available,
}

impl RonStatus {
    pub fn name(self) -> &'static str {
        match self {
            RonStatus::Unavailable => "UNAVAILABLE",
            RonStatus::Furiten => "FURITEN",
            RonStatus::NoYaku => "NO_YAKU",
            RonStatus::Available => "AVAILABLE",
        }
    }
    pub fn can_ron(self) -> bool {
        self == RonStatus::Available
    }
    pub fn creates_immediate_furiten(self) -> bool {
        self == RonStatus::NoYaku
    }
    pub fn creates_furiten_when_declined(self) -> bool {
        self == RonStatus::Available
    }
}

/// `EngineActionBuffer.add`: at most 32 actions.
fn push(actions: &mut Vec<Action>, a: Action) -> Res<()> {
    if actions.len() == MAX_ACTIONS {
        return Err(format!("legal action capacity exceeded: {MAX_ACTIONS}"));
    }
    actions.push(a);
    Ok(())
}

fn bits(mask: u64) -> impl Iterator<Item = i32> {
    let mut m = mask;
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let t = m.trailing_zeros() as i32;
        m &= m - 1;
        Some(t)
    })
}

/// `WinConditions.fromGameState`.
pub fn win_conditions(state: &GameState, player: i32, event: &TurnEvent) -> Res<WinConditions> {
    let riichi = if state.is_double_riichi(player) {
        RiichiState::DoubleRiichi
    } else if state.is_riichi(player) {
        RiichiState::Riichi
    } else {
        RiichiState::None
    };
    WinConditions::new(
        state.jikaze(player),
        state.bakaze(),
        riichi,
        state.is_ippatsu(player),
        win_source(event, state.is_wall_exhausted()),
        state.is_first_draw(player) && !state.is_first_turn_call_occurred(),
    )
}

/// `WinSource.from`.
pub fn win_source(event: &TurnEvent, wall_exhausted: bool) -> WinSource {
    match event {
        TurnEvent::Draw(d) if d.is_rinshan_draw() => WinSource::Rinshan,
        TurnEvent::Kan(k) if k.kind == KanKind::Kakan => WinSource::Chankan,
        _ if wall_exhausted => WinSource::LastTile,
        _ => WinSource::Normal,
    }
}

/// `PossibleDrawsLookup.possibleDraws`: tile types the player could still draw (not four held between hand and melds).
pub fn possible_draws(shape: &dyn HandShapeView, hand: &dyn HandView) -> Res<u64> {
    let mut possible: u64 = (1u64 << NUM_TILE_TYPES) - 1;
    for t in bits(shape.concealed_pair_tile_type_mask()) {
        if shape.count(t) >= TILES_PER_TYPE as i32 {
            possible &= !(1u64 << t);
        }
    }
    let mut fixed = 0u64;
    for i in 0..hand.meld_count() {
        fixed |= hand.meld(i)?.tile_type_mask();
    }
    for t in bits(fixed) {
        let bit = 1u64 << t;
        let mut owned = shape.count(t);
        for i in 0..hand.meld_count() {
            let m = hand.meld(i)?;
            if m.tile_type_mask() & bit != 0 {
                owned += if m.kind() == MeldKind::Chi { 1 } else { m.size() };
            }
        }
        if owned >= TILES_PER_TYPE as i32 {
            possible &= !bit;
        }
    }
    Ok(possible)
}

/// `PostCallDahaiRestriction`: tile types that may not be discarded right after a chi / pon (kuikae).
pub mod restriction {
    use super::*;

    pub fn after(call: &Meld) -> Res<u64> {
        match call.kind() {
            MeldKind::Chi => after_chi(call.base_tile_type(), call.called_tile_type()),
            MeldKind::Pon => after_pon(call.called_tile_type()),
            _ => Err(format!("post-call discards require CHI or PON: {call}")),
        }
    }
    pub fn after_pon(called: i32) -> Res<u64> {
        tile::require_valid_type(called, "calledTile")?;
        Ok(1u64 << called)
    }
    pub fn after_chi(base: i32, called: i32) -> Res<u64> {
        if !(tile::M1..tile::TON).contains(&base) || tile::number_of(base) > 6 || called < base || called > base + 2 {
            return Err(format!("invalid chi sequence/called tile: {base}/{called}"));
        }
        let mut mask = 1u64 << called;
        let suit_base = tile::suit_of(called) * 9;
        let high = base + 2;
        if called == base {
            let suji = high + 1;
            if suji < suit_base + 9 {
                mask |= 1u64 << suji;
            }
        } else if called == high {
            let suji = base - 1;
            if suji >= suit_base {
                mask |= 1u64 << suji;
            }
        }
        Ok(mask)
    }
}

/// `PostCallDiscards.generateInto`: the discards allowed right after `call` (the hand already holds the meld).
pub fn post_call_discards(after_call: &Hand, call: &Meld, out: &mut Vec<Action>) -> Res<usize> {
    out.clear();
    let discardable = after_call.concealed_tile_type_mask() & !restriction::after(call)?;
    for t in bits(discardable) {
        if !after_call.has_aka_tile(t) {
            push(out, Action::dahai_flags(t, false, false)?)?;
            continue;
        }
        push(out, Action::dahai_flags(t, true, false)?)?;
        if after_call.has_non_aka_tile(t) {
            push(out, Action::dahai_flags(t, false, false)?)?;
        }
    }
    Ok(out.len())
}

/// `ActionGenerator`: owns the scoring and shape scratch; reused across decisions.
#[derive(Default)]
pub struct ActionGenerator {
    scores: HandScoreEvaluator,
    shape: HandShapeAnalyzer,
    immediate_win: HandScoreBuffer,
}

impl ActionGenerator {
    pub fn new() -> Self {
        Self::default()
    }

    /// The score written by the last generate call when a win was legal (`EngineDecisionPoint.immediateWinResult`).
    pub fn immediate_win_result(&self) -> &HandScoreBuffer {
        &self.immediate_win
    }

    // ------------------------------------------------------------ turn (TurnActionGenerator)
    pub fn generate_turn_actions_into(&mut self, actions: &mut Vec<Action>, state: &GameState, player: i32, draw: &Draw) -> Res<()> {
        actions.clear();
        let hand = state.hand(player);
        let can_tsumo = self.evaluate_tsumo(state, player, draw)?;
        if can_tsumo {
            push(actions, Action::tsumo_agari())?;
        }
        if state.is_riichi(player) {
            return self.add_riichi_actions(actions, state, hand, draw);
        }
        if state.can_kan() {
            add_kan_actions(actions, hand)?;
        }
        if hand.is_menzen() && state.score(player) >= RIICHI_COST && state.remaining_wall_tiles() >= 4 {
            self.add_riichi_declaration_actions(actions, hand, draw)?;
        }
        add_dahai_actions(actions, hand, draw)?;
        add_kyushu_kyuhai(actions, state, player, hand)
    }

    /// `generateRiichiDahaiActionsInto`: the riichi discards of a hand the server allows to declare.
    pub fn generate_riichi_dahai_actions_into(&mut self, actions: &mut Vec<Action>, hand: &Hand, draw: &Draw) -> Res<()> {
        actions.clear();
        self.add_riichi_declaration_actions(actions, hand, draw)
    }

    fn add_riichi_actions(&mut self, actions: &mut Vec<Action>, state: &GameState, hand: &Hand, draw: &Draw) -> Res<()> {
        let drawn = draw.tile_type();
        if drawn >= 0
            && hand.count(drawn) == TILES_PER_TYPE as i32
            && state.can_kan()
            && self.can_riichi_ankan_preserve_wait(hand, drawn)?
        {
            push(actions, Action::ankan(drawn)?)?;
        }
        if drawn >= 0 {
            push(actions, Action::dahai_flags(drawn, draw.is_aka_tile(), true)?)?;
        }
        Ok(())
    }

    fn can_riichi_ankan_preserve_wait(&mut self, hand: &Hand, kan_tile: i32) -> Res<bool> {
        let m = hand.meld_count();
        let before = self.shape.agari_tile_type_mask_after_removing(hand, kan_tile, 1, m)?;
        let after = self.shape.agari_tile_type_mask_after_removing(hand, kan_tile, TILES_PER_TYPE as i32, m + 1)?;
        Ok(before == after)
    }

    fn add_riichi_declaration_actions(&mut self, actions: &mut Vec<Action>, hand: &Hand, draw: &Draw) -> Res<()> {
        let (drawn, drawn_aka) = (draw.tile_type(), draw.is_aka_tile());
        for t in bits(hand.concealed_tile_type_mask()) {
            if self.shape.calculate_minimum_after_removing(hand, t)? == 0 {
                add_dahai_variants(actions, hand, t, drawn, drawn_aka, true)?;
            }
        }
        Ok(())
    }

    /// `WinLegality.evaluateTsumoInto`.
    fn evaluate_tsumo(&mut self, state: &GameState, player: i32, draw: &Draw) -> Res<bool> {
        self.immediate_win.clear();
        let hand = state.hand(player);
        if self.shape.calculate_minimum(hand)? != -1 {
            return Ok(false);
        }
        let cond = win_conditions(state, player, &TurnEvent::Draw(*draw))?;
        self.scores.score_completed(
            hand,
            draw.tile_type(),
            WinMethod::Tsumo,
            &cond,
            Some(state.dora_state()),
            state.is_riichi(player),
            hand.owned_aka_mask(),
            &mut self.immediate_win,
        )
    }

    // ------------------------------------------------------------ responses (ResponseActionGenerator)
    pub fn generate_response_actions_into(
        &mut self,
        actions: &mut Vec<Action>,
        state: &GameState,
        player: i32,
        source: &ResponseSource,
    ) -> Res<RonStatus> {
        actions.clear();
        let ron = self.evaluate_ron(state, player, source)?;
        if ron.can_ron() {
            push(actions, Action::ron_agari())?;
        }
        let discard = match source {
            ResponseSource::Kan(_) => {
                add_pass_when_choice_exists(actions)?;
                return Ok(ron);
            }
            ResponseSource::Discard(d) => d,
        };
        if state.is_riichi(player) || state.remaining_wall_tiles() <= 0 {
            add_pass_when_choice_exists(actions)?;
            return Ok(ron);
        }
        let hand = state.hand(player);
        let t = discard.tile_type;
        let concealed = hand.concealed_tile_count();
        let matching = hand.count(t);
        if matching >= 2 && concealed >= 3 && (hand.concealed_tile_type_mask() & !(1u64 << t)) != 0 {
            if !hand.has_aka_tile(t) {
                push(actions, Action::pon(t, false)?)?;
            } else {
                push(actions, Action::pon(t, true)?)?;
                if hand.has_multiple_non_aka_tiles(t) {
                    push(actions, Action::pon(t, false)?)?;
                }
            }
        }
        if matching >= 3 && state.can_kan() {
            push(actions, Action::daiminkan(t)?)?;
        }
        if state.relative_position(player, discard.player) == 3 && tile::is_number_tile(t) && concealed >= 3 {
            add_chi_patterns(actions, hand, t)?;
        }
        add_pass_when_choice_exists(actions)?;
        Ok(ron)
    }

    /// `ActionGenerator.ronStatus`: the probe used where no action list is needed (yaku existence only).
    pub fn ron_status(&mut self, state: &GameState, player: i32, source: &ResponseSource) -> Res<RonStatus> {
        let pre = self.ron_precondition(state, player, source)?;
        if pre != RonStatus::Available {
            return Ok(pre);
        }
        let cond = win_conditions(state, player, &TurnEvent::from(*source))?;
        let has_yaku = self.scores.probe_after_adding(state.hand(player), source.tile_type(), RON, &cond)? != 0;
        Ok(if has_yaku { RonStatus::Available } else { RonStatus::NoYaku })
    }

    /// `WinLegality.evaluateRonInto`.
    fn evaluate_ron(&mut self, state: &GameState, player: i32, source: &ResponseSource) -> Res<RonStatus> {
        self.immediate_win.clear();
        let pre = self.ron_precondition(state, player, source)?;
        if pre != RonStatus::Available {
            return Ok(pre);
        }
        let hand = state.hand(player);
        let cond = win_conditions(state, player, &TurnEvent::from(*source))?;
        let owned = aka::include_tile_if_aka(hand.owned_aka_mask(), source.tile_type(), source.is_aka_tile())?;
        let has_yaku = self.scores.score_after_adding(
            hand,
            source.tile_type(),
            WinMethod::Ron,
            &cond,
            Some(state.dora_state()),
            state.is_riichi(player),
            owned,
            &mut self.immediate_win,
        )?;
        Ok(if has_yaku { RonStatus::Available } else { RonStatus::NoYaku })
    }

    /// `WinLegality.ronPrecondition` (order of the checks decides the reason).
    fn ron_precondition(&mut self, state: &GameState, player: i32, source: &ResponseSource) -> Res<RonStatus> {
        if let ResponseSource::Kan(k) = source {
            if k.kind == KanKind::Ankan {
                return Ok(RonStatus::Unavailable);
            }
        }
        if state.is_temporary_furiten(player) {
            return Ok(RonStatus::Furiten);
        }
        let hand = state.hand(player);
        let winning = source.tile_type();
        let possible = possible_draws(hand, hand)?;
        if possible & (1u64 << winning) == 0 || self.shape.calculate_after_adding(hand, winning)? != -1 {
            return Ok(RonStatus::Unavailable);
        }
        let discarded_waits = self.shape.agari_tile_type_mask(hand)? & possible & state.public_state().river_tile_type_mask(player);
        Ok(if discarded_waits != 0 { RonStatus::Furiten } else { RonStatus::Available })
    }
}

fn add_kan_actions(actions: &mut Vec<Action>, hand: &Hand) -> Res<()> {
    for t in bits(hand.concealed_tile_type_mask()) {
        if hand.count(t) == TILES_PER_TYPE as i32 {
            push(actions, Action::ankan(t)?)?;
        }
    }
    for i in 0..hand.meld_count() {
        let m = hand.meld(i)?;
        if m.kind() == MeldKind::Pon && hand.count(m.base_tile_type()) > 0 {
            push(actions, Action::kakan(m.base_tile_type())?)?;
        }
    }
    Ok(())
}

fn add_kyushu_kyuhai(actions: &mut Vec<Action>, state: &GameState, player: i32, hand: &Hand) -> Res<()> {
    if !state.is_first_draw(player) || hand.meld_count() != 0 || state.is_first_turn_call_occurred() {
        return Ok(());
    }
    if (hand.concealed_tile_type_mask() & tile::TERMINAL_OR_HONOR_TYPE_MASK).count_ones() >= 9 {
        push(actions, Action::kyushu_kyuhai())?;
    }
    Ok(())
}

fn add_dahai_actions(actions: &mut Vec<Action>, hand: &Hand, draw: &Draw) -> Res<()> {
    let (drawn, drawn_aka) = (draw.tile_type(), draw.is_aka_tile());
    for t in bits(hand.concealed_tile_type_mask()) {
        add_dahai_variants(actions, hand, t, drawn, drawn_aka, false)?;
    }
    Ok(())
}

fn add_dahai_variants(actions: &mut Vec<Action>, hand: &Hand, t: i32, drawn: i32, drawn_aka: bool, riichi: bool) -> Res<()> {
    let is_drawn = t == drawn;
    let can_aka = hand.has_aka_tile(t) && (!is_drawn || !drawn_aka);
    let can_plain = hand.has_non_aka_tile(t) && (!is_drawn || drawn_aka || hand.has_multiple_non_aka_tiles(t));
    let make = |aka: bool, tsumogiri: bool| {
        if riichi {
            Action::riichi_dahai_flags(t, aka, tsumogiri)
        } else {
            Action::dahai_flags(t, aka, tsumogiri)
        }
    };
    if can_aka {
        push(actions, make(true, false)?)?;
    }
    if can_plain {
        push(actions, make(false, false)?)?;
    }
    if is_drawn {
        push(actions, make(drawn_aka, true)?)?;
    }
    Ok(())
}

fn add_pass_when_choice_exists(actions: &mut Vec<Action>) -> Res<()> {
    if !actions.is_empty() {
        push(actions, Action::pass())?;
    }
    Ok(())
}

fn add_chi_patterns(actions: &mut Vec<Action>, hand: &Hand, discarded: i32) -> Res<()> {
    let n = tile::number_of(discarded);
    let base = tile::suit_of(discarded) * 9;
    if n >= 2 && hand.count(base + n - 2) > 0 && hand.count(base + n - 1) > 0 {
        add_chi_pattern(actions, hand, base + n - 2, discarded)?;
    }
    if (1..=7).contains(&n) && hand.count(base + n - 1) > 0 && hand.count(base + n + 1) > 0 {
        add_chi_pattern(actions, hand, base + n - 1, discarded)?;
    }
    if n <= 6 && hand.count(base + n + 1) > 0 && hand.count(base + n + 2) > 0 {
        add_chi_pattern(actions, hand, discarded, discarded)?;
    }
    Ok(())
}

fn add_chi_pattern(actions: &mut Vec<Action>, hand: &Hand, seq_base: i32, called: i32) -> Res<()> {
    let forbidden = restriction::after_chi(seq_base, called)?;
    // hasDiscardAfterChi
    let mut remaining = hand.concealed_tile_type_mask();
    for off in 0..3 {
        let c = seq_base + off;
        if c != called && hand.count(c) == 1 {
            remaining &= !(1u64 << c);
        }
    }
    if remaining & !forbidden == 0 {
        return Ok(());
    }
    // addChiActions
    let (mut can_aka, mut must_aka) = (false, false);
    for off in 0..3 {
        let t = seq_base + off;
        if t != called && hand.has_aka_tile(t) {
            can_aka = true;
            if !hand.has_non_aka_tile(t) {
                must_aka = true;
            }
        }
    }
    if !can_aka {
        return push(actions, Action::chi_sequence(seq_base, called, false)?);
    }
    push(actions, Action::chi_sequence(seq_base, called, true)?)?;
    if !must_aka {
        push(actions, Action::chi_sequence(seq_base, called, false)?)?;
    }
    Ok(())
}
