// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of the engine pieces the observation record reads:
//!  * `EngineDecisionKind` (with `of`, the kind a recorded decision has);
//!  * `ActionEffect.projectCallInto`: the observer's hand after a chi or pon it may call (`createChi` / `createPon`);
//!  * `WinSettlementProjection`, with `WinSettlementCalculator` (`settleTsumoInto` / `settleRonInto`), `PaoRules`,
//!    `ScorePayments` and `ScoreRanking.byScoreThenSeat`: the public consequences of an immediate win.
//!
//! The projected hand is a copy of the slice-1 `Hand` (Java's `ProjectedHand` keeps the shape, red fives and melds,
//! which is what `PostCallDiscards` reads); the river timeline it also keeps is not read by the record.
//! riichienv-core's `score` module computes payments from han/fu but not Epsilon's projection (payment floor without
//! honba for ron, pao split, projected ranks), so these are ported.
use super::{win_conditions, Res, RIICHI_COST};
use crate::action::{Action, ActionType};
use crate::aka_tile_mask as aka;
use crate::hand::Hand;
use crate::shape::HandShapeView;
use crate::meld::{AkaSource, Meld, RelativeSource};
use crate::round::{GameState, TurnEvent, NUM_PLAYERS};
use crate::scoring::{yaku_bits, HandScoreBuffer, HandScoreEvaluator, ScoringYaku, WinMethod};
use crate::tile;

/// `EngineDecisionKind`, in Java's order (the ordinal is written into O).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionKind {
    Turn,
    Response,
    Chankan,
    PostCallDahai,
}

impl DecisionKind {
    pub fn name(self) -> &'static str {
        match self {
            DecisionKind::Turn => "TURN",
            DecisionKind::Response => "RESPONSE",
            DecisionKind::Chankan => "CHANKAN",
            DecisionKind::PostCallDahai => "POST_CALL_DAHAI",
        }
    }

    pub fn ordinal(self) -> i32 {
        self as i32
    }

    /// `EngineDecisionKind.of`: a response when another seat's discard or kan is answered, a post-call discard when
    /// the observer is to move after a call with only discards allowed, otherwise a turn.
    pub fn of(state: &GameState, observer: i32, legal: &[Action]) -> DecisionKind {
        match state.turn_event() {
            TurnEvent::Discard(d) if d.player != observer => return DecisionKind::Response,
            TurnEvent::Kan(k) if k.player != observer => return DecisionKind::Chankan,
            TurnEvent::None
                if state.current_player() == observer
                    && legal.iter().all(|a| a.action_type() == ActionType::Dahai) =>
            {
                return DecisionKind::PostCallDahai
            }
            _ => {}
        }
        DecisionKind::Turn
    }
}

/// `ActionEffect.projectCallInto`: `after` becomes `player`'s hand after `call` (chi or pon of the current discard);
/// returns the meld.
pub fn project_call_into(state: &GameState, player: i32, call: &Action, after: &mut Hand) -> Res<Meld> {
    *after = state.hand(player).clone();
    let discard = match state.turn_event() {
        TurnEvent::Discard(d) => d,
        _ => return Err("call action requires a discard event".into()),
    };
    let meld = match call.action_type() {
        ActionType::Chi => {
            let mut consumed_aka = false;
            let base = call.chi_sequence_base_tile_type()?;
            for t in base..=base + 2 {
                if t == discard.tile_type {
                    continue;
                }
                if after.has_aka_tile(t) && (call.uses_aka_tile_from_hand() || !after.has_non_aka_tile(t)) {
                    after.remove_aka(t)?;
                    consumed_aka = true;
                } else {
                    after.remove_non_aka(t)?;
                }
            }
            Meld::chi(base, discard.tile_type, AkaSource::for_call(discard.aka, consumed_aka)?)?
        }
        ActionType::Pon => {
            let t = discard.tile_type;
            let consumed_aka;
            if after.has_aka_tile(t) && (call.uses_aka_tile_from_hand() || !after.has_multiple_non_aka_tiles(t)) {
                after.remove_aka(t)?;
                after.remove_non_aka(t)?;
                consumed_aka = true;
            } else {
                after.remove_non_aka(t)?;
                after.remove_non_aka(t)?;
                consumed_aka = false;
            }
            let rel = RelativeSource::from_player_offset(state.relative_position(player, discard.player))?;
            Meld::pon(t, rel, AkaSource::for_call(discard.aka, consumed_aka)?)?
        }
        _ => return Err(format!("call projection requires CHI or PON: {call:?}")),
    };
    after.add_meld(meld, -1)?;
    Ok(meld)
}

// ---------------------------------------------------------------- ScorePayments
fn round_up_100(points: i32) -> i32 {
    ((points + 99) / 100) * 100
}
pub fn ron_points(base_points: i32, dealer: bool) -> i32 {
    round_up_100(base_points * if dealer { 6 } else { 4 })
}
pub fn tsumo_from_dealer(base_points: i32) -> i32 {
    round_up_100(base_points * 2)
}
pub fn tsumo_from_child(base_points: i32, winner_is_dealer: bool) -> i32 {
    round_up_100(base_points * if winner_is_dealer { 2 } else { 1 })
}

// ---------------------------------------------------------------- PaoRules
fn liable_offset_for(hand: &Hand, yakuman: ScoringYaku) -> Res<i32> {
    let required = if yakuman == ScoringYaku::Daisangen { 3 } else { 4 };
    let mut found = 0;
    for i in 0..hand.meld_count() {
        let meld = hand.meld(i)?;
        let t = meld.base_tile_type();
        let relevant = if yakuman == ScoringYaku::Daisangen { tile::is_dragon(t) } else { tile::is_wind(t) };
        if !relevant {
            continue;
        }
        found += 1;
        if found < required {
            continue;
        }
        return Ok(if meld.preserves_menzen() { -1 } else { meld.relative_source().player_offset() });
    }
    Ok(-1)
}

fn liable_offset(hand: &Hand, score: &HandScoreBuffer) -> Res<i32> {
    if score.has_yakuman(ScoringYaku::Daisangen) {
        let offset = liable_offset_for(hand, ScoringYaku::Daisangen)?;
        if offset >= 0 {
            return Ok(offset);
        }
    }
    if score.has_yakuman(ScoringYaku::Daisuushii) {
        return liable_offset_for(hand, ScoringYaku::Daisuushii);
    }
    Ok(-1)
}

/// `PaoRules.liableSeat`.
pub fn liable_seat(winner: i32, hand: &Hand, score: &HandScoreBuffer) -> Res<i32> {
    let offset = liable_offset(hand, score)?;
    Ok(if offset < 0 { -1 } else { (winner + offset) % NUM_PLAYERS })
}

// ---------------------------------------------------------------- WinSettlementCalculator
fn tsumo_delta(seat: i32, winner: i32, dealer: i32, dealer_payment: i32, child_payment: i32, liable: i32) -> i32 {
    let gain = if winner == dealer { child_payment * 3 } else { dealer_payment + child_payment * 2 };
    if seat == winner {
        return gain;
    }
    if liable >= 0 {
        return if seat == liable { -gain } else { 0 };
    }
    -(if winner == dealer {
        child_payment
    } else if seat == dealer {
        dealer_payment
    } else {
        child_payment
    })
}

fn ron_delta(seat: i32, winner: i32, discarder: i32, base_payment: i32, honba_payment: i32, liable: i32) -> i32 {
    let gain = base_payment + honba_payment;
    if seat == winner {
        return gain;
    }
    if liable < 0 || liable == discarder {
        return if seat == discarder { -gain } else { 0 };
    }
    let half = base_payment / 2;
    if seat == liable {
        return -half - honba_payment;
    }
    if seat == discarder {
        -half
    } else {
        0
    }
}

/// `WinSettlementCalculator.settleTsumoInto`.
pub fn settle_tsumo(winner: i32, dealer: i32, honba: i32, score: &HandScoreBuffer, hand: &Hand) -> Res<[i32; 4]> {
    let bonus = honba * 100;
    let dealer_win = winner == dealer;
    let dealer_payment = if dealer_win { 0 } else { tsumo_from_dealer(score.base_points()) + bonus };
    let child_payment = tsumo_from_child(score.base_points(), dealer_win) + bonus;
    let liable = liable_seat(winner, hand, score)?;
    Ok(std::array::from_fn(|s| tsumo_delta(s as i32, winner, dealer, dealer_payment, child_payment, liable)))
}

/// `WinSettlementCalculator.settleRonInto`.
pub fn settle_ron(
    winner: i32,
    discarder: i32,
    dealer: i32,
    honba: i32,
    score: &HandScoreBuffer,
    hand: &Hand,
) -> Res<[i32; 4]> {
    let base_payment = ron_points(score.base_points(), winner == dealer);
    let honba_payment = honba * 300;
    let liable = liable_seat(winner, hand, score)?;
    Ok(std::array::from_fn(|s| ron_delta(s as i32, winner, discarder, base_payment, honba_payment, liable)))
}

/// `ScoreRanking.byScoreThenSeat`: rank 0 is the highest score; ties go to the lower seat.
pub fn rank_by_score_then_seat(scores: &[i32; 4]) -> [i32; 4] {
    std::array::from_fn(|seat| {
        (0..4).filter(|&other| scores[other] > scores[seat] || scores[other] == scores[seat] && other < seat).count()
            as i32
    })
}

/// `WinSettlementProjection.SettlementAssumption`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SettlementAssumption {
    #[default]
    ExactTsumo,
    SoleRon,
}

/// `VisibleHandScoreBuffer`: the score without ura dora.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibleHandScore {
    pub yaku_bits: u64,
    pub visible_han: i32,
    pub fu: i32,
    pub base_points: i32,
}

impl VisibleHandScore {
    pub fn yakuman_multiplier(&self) -> i32 {
        yaku_bits::yakuman_count(self.yaku_bits)
    }
    pub fn available(&self) -> bool {
        self.yaku_bits != 0
    }
}

/// `WinSettlementProjection`: one ron or tsumo of the observer, as the public sees it (no ura dora; a ron's payment
/// floor has no honba and assumes a single winner, the projected scores include honba and the riichi sticks).
#[derive(Default)]
pub struct WinSettlementProjection {
    visible: VisibleHandScore,
    payment_floor: [i32; 4],
    projected_delta: [i32; 4],
    score: HandScoreBuffer,
    projected_scores: [i32; 4],
    projected_ranks: [i32; 4],
    score_gaps: [i32; 4],
    ura_eligible: bool,
    ura_indicator_count: i32,
    pao_applies: bool,
    liable_dealt_in: bool,
    settlement: SettlementAssumption,
}

impl WinSettlementProjection {
    pub fn visible_score(&self) -> &VisibleHandScore {
        &self.visible
    }
    pub fn payment_floor(&self, player: i32) -> i32 {
        self.payment_floor[player as usize]
    }
    pub fn projected_rank(&self, player: i32) -> i32 {
        self.projected_ranks[player as usize]
    }
    pub fn score_gap(&self, player: i32) -> i32 {
        self.score_gaps[player as usize]
    }
    pub fn ura_eligible(&self) -> bool {
        self.ura_eligible
    }
    pub fn ura_indicator_count(&self) -> i32 {
        self.ura_indicator_count
    }
    pub fn settlement_assumption(&self) -> SettlementAssumption {
        self.settlement
    }
    /// A ron from the seat that is liable for the yakuman anyway: v4.0 does not call that pao (`WinLegality.pao`).
    pub fn liable_dealt_in(&self) -> bool {
        self.liable_dealt_in
    }
    pub fn pao_applies(&self) -> bool {
        self.pao_applies
    }

    /// `load`: projects `action` (ron or tsumo) of `player`.
    pub fn load(&mut self, state: &GameState, player: i32, action: &Action, scores: &mut HandScoreEvaluator) -> Res<()> {
        let hand = state.hand(player);
        let dora_count = state.dora_state().indicator_count();
        match action.action_type() {
            ActionType::TsumoAgari => {
                let draw = state.turn_event().as_draw().ok_or("tsumo projection without a draw")?;
                let cond = win_conditions(state, player, &TurnEvent::Draw(draw))?;
                let ok = scores.score_completed(
                    hand,
                    draw.tile_type(),
                    WinMethod::Tsumo,
                    &cond,
                    Some(state.dora_state()),
                    false,
                    hand.owned_aka_mask(),
                    &mut self.score,
                )?;
                require_score(ok)?;
                self.payment_floor = settle_tsumo(player, state.dealer(), state.honba(), &self.score, hand)?;
                self.projected_delta = self.payment_floor;
                self.settlement = SettlementAssumption::ExactTsumo;
            }
            ActionType::RonAgari => {
                let source = state.turn_event().as_response_source().ok_or("ron projection without a source")?;
                let cond = win_conditions(state, player, &TurnEvent::from(source))?;
                let owned = aka::include_tile_if_aka(hand.owned_aka_mask(), source.tile_type(), source.is_aka_tile())?;
                let ok = scores.score_after_adding(
                    hand,
                    source.tile_type(),
                    WinMethod::Ron,
                    &cond,
                    Some(state.dora_state()),
                    false,
                    owned,
                    &mut self.score,
                )?;
                require_score(ok)?;
                let dealer = state.dealer();
                self.payment_floor = settle_ron(player, source.player(), dealer, 0, &self.score, hand)?;
                self.projected_delta = settle_ron(player, source.player(), dealer, state.honba(), &self.score, hand)?;
                self.settlement = SettlementAssumption::SoleRon;
            }
            _ => return Err("immediate win projection requires RON or TSUMO".into()),
        }
        for seat in 0..4 {
            self.projected_scores[seat] = state.score(seat as i32) + self.projected_delta[seat];
        }
        self.projected_scores[player as usize] += state.riichi_sticks() * RIICHI_COST;
        self.projected_ranks = rank_by_score_then_seat(&self.projected_scores);
        for seat in 0..4 {
            self.score_gaps[seat] = self.projected_scores[player as usize] - self.projected_scores[seat];
        }
        self.visible = VisibleHandScore {
            yaku_bits: self.score.yaku_bits(),
            visible_han: self.score.han(),
            fu: self.score.fu(),
            base_points: self.score.base_points(),
        };
        let liable = liable_seat(player, hand, &self.score)?;
        self.pao_applies = liable >= 0;
        self.liable_dealt_in = liable >= 0 && self.settlement == SettlementAssumption::SoleRon
            && state.turn_event().as_response_source().is_some_and(|s| s.player() == liable);
        self.ura_eligible = state.is_riichi(player);
        self.ura_indicator_count = dora_count;
        Ok(())
    }
}

fn require_score(available: bool) -> Res<()> {
    if available {
        Ok(())
    } else {
        Err("legal win action has no public yaku".into())
    }
}
