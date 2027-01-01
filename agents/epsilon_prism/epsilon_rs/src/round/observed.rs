// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `client/ObservedRoundState.java` and the reconstruction half of `engine/MahjongTransition.java`
//! (`reconstructDraw`, `reconstructDiscard`, `applyReconstructedMeld`, `recordKanAttempt`, `commitRiichiPayment`,
//! `revealReconstructedDora`): one seat's view of a round, updated event by event. Other seats' concealed tiles are
//! unknown; their draws carry physical id -1 and their discards / melds do not touch their (empty) concealed hands.
use super::game_state::GameState;
use super::turn_event::{Discard, Draw, DrawSource, KanAttempt, KanKind, TurnEvent};
use crate::action::{Action, ActionType};
use crate::engine::RonStatus;
use crate::meld::{Meld, MeldKind};

type Res<T> = Result<T, String>;

pub const RIICHI_COST: i32 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Continuation {
    Normal,
    CallDiscard,
    RinshanDraw,
}

/// `ObservedRoundState.MeldResult`.
#[derive(Clone, Copy, Debug)]
pub enum MeldResult {
    OpenCall(Meld),
    Daiminkan,
    Kan(KanAttempt),
}

#[derive(Clone, Debug)]
pub struct ObservedRoundState {
    self_seat: i32,
    state: GameState,
    continuation: Continuation,
    reach_discard_player: i32,
}

impl ObservedRoundState {
    pub fn new(self_seat: i32) -> Self {
        ObservedRoundState { self_seat, state: GameState::new(), continuation: Continuation::Normal, reach_discard_player: -1 }
    }
    pub fn state(&self) -> &GameState {
        &self.state
    }
    pub fn state_mut(&mut self) -> &mut GameState {
        &mut self.state
    }
    pub fn self_seat(&self) -> i32 {
        self.self_seat
    }
    pub fn continuation(&self) -> Continuation {
        self.continuation
    }
    pub fn reach_discard_player(&self) -> i32 {
        self.reach_discard_player
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_round(
        &mut self,
        round_index: i32,
        dealer: i32,
        honba: i32,
        kyotaku: i32,
        dora_indicator_tile_type: i32,
        self_physical_tile_ids: &[i32],
        scores: &[i32],
    ) -> Res<()> {
        self.state.start_round_for_reconstruction(round_index, dealer, honba, kyotaku);
        self.state.initialize_wall_for_reconstruction(&[dora_indicator_tile_type], 52)?;
        self.apply_scores(Some(scores));
        self.state.hand_mut(self.self_seat).reset_physical_tiles(self_physical_tile_ids)?;
        self.continuation = Continuation::Normal;
        self.reach_discard_player = -1;
        Ok(())
    }

    /// A draw; other seats' hidden draws pass -1.
    pub fn draw(&mut self, player: i32, physical_tile_id: i32) -> Res<Draw> {
        let rinshan = self.continuation == Continuation::RinshanDraw;
        if rinshan {
            self.state.clear_all_ippatsu();
        }
        self.continuation = Continuation::Normal;
        // MahjongTransition.reconstructDraw
        let mut dora_reveal_pending = false;
        if rinshan {
            match self.state.turn_event() {
                TurnEvent::Draw(begun) if begun.is_rinshan_draw() => dora_reveal_pending = begun.dora_reveal_pending,
                _ => self.state.consume_reconstruction_rinshan_draw(),
            }
        } else {
            self.state.consume_reconstruction_live_wall_draw();
        }
        if physical_tile_id >= 0 {
            self.state.hand_mut(player).add_physical_tile(physical_tile_id)?;
        }
        let source = if rinshan { DrawSource::Rinshan } else { DrawSource::Wall };
        let d = self.state.record_draw(player, physical_tile_id, source, dora_reveal_pending);
        self.state.set_current_player(player);
        Ok(d)
    }

    pub fn discard(&mut self, player: i32, tile_type: i32, aka: bool, tsumogiri: bool) -> Res<Discard> {
        let consume = player == self.self_seat;
        let riichi = self.reach_discard_player == player;
        let action = if riichi {
            Action::riichi_dahai_flags(tile_type, aka, tsumogiri)?
        } else {
            Action::dahai_flags(tile_type, aka, tsumogiri)?
        };
        let drew = self.continuation != Continuation::CallDiscard;
        let d = self.reconstruct_discard(player, action, drew, consume)?;
        self.continuation = Continuation::Normal;
        if riichi {
            self.reach_discard_player = -1;
        }
        Ok(d)
    }

    /// `MahjongTransition.reconstructDiscard`.
    fn reconstruct_discard(&mut self, player: i32, action: Action, drew_this_turn: bool, concealed_hand_known: bool) -> Res<Discard> {
        let st = &mut self.state;
        let riichi = action.action_type() == ActionType::RiichiDahai;
        let double_riichi = riichi && st.is_first_draw(player) && !st.is_first_turn_call_occurred();
        let mut discarded_red = action.uses_aka_tile_from_hand();
        if concealed_hand_known {
            discarded_red = remove_discarded_tile(st, player, action.tile_type(), action.uses_aka_tile_from_hand())?;
        }
        let turn = st.turn_number();
        let seq = st.total_river_dahai_count();
        if player == self.self_seat {
            st.close_turn(st.is_riichi(player));
        }
        let d = st.commit_discard(player, action.tile_type(), turn, riichi, discarded_red, action.is_tsumogiri(), seq)?;
        if riichi {
            st.set_riichi(player, true);
            st.set_double_riichi(player, double_riichi);
            st.set_ippatsu(player, true);
        } else {
            st.set_ippatsu(player, false);
        }
        if drew_this_turn {
            st.record_normal_dahai();
        }
        st.set_current_player(player);
        Ok(d)
    }

    pub fn meld(&mut self, player: i32, meld: Meld, consumed_physical_tile_ids: &[i32]) -> Res<MeldResult> {
        // MahjongTransition.applyReconstructedMeld
        let known = player == self.self_seat;
        {
            let st = &mut self.state;
            if known {
                for &id in consumed_physical_tile_ids {
                    st.hand_mut(player).remove_physical_tile(id)?;
                }
            }
            let after = st.river(player).size();
            if meld.kind() == MeldKind::Kakan {
                let pon = st.hand(player).require_pon(meld.base_tile_type())?;
                st.replace_pon_with_kakan(player, pon, meld, after)?;
            } else {
                st.add_meld(player, meld, after)?;
            }
            st.set_current_player(player);
            if meld.is_called_from_discard() {
                st.clear_turn_event();
                st.clear_all_ippatsu();
            }
        }
        Ok(match meld.kind() {
            MeldKind::Chi | MeldKind::Pon => {
                self.continuation = Continuation::CallDiscard;
                MeldResult::OpenCall(meld)
            }
            MeldKind::Daiminkan => {
                self.continuation = Continuation::RinshanDraw;
                MeldResult::Daiminkan
            }
            MeldKind::Ankan => {
                let k = self.state.record_kan_attempt(player, meld.base_tile_type(), false, KanKind::Ankan);
                self.state.clear_all_ippatsu();
                self.continuation = Continuation::RinshanDraw;
                MeldResult::Kan(k)
            }
            MeldKind::Kakan => {
                let k = self.state.record_kan_attempt(player, meld.base_tile_type(), meld.added_tile_is_aka(), KanKind::Kakan);
                self.continuation = Continuation::RinshanDraw;
                MeldResult::Kan(k)
            }
        })
    }

    pub fn reach_declared(&mut self, player: i32) {
        self.reach_discard_player = player;
    }

    /// Riichi accepted: flag, 1000-point payment and stick, then the score snapshot if the event carries one.
    pub fn reach_accepted(&mut self, player: i32, scores: Option<&[i32]>) {
        self.state.set_riichi(player, true);
        self.state.add_score(player, -RIICHI_COST);
        let k = self.state.riichi_sticks();
        self.state.set_kyotaku_count(k + 1);
        self.apply_scores(scores);
    }

    pub fn reveal_dora(&mut self, indicator_tile_type: i32) -> Res<()> {
        self.state.reveal_dora_indicator(indicator_tile_type, false)
    }

    pub fn apply_scores(&mut self, scores: Option<&[i32]>) {
        if let Some(s) = scores {
            for (p, &v) in s.iter().enumerate() {
                self.state.set_score(p as i32, v);
            }
        }
    }

    /// A yaku-less winning shape passed over: same-turn furiten whether or not a response was asked.
    pub fn observe_response(&mut self, status: RonStatus) {
        if status.creates_immediate_furiten() {
            self.state.enter_temporary_furiten(self.self_seat);
        }
    }

    /// A legal ron the player did not take.
    pub fn complete_response(&mut self, status: RonStatus, can_ron: bool, selected: Action) {
        if status.creates_furiten_when_declined() && can_ron && selected.action_type() != ActionType::RonAgari {
            self.state.enter_temporary_furiten(self.self_seat);
        }
    }
}

/// `ActionEffect.removeDiscardedTile`: returns whether the red copy left the hand.
fn remove_discarded_tile(st: &mut GameState, player: i32, tile_type: i32, uses_aka: bool) -> Res<bool> {
    let hand = st.hand_mut(player);
    if hand.has_aka_tile(tile_type) && (uses_aka || !hand.has_non_aka_tile(tile_type)) {
        hand.remove_aka(tile_type)?;
        return Ok(true);
    }
    hand.remove_non_aka(tile_type)?;
    Ok(false)
}
