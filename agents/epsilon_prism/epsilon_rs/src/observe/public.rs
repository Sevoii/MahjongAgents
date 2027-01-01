// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/PublicObservation.java`: a borrowed view of a `GameState` from one seat. It hides other seats'
//! concealed tiles and their drawn tile (`turnEvent`), and lends the state to the engine's projections (a call's
//! resulting hand, a win's settlement). Java's `VisibleHand` / `VisibleDora` wrappers are plain accessors here: the
//! writer only asks the observer's own hand for concealed tiles, which Java enforces with `requireObserver`.
use crate::action::Action;
use crate::dora::DoraState;
use crate::engine::{project_call_into, WinSettlementProjection};
use crate::hand::Hand;
use crate::meld::Meld;
use crate::round::{Draw, GameState, PublicEventLog, TurnEvent};
use crate::scoring::HandScoreEvaluator;

type Res<T> = Result<T, String>;

#[derive(Clone, Copy)]
pub struct PublicObservation<'a> {
    state: &'a GameState,
    observer: i32,
    v4: bool,
}

impl<'a> PublicObservation<'a> {
    pub fn new(state: &'a GameState, observer: i32) -> Self {
        PublicObservation { state, observer, v4: false }
    }
    /// What Epsilon v4.0 sees: it counts every tile passed that completed the hand as furiten.
    pub fn v4(state: &'a GameState, observer: i32) -> Self {
        PublicObservation { state, observer, v4: true }
    }
    pub fn is_v4(&self) -> bool {
        self.v4
    }
    pub fn observer(&self) -> i32 {
        self.observer
    }
    pub fn state(&self) -> &'a GameState {
        self.state
    }
    pub fn current_player(&self) -> i32 {
        self.state.current_player()
    }
    pub fn round_index(&self) -> i32 {
        self.state.round_index()
    }
    pub fn dealer(&self) -> i32 {
        self.state.dealer()
    }
    pub fn honba(&self) -> i32 {
        self.state.honba()
    }
    pub fn riichi_sticks(&self) -> i32 {
        self.state.riichi_sticks()
    }
    pub fn score(&self, player: i32) -> i32 {
        self.state.score(player)
    }
    pub fn is_riichi(&self, player: i32) -> bool {
        self.state.is_riichi(player)
    }
    pub fn is_double_riichi(&self, player: i32) -> bool {
        self.state.is_double_riichi(player)
    }
    pub fn is_ippatsu(&self, player: i32) -> bool {
        self.state.is_ippatsu(player)
    }
    pub fn remaining_wall_tiles(&self) -> i32 {
        self.state.remaining_wall_tiles()
    }
    pub fn is_temporary_furiten(&self, player: i32) -> Res<bool> {
        self.require_observer(player)?;
        Ok(if self.v4 { self.state.missed_ron() } else { self.state.is_temporary_furiten(player) })
    }
    /// The observer's own hand (Java's `hand(observer)`; concealed reads of another seat throw there).
    pub fn own_hand(&self) -> &'a Hand {
        self.state.hand(self.observer)
    }
    pub fn events(&self) -> &'a PublicEventLog {
        self.state.events()
    }
    pub fn dora_state(&self) -> &'a DoraState {
        self.state.dora_state()
    }

    /// `turnEvent`: the last tile event, another seat's drawn tile hidden.
    pub fn turn_event(&self) -> TurnEvent {
        match self.state.turn_event() {
            TurnEvent::Draw(d) => TurnEvent::Draw(Draw {
                physical_tile_id: if d.player == self.observer { d.physical_tile_id } else { -1 },
                ..d
            }),
            other => other,
        }
    }

    /// `projectCall`: the observer's hand after `call` into `after`; returns the meld.
    pub fn project_call(&self, call: &Action, after: &mut Hand) -> Res<Meld> {
        project_call_into(self.state, self.observer, call, after)
    }

    /// `projectWin`.
    pub fn project_win(
        &self,
        win: &Action,
        scores: &mut HandScoreEvaluator,
        into: &mut WinSettlementProjection,
    ) -> Res<()> {
        into.load(self.state, self.observer, win, scores)
    }

    fn require_observer(&self, seat: i32) -> Res<()> {
        if seat != self.observer {
            return Err("Opponent concealed information is unavailable".into());
        }
        Ok(())
    }
}
