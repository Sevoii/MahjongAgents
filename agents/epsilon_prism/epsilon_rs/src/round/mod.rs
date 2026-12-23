// SPDX-License-Identifier: GPL-3.0-or-later
//! Round state as one seat observes it (slice 3): `core/GameState` and its parts, the reconstruction half of
//! `engine/MahjongTransition`, `client/ObservedRoundState` and `client/riichi/MjaiRoundState`.
pub mod event;
pub mod event_log;
pub mod game_state;
pub mod mjai;
pub mod observed;
pub mod turn_event;

pub use event_log::{PublicEventLog, River, RoundPublicStateIndex};
pub use game_state::{GameState, NUM_PLAYERS};
pub use mjai::MjaiRoundState;
pub use observed::{Continuation, MeldResult, ObservedRoundState};
pub use turn_event::{Discard, Draw, DrawSource, KanAttempt, KanKind, ResponseSource, TurnEvent};
