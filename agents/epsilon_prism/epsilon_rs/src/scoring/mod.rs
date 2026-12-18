// SPDX-License-Identifier: GPL-3.0-or-later
//! `calculate/scoring`: yaku, fu and score of a winning hand (see each submodule for the Java file it ports).
pub mod buffers;
pub mod evaluator;
pub(crate) mod facts;
pub(crate) mod rules;
pub mod score_math;
pub mod wait_shape;
pub mod win_conditions;
pub mod yaku;

pub use buffers::{HandScore, HandScoreBatchBuffer, HandScoreBuffer};
pub use evaluator::{HandScoreEvaluator, BOTH, RON, TSUMO};
pub use wait_shape::WaitShape;
pub use win_conditions::{RiichiState, WinConditions, WinMethod, WinSource};
pub use yaku::{yaku_bits, ScoringYaku};
