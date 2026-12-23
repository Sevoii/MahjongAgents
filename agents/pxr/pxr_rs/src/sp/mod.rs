// SPDX-License-Identifier: MIT
//! yamawake's single-player hand-value DP (`run_sp`), vendored from yamawake-mahjong-arena v0.21.1
//! (`src/rust/eval/{dp,hash,score,shanten}.rs`, `feat/tiles.rs`; MIT, Copyright (c) 2026 Shintaro Minami, see
//! `LICENSE-yamawake`), so pxr's inputs need no yamawake at run time. Changes: paths (`crate::eval` -> `crate::sp`),
//! and the unit tests that need yamawake's other modules (suzume's test helpers, its yaku check) left out.
//! Re-exports what yamawake's `external::sp` exported.

pub mod dp;
pub mod feat;
pub mod hash;
pub mod score;
pub mod shanten;

pub use dp::{Akas, Candidate, Counts, Input, MAX_TURNS, RonModel, Solver};
pub use score::EvalCache;
