// SPDX-License-Identifier: GPL-3.0-or-later
//! `epsilon_rs`: Rust port of the Epsilon-Prism v760 input encoder (docs/rust-port-plan.md). Slice 1: core types
//! (`tile`, `action`, `meld`, `hand`) and `shape` (the `calculate/shape` package, on top of riichienv-core). Slice 2:
//! `dora` and `scoring` (the `calculate/scoring` package; see `scoring::evaluator` for what is ported and why). Slice 3:
//! `round` (observed round state from mjai), `engine` (legal moves in Epsilon's order) and `service` (the per-stream
//! stepping of `java/oracle/EpsilonService.java`). Slice 4:
//! `observe` (the observation record O the encoder reads, `prism/observe`). Slice 5: `input` (the tokenizer and the
//! raw view block, `prism/input`). Slice 6: `protocol` (the request / reply frames of the service) and the Python
//! bindings in `py` (feature `python`).
pub mod action;
pub mod aka_tile_mask;
pub mod batch;
pub mod dora;
pub mod engine;
pub mod hand;
pub mod input;
pub mod meld;
pub mod native;
pub mod observe;
pub mod protocol;
pub mod round;
pub mod scoring;
pub mod service;
pub mod shape;
pub mod tile;

#[cfg(feature = "python")]
mod py;
