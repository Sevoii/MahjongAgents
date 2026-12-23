//! The policy's inputs computed in Rust from the seats' own views (`seats`: their mjai events and legal actions), as
//! one batch of arrays, and one action index per decision back (src/mjagents_pxr/play/seats.py).
//!
//! `kyoku` a kyoku's public events and what follows from them, `sched` the reader's event bookkeeping, `actions` the 121
//! action indices, `inputs` a decision's arrays (`points` the wait points), `batch` the arrays' layout in one buffer,
//! `engine` what the batch shares with upstream's self-play engine (not ported: the VecEnv plays the games).

pub mod actions;
pub mod batch;
pub mod engine;
pub mod inputs;
pub mod kyoku;
pub mod points;
pub mod poll;
pub mod sched;
pub mod seats;
