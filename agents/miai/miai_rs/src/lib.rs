// SPDX-License-Identifier: MIT
//! `miai_rs`: native port of parts of Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License,
//! Copyright (c) 2026 nanomena). See `THIRD_PARTY_NOTICES.md` in the package root for the license text.
//! The port is 4-player only.
//!
//! * [`dp_distance`]: yaku-aware hand-distance DPs and wait masks (port of `riichi/dp_distance.cpp`).
//! * [`event`]: MJAI events and tile names.
//! * [`state`]: per-seat table state and event application (port of `table_state.hpp` and `mjai_session.cpp`).
//! * [`projection`]: frame cells, legal mask, yaku check (port of `projection.cpp`).
//! * [`session`]: `MikiriEncoder` (frames, decision gating, pending riichi, policy id -> MJAI action).
//! * [`seats`]: every seat of a batched VecEnv, from poll arrays to frames and engine moves.
//! * `py` (feature `python`): the Python module `miai_rs`.

pub mod dp_distance;
pub mod event;
pub mod projection;
pub mod seats;
pub mod session;
pub mod state;

#[cfg(feature = "python")]
mod py;
