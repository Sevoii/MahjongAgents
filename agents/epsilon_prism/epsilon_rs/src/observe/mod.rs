// SPDX-License-Identifier: GPL-3.0-or-later
//! Slice 4 of the Rust port: the observation record O of `prism/observe` (`ObservationSchema`, `ObservationWriter`,
//! `EventRecords`, `Observation`, `ObservationArena`), the bit-field codec it is packed with (`prism/codec/BitLayout`)
//! and the seat view it is written from (`core/PublicObservation`).
//!
//! O is the encoder's input: the Tokenizer (slice 5) reads it back through [`Observation`]. The words must match
//! Java's bit for bit; `tests/service_diff.rs` compares every decision's record with the Java oracle's.
pub mod codec;
pub mod event_records;
pub mod public;
pub mod reader;
pub mod schema;
pub mod writer;

pub use event_records::EventRecords;
pub use public::PublicObservation;
pub use reader::{twins, EventRecord, Observation};
pub use writer::{ObservationArena, ObservationWriter};
