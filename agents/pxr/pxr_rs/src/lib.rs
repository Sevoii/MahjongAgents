//! Rust extension of pxr-mahjong: mahjong rules (`rules`), the analytic features of a decision (`analytic`), yamawake's DP (`sp`),
//! the policy's inputs from the seats' views (`play`) and their Python bindings (`py`: the module with feature
//! "extension-module"; the batch buffer's helpers with feature "py").

// Without the bindings nothing calls into the crate.
#![cfg_attr(not(feature = "extension-module"), allow(dead_code, unused_imports))]

pub(crate) mod analytic;
pub mod sp;
pub mod play;
pub mod rules;

/// The crate's riichienv-core (the repository's fork), for extensions: one version of the rules.
pub use riichienv_core;

#[cfg(feature = "py")]
pub mod py;
