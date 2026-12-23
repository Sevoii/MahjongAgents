<!-- SPDX-License-Identifier: MIT -->
# Third-party notices

## pxr-mahjong (Shintaro Minami), MIT

`src/mjagents_pxr/` (except `vecenv.py`, `__init__.py` and `paths.py`, which are ours or rewritten) and `pxr_rs/src/`
(except `sp/`) are pxr-mahjong 1.0.1 (https://github.com/ShintaroMinami/pxr-mahjong, commit `87a59b0`), with these
changes: the package renamed (`pxr_mahjong` -> `mjagents_pxr`, the extension `pxr_mahjong.pxr_rs` -> `pxr_rs`); the
arena, the command-line tools, the yamawake plugin, `api.py`, `play/spec.py`, `play/external.py` and `game/replay.py`
left out; `model/config.py` reads only a given file; the self-play engine (`play/{game,setup,plug,outside}.rs`, `py/play.rs`, `Engine`)
left out; the Rust crate on the workspace's pyo3 0.29, the repository's riichienv fork and the vendored DP below
instead of the `yamawake` crate; the CUDA kernels' build exports
their entry points on Windows (`accel/build.py`). Its MIT notice is `LICENSE` (with ours).

The weights are not part of this repository: CC BY-NC 4.0 (`weights/README.md`).

## yamawake-mahjong-arena (Shintaro Minami), MIT

`pxr_rs/src/sp/` is yamawake v0.21.1's single-player hand-value DP (`src/rust/eval/{dp,hash,score,shanten}.rs`,
`feat/tiles.rs`; https://github.com/ShintaroMinami/yamawake-mahjong-arena), which pxr's inputs call; its MIT notice is
`pxr_rs/src/sp/LICENSE-yamawake`. Changes: module paths, and the unit tests that need other yamawake modules left out.
yamawake credits the method (no code included): tomohxx's *Mahjong Algorithm* book, ch. 6, with nekobean's
mahjong-cpp (GPL-3.0) consulted for understanding and some details following libriichi (AGPL-3.0); yamawake states
that it contains no code from any of them.

## yamawake's riichienv-core patch: not taken

yamawake runs on its own patched riichienv-core 0.4.8; pxr's code and the DP read two of its additions. This port keeps
the repository's one riichienv fork unchanged instead: `HandEvaluator::verdict` is `rules/verdict.rs` over the fork's
stock `HandEvaluator::calc` (the same `calculate_yaku`, so the same han, fu and yakuman), and the DP's `HandShanten`
is pxr's own `rules::shanten::HandShanten` (with `minus` and `keeping_discards` added).
