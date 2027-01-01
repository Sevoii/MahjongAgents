# Licenses

The repository root is MIT (`LICENSE`). Every package carries its own `LICENSE` file; where it differs from MIT, it says
so here and in the package's README. Model weights and third-party engine binaries are never committed (see each
`weights/README.md`).

| Directory | Code license | Weights | Upstream |
|---|---|---|---|
| `riichienv/` | Apache-2.0 (+ `THIRD_PARTY_NOTICES.md`) | none | fork of [smly/RiichiEnv](https://github.com/smly/RiichiEnv), via [Sevoii/RiichiEnv](https://github.com/Sevoii/RiichiEnv) |
| `riichienv_ext/` | MIT (clean-room Mortal-46 interface, see `PROVENANCE.md`) | none | ours |
| `mjagents/` | MIT | none | ours |
| `agents/model_s/` | MIT | not distributed | ours |
| `training/model_s/` | MIT | none (runs and data stay local) | ours |
| `agents/epsilon_prism/` (incl. `epsilon_rs/`) | GPL-3.0-or-later (port of Epsilon's GPL-3.0 code) | MIT upstream, not distributed | [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon); v760 was ported in EpsilonPrismPort |
| `agents/miai/` (incl. `miai_rs/`) | MIT (adapter, Rust + PyTorch port of Mikiri; the upstream engine, MIT nanomena, is only a local reference and is not in the repository) | Miai Model License 1.0, not distributed | [Miai Mahjong](https://riichi.miai.moe/), [nanomena/mikiri](https://github.com/nanomena/mikiri) |
| `agents/pxr/` (incl. `pxr_rs/`) | MIT (pxr-mahjong and yamawake code, Shintaro Minami; our adapter; `THIRD_PARTY_NOTICES.md`) | CC BY-NC 4.0, not distributed | [ShintaroMinami/pxr-mahjong](https://github.com/ShintaroMinami/pxr-mahjong), [yamawake-mahjong-arena](https://github.com/ShintaroMinami/yamawake-mahjong-arena) |
| `riichilab/` | MIT | none | ours |
| `simulation/` | MIT | none | ours |
| `converters/` (incl. `mjlog2json/`) | MIT, except `mjlog2json/src/mjai_format/conv.rs`: Apache-2.0 (`mjlog2json/LICENSE-APACHE`) | none | ours; [tsubakisakura/mjlog2json](https://github.com/tsubakisakura/mjlog2json); `convlog` of [Equim-chan/mjai-reviewer](https://github.com/Equim-chan/mjai-reviewer) |
