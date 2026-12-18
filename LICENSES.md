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
| `agents/epsilon_prism/` (incl. `epsilon_rs/`) | GPL-3.0-or-later (port of Epsilon's GPL-3.0 code) | MIT upstream, not distributed | [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon), ported in EpsilonPrismPort |
| `agents/miai/` (incl. `miai_rs/`) | MIT (adapter, Rust + PyTorch port of Mikiri; the upstream engine, MIT nanomena, is only a local reference and is not in the repository) | Miai Model License 1.0, not distributed | [Miai Mahjong](https://riichi.miai.moe/), [nanomena/mikiri](https://github.com/nanomena/mikiri) |
| `riichilab/` | MIT | none | ours |
| `simulation/` | MIT | none | ours |

## Rules that keep this working

* **Dependencies point one way.** GPL code (Epsilon Prism) may import MIT / Apache code, never the reverse. Runners
  (`mjagents`, `riichilab`) find agents by name through entry points (`mjagents.agents`, `mjagents.seat_bots`) and
  never import an agent package. Running a GPL agent in a match is fine; distributing a bundle that includes it makes
  that bundle GPL.
* **riichienv stays Apache-2.0.** Changes to `riichienv/` are changes to the fork; keep its `LICENSE` and notices.
* **No weights in git.** `.gitignore` excludes `**/weights/*`, `**/vendor/*`, `*.safetensors`, `*.pt`, native
  binaries and `.env`.
* **No Mortal.** Mortal (AGPL-3.0) code, weights and adapters are not part of this repository.
