# Epsilon Prism

Epsilon-Prism v760, the 4-player riichi mahjong AI of [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon),
running without Java: the round state, legal moves and input encoder are ported to Rust (`epsilon_rs`), the network to
PyTorch (`src/mjagents_epsilon_prism`). Ported and verified in [EpsilonPrismPort](https://github.com/Sevoii/EpsilonPrismPort),
which keeps the Java oracle and the parity scripts.

**License: GPL-3.0-or-later** (a port of Epsilon's GPL-3.0 code; `LICENSE`). The weights are MIT upstream and are not
distributed here. Nothing outside this directory imports it: runners load it by name (`epsilon_prism`) through the
`mjagents.agents` / `mjagents.seat_bots` entry points.

## How it plays

* **VecEnv agent** (`vecenv.py`, `EpsilonVecEnvAgent`): each controlled (game, seat) stream of a poll is turned back into
  the mjai events that seat sees and fed to the Rust service; decisions of all streams go through one forward pass.
* **Exact moves.** Every decision row of a `riichienv_ext` poll lists the engine's legal actions (`leg_*`). The agent
  answers with the index of exactly Epsilon's move (which copy of a tile, tedashi or tsumogiri, which red five a call
  uses) in `agent.exact`, and `mjagents.play_match` passes it on: `env.step(actions, exact=agent.exact)`. The Mortal-46
  ids it also returns would lose that choice. Every discard and call is checked against the events that come back.
* **Riichi** is declare + discard in one move: the agent sends `reach`, keeps the discard and plays it on the next row.
* **Seat bot** (`seat_bot.py`): one seat at a time for RiichiLab / mjai servers; Epsilon's mjai move is matched to the
  `riichienv` legal action with the same type, tile, consumed tiles and tsumogiri flag.

## Build

1. Put the release files in `vendor/` ([`vendor/README.md`](vendor/README.md)).
2. Generate the local data:

   ```
   python agents/epsilon_prism/scripts/extract_decomposition_table.py   # -> epsilon_rs/data/decomposition-v4.bin (compiled in)
   python agents/epsilon_prism/scripts/convert_weights.py               # -> weights/epsilon-prism-v760.{safetensors,json}
   ```

3. Build and install: `uv sync --extra epsilon-prism` (builds `epsilon_rs` with maturin). `epsilon_rs` is not a default
   Cargo member, since it cannot compile without step 2: `cargo test --release -p epsilon_rs`.

## Use

```python
from mjagents import RandomAgent, default_env_factory, load_agent, play_match

eps = load_agent("epsilon_prism", device="cuda", batch_size=256)
res = play_match(default_env_factory(), {"epsilon_prism": eps, "random": RandomAgent()}, "1v3", n_walls=100)
print(res.stats()["agents"]["epsilon_prism"]["avg_rank"], eps.stats["move_mismatch"])
```

```
python -m mjagents epsilon_prism model_s --walls 200
python -m riichilab epsilon_prism --mode validate        # token: EPSILON_PRISM_TOKEN
```

Lower level: `BatchedAgent` (many mjai streams, one forward pass per step) and `EpsilonBot` (one stream) in `agent.py`.

## Native CUDA backend

Optional C-ABI runner over [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon)'s CUDA BF16 inference kernels
(pinned at `107d297de749`), avoiding JNI and PyTorch at runtime (`__init__.py` imports `torch` lazily; `torch` remains a
package dependency for the default PyTorch path). `epsilon_rs` still defaults to `encode_threads=1`; pass
`encode_threads=0` (auto, up to 16) or an explicit count to step disjoint streams in parallel via `std::thread::scope`.

```
python agents/epsilon_prism/scripts/build_native_cuda.py   # -> native/build/{libprism_native.so,prism_native.dll} + weights/*.{prismpack,decl,pack.json}
```

```python
eps = load_agent("epsilon_prism", device="cuda", backend="cuda-native", batch_size=256, cuda_lanes=2, encode_threads=16)
```

Overrides: `EPSILON_CUDA_LIB` (shared library path) and `EPSILON_WEIGHTS` (prefix; default `weights/epsilon-prism-v760`).
Linux (`sm_86`) is tested end-to-end; building `prism_native.dll` on Windows has not yet been tested.

## Tests

* `pytest agents/epsilon_prism/tests`: conformance vs random and self-play with exact moves (no fallbacks, inexact
  answers or move mismatches), and a local seat-bot game. Skipped without the weights.
* `cargo test --release -p epsilon_rs`: protocol, tile and riichienv-gap tests. The full protocol corpus (340k
  decisions, 190 MB) is generated in EpsilonPrismPort; point `EPSILON_SERVICE_CASES` at it.
* Parity with the Java original (oracle diffs, `backend="java"`) runs in EpsilonPrismPort. The Java backend here
  looks for that checkout at `$EPSILON_PORT_DIR` (default `../EpsilonPrismPort` next to this repository).

`riichienv-core` comes from this repository's fork. Against crates.io 0.4.12, on which the Java diffs were run, it
differs only in new wall / seeding options and one visibility change, not in anything Epsilon calls.
