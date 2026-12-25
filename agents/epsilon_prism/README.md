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

## Speed

`BatchedAgent` / `EpsilonVecEnvAgent` run the *fused* network by default (`fused.py`, `graphs.py`; ideas from upstream's
CUDA kernels, in plain PyTorch): relation-bias tables summed ahead of time, few large operations, inputs written by Rust
(`epsilon_rs/src/batch.rs`) straight into pinned buffers, backbone and head replayed as CUDA graphs. `EpsilonPrism`
(`model.py`) stays the readable reference: `graphs=False` runs it (add `amp="fp32"` for the exact one), and so do requests for scores (head only).

Complete self-play games on an RTX 3060 and a Ryzen 7 5700X, fp16 (the default on CUDA), one process:

| slots | pools (`lanes`) | engine + encoder threads | games/s |
|---|---|---|---|
| 256 | 1 | 8 + 1 | 35 |
| 256 | 2 | 8 + 8 | 55 |
| 512 | 2 | 1 + 1 | 40 |
| 512 | 2 | 8 + 8 | 74 |
| 1024 | 2 | 8 + 8 | 84 |
| 2048 | 2 | 8 + 8 | 92 |

    python mjagents/bench/bench_agents.py epsilon_prism --games 4096 --slots 1024 --lanes 2 --threads 8 --warmup 64 --agent-arg epsilon_prism.encode_threads=8

With `play_match(..., lanes=2)` two pools of games take turns: one's engine step and encoding run while the GPU works on
the other's decisions (`EpsilonVecEnvAgent.lane` / `submit`). The batches differ, so fp16 rounding
can decide a near-tie between two moves the other way (as any change of `--slots` can). The GPU alone
needs ~14.5 us a decision.

Three steps run as CUDA kernels of our own (`kernels.py`: the attention biases, the candidates' attention, the embedding
inputs), compiled at run time by torch's `torch.cuda._compile_kernel`. `Fused(kernels=False)`, bf16 and the CPU use the
torch versions, which stay the reference.

The encoder runs on one thread by default (`encode_threads`), about 13 us a decision (41 before). `NativeAgent` steps typed events and moves
(`round/event.rs`); JSON is only parsed and written by the service (`protocol.rs`). Each stream keeps its event records,
event tokens and running counts for the round (`EventRecords`, `RoundFacts`), so a decision reads only the new events, and
the shape analysis reuses the suits a discard leaves alone (`DrawShanten` in `riichienv-core`). A `Workspace` holds all
scratch state and streams share nothing, so any number of threads gives the same blocks.

On 12,272 recorded decisions fp32 picks the same action as the reference every time; fp16 differs on 33, all near-ties
(score gap <= 5e-5).

## Tests

* `pytest agents/epsilon_prism/tests`: conformance vs random and self-play with exact moves (no fallbacks, inexact
  answers or move mismatches), a local seat-bot game, and the fused network against the reference (CPU, and CUDA if
  there is one). Skipped without the weights.
* `cargo test --release -p epsilon_rs`: protocol, tile and riichienv-gap tests. The full protocol corpus (340k
  decisions, 190 MB) is generated in EpsilonPrismPort; point `EPSILON_SERVICE_CASES` at it.
* Parity with the Java original (oracle diffs, `backend="java"`) runs in EpsilonPrismPort. The Java backend here
  looks for that checkout at `$EPSILON_PORT_DIR` (default `../EpsilonPrismPort` next to this repository).

`riichienv-core` comes from this repository's fork. Against crates.io 0.4.12, on which the Java diffs were run, it
differs in new wall / seeding options, one visibility change, the added `DrawShanten`, which is tested here against the
plain shanten functions, and a faster engine step (table shanten before hand evaluation, events as values: `mjai_sink`).
