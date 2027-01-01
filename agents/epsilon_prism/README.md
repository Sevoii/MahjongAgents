# Epsilon Prism

Epsilon-Prism, the 4-player riichi mahjong AI of [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon),
running without Java: the round state, legal moves and input encoder are ported to Rust (`epsilon_rs`), the networks to
PyTorch (`src/mjagents_epsilon_prism`).

There are two versions:

| `version` | Release | Network |
|---|---|---|
| `"v4.0"` (default) | `release-epsilon-prism-4p-v4.0`, Balance weights | three networks whose action values are averaged, 9.4M parameters (`v4.py`) |
| `"v760"` | `epsilon-prism-v760` | one network (`model.py`, `fused.py`) |

```python
load_agent("epsilon_prism")                      # v4.0
load_agent("epsilon_prism", version="v760")      # the older one
```

On the command line: `--agent-arg epsilon_prism.version=v760`, for RiichiLab `--bot-arg version=v760`. `$EPSILON_WEIGHTS` (a path without
extension) replaces the default weights; the version follows from the file.

In 3,000 games with two seats each (1,500 walls, 2v2), v4.0 had an average rank of 2.442 +- 0.022 against v760 (2.5 is even,
lower is better).

v760 was ported and verified in [EpsilonPrismPort](https://github.com/Sevoii/EpsilonPrismPort), which has its Java oracle and
parity scripts. v4.0's are in `scripts/oracle`.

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

1. Put the files of the release you want (or of both) in `vendor/` ([`vendor/README.md`](vendor/README.md)). The source of
   v760 is needed in any case, for the table of step 2.
2. Generate the local data:

   ```
   python agents/epsilon_prism/scripts/extract_decomposition_table.py   # -> epsilon_rs/data/decomposition-v4.bin (compiled in)
   python agents/epsilon_prism/scripts/convert_weights.py --model-dir agents/epsilon_prism/vendor/epsilon-v4.0/epsilon-prism-v4.0-balance
   python agents/epsilon_prism/scripts/convert_weights.py               # v760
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
python -m mjagents epsilon_prism epsilon_prism --agent-arg epsilon_prism#1.version=v760      # v4.0 against v760
python -m riichilab epsilon_prism --mode validate        # token: EPSILON_PRISM_TOKEN
```

Lower level: `BatchedAgent` (many mjai streams, one forward pass per step) and `EpsilonBot` (one stream) in `agent.py`.

## Speed of v4.0

v4.0 takes the same path: CUDA graphs, inputs written by Rust, fp16 on a GPU by default, and CUDA kernels of our own
for the attention biases, the transitions' attention and the embedding inputs (`kernels.py`, `Kernels4`). It has a single
implementation, so `graphs=False` is refused; `net(kernels=False)` runs the torch versions of the three kernels, and the CPU always does.
With `return_scores`, a `BatchedAgent` reply has the value of every legal move.

A decision costs about four times as much GPU time as v760's (118 against 29 us at 256 games, measured one after the other
on an RTX 3060 that a training run was also using; on a free GPU both are faster). Encoding takes about 20 us a decision.

## Speed of v760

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

    python mjagents/bench/bench_agents.py epsilon_prism --games 4096 --slots 1024 --lanes 2 --threads 8 --warmup 64 --agent-arg epsilon_prism.encode_threads=8 --agent-arg epsilon_prism.version=v760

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

* `pytest agents/epsilon_prism/tests`: for both versions, conformance vs random and self-play with exact moves (no
  fallbacks, inexact answers or move mismatches) and a local seat-bot game; v760's fused network against its reference;
  v4.0's legal moves and action values against the ones Java gave for 15 rounds (`fixtures/v4-java-values.json.gz`). CPU, and CUDA if
  there is one. Skipped without the weights.
* `cargo test --release -p epsilon_rs`: protocol, tile and riichienv-gap tests. The full protocol corpus (340k
  decisions, 190 MB) is generated in EpsilonPrismPort; point `EPSILON_SERVICE_CASES` at it.
* Parity of v4.0 with the Java original: `scripts/oracle`, see below.
* Parity of v760 with the Java original (oracle diffs, `backend="java"`) runs in EpsilonPrismPort. The Java backend here
  looks for that checkout at `$EPSILON_PORT_DIR` (default `../EpsilonPrismPort` next to this repository).

`riichienv-core` comes from this repository's fork. Against crates.io 0.4.12, on which the Java diffs were run, it
differs in new wall / seeding options, one visibility change, the added `DrawShanten`, which is tested here against the
plain shanten functions, and a faster engine step (table shanten before hand evaluation, events as values: `mjai_sink`).

## Parity of v4.0 with Java

`scripts/oracle` compares mjai logs (one event per line, every hand visible). `cargo build --release --example oracle_dump` in `epsilon_rs`, then
compile the two Java files against the release jar:

```
javac -cp $JAR -d vendor/epsilon-v4.0/oracle scripts/oracle/*.java
oracle_dump dump.bin game1.jsonl game2.jsonl
java -cp "vendor/epsilon-v4.0/oracle;$JAR" com.epsilon.prism.inference.EpsilonOracle dump.bin game1.jsonl game2.jsonl
java -cp "vendor/epsilon-v4.0/oracle;$JAR" com.epsilon.prism.inference.EpsilonValues <model directory> dump.bin values.bin 20
python scripts/oracle/compare_values.py dump.bin values.bin --device cuda --amp fp16
```

`EpsilonOracle` compares the legal moves, the observation, every input tensor and the certified wins of each decision. There was no
difference in 99,440 decisions of 152 real games and 863,388 of rounds played by Epsilon's own engine from stacked walls (many
kans, abortive draws, pao, double and triple rons). `EpsilonValues` writes Java's action values for every 20th decision. Against
them, on 1,985 decisions of real games and 1,148 of such rounds:

| | values differ by at most | other moves (Java's values of the two moves) |
|---|---|---|
| float32, CPU | 4e-6 | 1 + 1 (equal within 2e-6) |
| fp16, GPU | 4e-4 and 7e-4 | 9 + 9 (at most 9e-5 apart) |

Differences from upstream's live bot: v4.0 drops moves that the server does not offer before it encodes a decision, while
here only the difference is reported (`possible_mismatch`).
