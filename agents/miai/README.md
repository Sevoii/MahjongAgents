# Miai / Mikiri (4p-2613, 4p-H-2612)

Mikiri is the inference engine of Miai Mahjong by nanomena (https://riichi.miai.moe/; code
https://github.com/nanomena/mikiri, MIT). This package is a port of its 4-player riichi agent onto riichienv:

| Part | What |
|---|---|
| `miai_rs/` | Rust + pyo3 crate (module `miai_rs`): hand-distance DPs (`private_distances[_batch]`), MJAI state tracking, frame projection and the per-seat encoder session (`MikiriEncoder` / `MikiriFrame`), and all seats of a VecEnv in one object (`MikiriSeats`). |
| `src/mjagents_miai/model.py` | `MikiriNet`: the PyTorch actor network, batched incremental decoding with a per-stream KV ring; reads the release `.safetensors` directly. |
| `src/mjagents_miai/oracle.py` | Loader for the reference fixtures in `data/miai_oracle/` (events, frames, masks, logits per seat stream), which the tests compare against. |

**Status:** the port of the encoder and the network was verified against the upstream engine's outputs (frames, masks and action tables
byte-identical on 94 streams / 75k frames, hand DPs on 1M random hands, greedy action identical on all 11,722 decision frames on CPU, 11,721 on CUDA with one oracle near-tie); see
[PORT.md](PORT.md). The native agent `miai` (Rust encoder + PyTorch network, no C++ at play time) plays on
`riichienv_ext.VecEnv` and picks the same MJAI moves as the C++ engine's greedy session (compared on the 2612 weights; lock-step numbers in
[PORT.md](PORT.md), P4). 4-player only.

## Licenses

* This directory (the adapter, the Rust and PyTorch port, `miai_rs/`) is **MIT**, like the repository. The ported code
  follows Mikiri's MIT code; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* The upstream Mikiri engine is MIT (nanomena). It is not part of this package; see "Reference fixtures" below.
* The weights (`riichi-4p-2613`, `riichi-4p-H-2612`) are under the **Miai Model License 1.0**: anyone who distributes
  them or a model derived from them (including by distillation) must keep the license, credit "Miai Mahjong by nanomena"
  with https://riichi.miai.moe/ and describe the changes. They are downloaded by you and never committed.

## Setup

1. Weights: [`weights/README.md`](weights/README.md) (files, sha256, source).
2. From the repository root: `uv sync --extra miai` (builds `miai_rs` with maturin; needs the Rust toolchain).

Environment overrides: `MIAI_WEIGHTS` (the network when no `weights` are given; its bot follows the file's release), `MIAI_ORACLE_DIR` (fixtures, default `<repo>/data/miai_oracle`).

## Use

```python
import miai_rs
from mjagents_miai import MikiriNet

enc = miai_rs.MikiriEncoder(seat=0, bot="B")            # feed MJAI events, get frames (cells, mask, actions)
net = MikiriNet.from_safetensors()                      # weights/riichi-4p-2613.safetensors
```

The agent (entry point `miai`, `src/mjagents_miai/vecenv.py`):

```python
from mjagents import load_agent
agent = load_agent("miai")            # device=None (cuda if available, else cpu), weights="4p" | "4p-H" | path, bot=None
actions = agent.act(env.poll())       # Mortal-46 id per decision row; agent.exact = index into the row's legal list
env.step(actions, exact=agent.exact)  # the engine plays exactly Mikiri's move (copy of a tile, tsumogiri, red five)
```

`weights="4p"` uses bot `B` (placement reward), `"4p-H"` bot `H`; `bot=` overrides. Options: `controlled` (bool
`[n_games, 4]`, callable or None), `strict` (raise instead of falling back), `name`. `agent.stats` counts decisions,
asked / forced rows, `fallback`, `inexact`, `no_window`, `forced_disagree`, `moves_checked` / `move_mismatch`, frames and
batched forwards, and the seconds in events / network / decision. One KV-cache slot per (game, seat); a poll's frames run through `MikiriNet.step` in
batches across streams.

**Values and temperature: `outcome=True`** (off by default). The weights also hold an outcome decoder next to the actor. With this
option the agent runs its value and temperature heads (not the ending and danger heads):

```python
agent = load_agent("miai", outcome=True)
actions = agent.act(env.poll())
agent.value, agent.temperature        # float32 per decision row
```

* `value`: the final reward the network expects for the seat.
* `temperature`: reward per nat, which turns a gap in log-probability into one in reward: by the policy, action `a` is worth
  `temperature * (log p(a) - log p(b))` more than `b` (for legal actions: `temperature` times their logits' difference).

Both are in the unit of the reward the bot plays for, so numbers of different bots do not compare. They are NaN on rows
the network was not asked about: seats the agent does not control, and the discard that follows its own riichi.
`MikiriNet.from_safetensors(outcome=True)` is the same switch on the network: `step` (and `FastMikiri.step`) then return
`(logits, Outcome)`, which also has `value_probs`, the distribution behind the mean, over `net.outcome.bins`.

`miai_rs.MikiriSeats` turns a poll's arrays into frames and picks the engine moves, with no Python object per event or
frame: about 8.5 us per frame on one core, against about 25 for the dict path it replaced. `json=True` keeps that path as the
reference. `threads=4` spreads the encoding over cores (about 4 us). `play_match(lanes=2)` splits the games into pools that
take turns, so one pool is encoded while the GPU works on the other's (`submit` / `lane`).

1,000 self-play games on an RTX 4090 and a Ryzen 9 7950X (fp16, one run each):

| games at once | lanes | encoder threads | `cublas` | games/s | GPU busy |
|---|---|---|---|---|---|
| 128 | 1 | 1 | off | 8.7 | 56% |
| 128 | 2 | 4 | off | 9.4 | 100% |
| 128 | 2 | 4 | on | 10.9 | 100% |
| 256 | 2 | 4 | on | 16.6 | 100% |

The last row needs 16 GB of GPU memory, the others 8.4 GB. mikiri-mahjax ran at 7.3 (128 at once) on the same machine.

**Speed (CPU, 4 torch threads, unoptimized):** about 45 frames/s whatever the batch (compute bound: 4 -> 43, 16 -> 48,
64 -> 43), i.e. about 3,800 frames per hanchan with Mikiri in all four seats, about 75 s per hanchan, 46-52 hanchan per
hour. The Rust event side is negligible (about 1 s per 6000 frames). The KV cache is always on (one slot per (game, seat)).

**Experimental: `cublas=True`** (`load_agent("miai", cublas=True)`, off by default; fp16 on CUDA only). torch's fp16 matrix
products always sum in fp32, which GeForce tensor cores run at half speed. This option calls the cuBLAS that ships with
torch directly and sums in fp16 too (`mjagents.cublas`). It roughly doubles the rounding error: rms 0.009-0.011 against
0.005 on the oracle's logits, with 11,709 instead of 11,714 of 11,722 greedy moves equal and every other one a near tie.
On an RTX 4090 the network step is 7-9% faster at batches of 128 and 256, and self-play with a busy GPU about 16%
(table above).
The idea is from [mikiri-mahjax](https://github.com/alchzh/mikiri-mahjax) (MIT).

## Reference fixtures

The tests compare the port with recorded outputs of the upstream engine in `data/miai_oracle/` (ignored by git; tests
skip when absent). They were produced once with the upstream C++ release (MIT, nanomena, tag `v2612`,
https://github.com/nanomena/mikiri/releases) by local-only tools that live in the ignored `vendor/oracle/` and are not
part of this package or needed to use it; see [`vendor/README.md`](vendor/README.md).

## Tests

```
uv run pytest agents/miai/tests -q      # skipped parts: no weights / fixtures present
cargo test --release -p miai_rs
```

`test_outcome.py` (value and temperature: recorded upstream numbers, fast path and agent against the reference),
`test_vecenv_agent.py` (conformance with exact moves, replay of the fixture streams picking the oracle's action on every
decision, the move -> legal entry mapping, no C++ imports), `test_dp.py` (hand DPs vs `dp_cases.npz`: 200k random hands + edge hands), `test_projection.py` (Rust encoder vs
fixtures on all streams), `test_oracle_fixtures.py`, `test_model_parity.py` (CPU subset by default,
`MIKIRI_PARITY_FULL=1` for every stream; the CUDA leg runs only with CUDA).
