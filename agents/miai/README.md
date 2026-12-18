# Miai / Mikiri 2612

Mikiri is the inference engine of Miai Mahjong by nanomena (https://riichi.miai.moe/; code
https://github.com/nanomena/mikiri, MIT). This package is a port of its 4-player riichi agent onto riichienv:

| Part | What |
|---|---|
| `miai_rs/` | Rust + pyo3 crate (module `miai_rs`): hand-distance DPs (`private_distances[_batch]`), MJAI state tracking, frame projection and the per-seat encoder session (`MikiriEncoder` / `MikiriFrame`). |
| `src/mjagents_miai/model.py` | `MikiriNet`: the PyTorch actor network, batched incremental decoding with a per-stream KV ring; reads the release `.safetensors` directly. |
| `src/mjagents_miai/oracle.py` | Loader for the reference fixtures in `data/miai_oracle/` (events, frames, masks, logits per seat stream), which the tests compare against. |

**Status:** the port of the encoder and the network was verified against the upstream engine's outputs (frames, masks and action tables
byte-identical on 94 streams / 75k frames, hand DPs on 1M random hands, greedy action identical on all 11,722 decision frames on CPU, 11,721 on CUDA with one oracle near-tie); see
[PORT.md](PORT.md). The native agent `miai` (Rust encoder + PyTorch network, no C++ at play time) plays on
`riichienv_ext.VecEnv` and picks the same MJAI moves as the C++ engine's greedy session (lock-step numbers in
[PORT.md](PORT.md), P4). 4-player only.

## Licenses

* This directory (the adapter, the Rust and PyTorch port, `miai_rs/`) is **MIT**, like the repository. The ported code
  follows Mikiri's MIT code; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* The upstream Mikiri engine is MIT (nanomena). It is not part of this package; see "Reference fixtures" below.
* The weights (`riichi-4p-2612`, `riichi-4p-H-2612`) are under the **Miai Model License 1.0**: anyone who distributes
  them or a model derived from them (including by distillation) must keep the license, credit "Miai Mahjong by nanomena"
  with https://riichi.miai.moe/ and describe the changes. They are downloaded by you and never committed.

## Setup

1. Weights: [`weights/README.md`](weights/README.md) (files, sha256, source).
2. From the repository root: `uv sync --extra miai` (builds `miai_rs` with maturin; needs the Rust toolchain).

Environment overrides: `MIAI_WEIGHTS` (default network weights), `MIAI_ORACLE_DIR` (fixtures, default `<repo>/data/miai_oracle`).

## Use

```python
import miai_rs
from mjagents_miai import MikiriNet

enc = miai_rs.MikiriEncoder(seat=0, bot="B")            # feed MJAI events, get frames (cells, mask, actions)
net = MikiriNet.from_safetensors()                      # weights/riichi-4p-2612.safetensors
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

**Speed (CPU, 4 torch threads, unoptimized):** about 45 frames/s whatever the batch (compute bound: 4 -> 43, 16 -> 48,
64 -> 43), i.e. about 3,800 frames per hanchan with Mikiri in all four seats, about 75 s per hanchan, 46-52 hanchan per
hour. The Rust event side is negligible (about 1 s per 6000 frames). On CUDA (RTX 3060, 100 streams) the native side runs about 700
frames/s, about 540 games/hour with Mikiri in every seat. The KV cache is always on (one slot per (game, seat)).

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

`test_vecenv_agent.py` (conformance with exact moves, replay of the fixture streams picking the oracle's action on every
decision, the move -> legal entry mapping, no C++ imports), `test_dp.py` (hand DPs vs `dp_cases.npz`: 200k random hands + edge hands), `test_projection.py` (Rust encoder vs
fixtures on all streams), `test_oracle_fixtures.py`, `test_model_parity.py` (CPU subset by default,
`MIKIRI_PARITY_FULL=1` for every stream; the CUDA leg runs only with CUDA).
