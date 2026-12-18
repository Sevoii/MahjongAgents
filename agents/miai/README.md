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
[PORT.md](PORT.md). The native agent that plays on `riichienv_ext.VecEnv` with Rust encoder + PyTorch network (entry
point `miai`) is the next slice. 4-player only.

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

The native agent (entry point `miai`) comes next.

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

`test_dp.py` (hand DPs vs `dp_cases.npz`: 200k random hands + edge hands), `test_projection.py` (Rust encoder vs
fixtures on all streams), `test_oracle_fixtures.py`, `test_model_parity.py` (CPU subset by default,
`MIKIRI_PARITY_FULL=1` for every stream; the CUDA leg runs only with CUDA).
