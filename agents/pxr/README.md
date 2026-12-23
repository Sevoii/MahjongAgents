# pxr

pxr is the riichi mahjong agent of Shintaro Minami's [pxr-mahjong](https://github.com/ShintaroMinami/pxr-mahjong)
1.0.1: a PxR (player x river) attention policy, about 7.3M parameters, trained on RiichiLab logs and then by
self-play (Tenhou rules, 4 players, hanchan, red fives). This package runs it on the mjagents contract.

| Part | What |
|---|---|
| `pxr_rs/` | Upstream's Rust extension (module `pxr_rs`): rules, shanten, analytic features and the seats' batch (`Seats`). It builds on `pxr_rs/src/sp/` (yamawake's hand-value DP, vendored) and on the repository's riichienv fork as it is: what yamawake had patched into its own riichienv-core is done in pxr_rs on the fork's stock API (`rules::verdict` over `HandEvaluator::calc`, pxr's own `rules::shanten::HandShanten`), so there is no yamawake and no second riichienv. |
| `src/mjagents_pxr/model/`, `accel/`, `play/` | Upstream's policy, its runner (CUDA kernels and graphs where they build, else plain PyTorch) and the seats' batch layout. |
| `src/mjagents_pxr/vecenv.py` | `PxrVecEnvAgent`, the agent `pxr` on `riichienv_ext.VecEnv`. |

## Licenses

* Code: **MIT** (upstream's and ours, `LICENSE`). Details are in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* Weights: **CC BY-NC 4.0**, non-commercial use only, with attribution. They are not committed; see
  [weights/README.md](weights/README.md).

## Setup

From the repository root: `uv sync --extra pxr` (Python >= 3.11, upstream asks for 3.12 but the port compiles on 3.11; builds `pxr_rs` with maturin). The default weights
`pxr_7M_v1.2` are downloaded into `weights/` on first use, with their md5 checked.

## Use

```python
from mjagents import load_agent
agent = load_agent("pxr")             # weights=None | "pxr_7M_v1.1" | path.pt, device=None (a GPU if any), sample, seed, threads
actions = agent.act(env.poll())       # Mortal-46 id per decision row; agent.exact = index into the row's legal list
env.step(actions, exact=agent.exact)  # the engine plays exactly pxr's move (which copy, tsumogiri, red five, which kan)
```

```
python -m mjagents pxr miai --format 2v2 --walls 100
python -m mjagents pxr random --walls 8 --agent-arg pxr.device='"cpu"'
```

The adapter does the job of upstream's `PxrPlayer.act_batch`, but takes its inputs from the poll. For each controlled
(game, seat) stream it keeps that seat's mjai lines since its last decision (`mjagents.stream.poll_events`). The row's
legal list (`leg_type`, `leg_tile`, `leg_consumed`) goes to `pxr_rs.Seats.add` as is. The drawn tile is the tile of
the row's tsumogiri discard. `Seats` gives back each row's place in its legal list: that is `exact`, and `leg_idx` at
that place is the Mortal-46 answer. Forced moves come back from `add` at once: a single legal action, or the discard
pxr picked together with its riichi. Every other move of the poll goes through the policy in batches. `sample=
"stochastic"` draws moves from the policy's probabilities instead of taking the argmax.

Not ported: upstream's self-play engine (`pxr_rs.Engine`, which needed yamawake's wall and game-flow controls in riichienv; the VecEnv plays the games), its arena, its command-line tools and the yamawake plugin. The Python reference features
(`features/`, `game/`) are kept because the policy imports their layouts, but the functions in them that call yamawake
(`features.batch.dp_cols_unseen`, `game.actions.riichi_discards_obs`) do not work here. The Rust inputs replace them.

## Verification (2026-12-21)

* Parity with upstream: upstream's own `pxr_rs`, built on yamawake v0.21.1 and its patched riichienv-core 0.4.8, and
  its runner replayed the `Seats` inputs that our agent recorded. That covered 8 hanchan with pxr in all four seats on
  our VecEnv (CPU, float32), 6,212 decisions, and the picks matched on every one. The check runs locally and is not
  committed: it needs an upstream build.
* Strength: 2v2 against miai over 100 walls (200 games) on the GPU, avg rank 2.487 against 2.513, an even match
  (paired difference -0.025, CI [-0.21, 0.16]), both on plain PyTorch and on the CUDA kernels.
* `tests/test_vecenv_agent.py`: conformance against random and in four-seat self-play (`mjagents.testing.check_agent`).
  It is skipped when the weights are missing. The Rust tests pin `rules::shanten` to riichienv's
  `calc_shanten_from_counts`.

## Speed

Complete self-play games on an RTX 3060 and a Ryzen 7 5700X, 1,024 games at once in two pools (`lanes`): 11.0 games/s,
13.3 while the GPU holds its full clock.

    python mjagents/bench/bench_agents.py pxr --games 1024 --slots 1024 --lanes 2 --threads 8 --warmup 64

* `Seats.observe` (`pxr_rs/src/play/poll.rs`) reads the poll's arrays, about 4 us a decision; as mjai lines
  (`make_agent(json=True)`, the reference) it takes about 40. Both give the same batches byte for byte.
* `submit` / `act` / `lane`: one pool's games are stepped and encoded while the GPU works on the other's.
* Micro-batches of several sizes (`SMALL`, `SMALL_EVENTS` in `vecenv.py`), so that a batch's last rows do not cost a full one.
* The GPU is the limit, about 110 us a decision; the four main blocks take nearly half.
* The driver lowers the GPU's clock (1,960 to 780 MHz) when the load looks light to it, which more than halves the speed.

## CUDA kernels

On a CUDA GPU of compute capability 8.0 or more, pxr compiles its own kernels (`accel/cuda/*.cu`) with `nvcc` on the
first run and caches them in `~/.cache/pxr-mahjong/cuda` (`PXR_CACHE`); without them it runs on plain PyTorch, with a
warning. On Windows, `nvcc` needs MSVC's `cl.exe`: run that first build from the "x64 Native Tools Command Prompt for
VS 2022" (or after `vcvars64.bat`). Later runs load the cached DLLs from any shell. The port exports the kernels'
entry points from the DLL (`accel/build.py`), which upstream, built for Linux, did not need.
