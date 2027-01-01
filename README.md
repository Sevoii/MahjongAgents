# MahjongAgents

Riichi mahjong agents in one repository, all playable in the same batched simulator out of the box: our fork of
[RiichiEnv](https://github.com/smly/RiichiEnv), extended with a batched `VecEnv` (`riichienv_ext`). Every agent
is a self-contained package that you install, import and run. Each carries its own license, so differently licensed
agents can live side by side (see [LICENSES.md](LICENSES.md)). The repository itself is MIT.

| Path | What |
|---|---|
| [`riichienv/`](riichienv) | Our RiichiEnv fork (git subtree of `Sevoii/RiichiEnv` `main`): per-round seeding, wall layouts, resuming from events, round results, stable wall. Apache-2.0. |
| [`riichienv_ext/`](riichienv_ext) | Rust + pyo3: Mortal-46 action codec, event rows, tokenizer, batched `VecEnv` (exact engine actions or Mortal-46 ids). |
| [`mjagents/`](mjagents) | The agent contract, reference agents (`random`, `first`, `passive`), the mjai bridge (`StreamAgent`), the duplicate match runner and its statistics. |
| [`agents/model_s/`](agents/model_s) | Model S, our round-format transformer. |
| [`agents/epsilon_prism/`](agents/epsilon_prism) | Epsilon-Prism v4.0 and v760 port (Rust state/encoder + PyTorch network), playing exact moves. GPL-3.0. |
| [`training/model_s/`](training/model_s) | Model S training: shard pipeline, pretraining, self-play collection. |
| [`agents/miai/`](agents/miai) | Miai / Mikiri (4p-2613, 4p-H-2612): Rust encoder + PyTorch network port. MIT adapter; weights under the Miai Model License. |
| [`agents/pxr/`](agents/pxr) | pxr (pxr-mahjong 1.0.1, PxR attention policy): upstream's Rust inputs + PyTorch runner on the mjagents contract. MIT code; weights CC BY-NC 4.0. |
| [`riichilab/`](riichilab) | Play any seat bot on RiichiLab (riichi.dev). |
| [`simulation/`](simulation) | Round simulation: discard what-if, whole rounds from given starting conditions, "what would you discard" problems. |
| [`converters/`](converters) | `mjlog2json` (Rust + pyo3): Tenhou mjlog XML -> tenhou.net/6 <-> mjai through one typed model; `mjconv` CLI. Builds on its own (not in the Cargo / uv workspace yet). |
| `data/` | Local databases and logs, ignored. |

## Setup

Needs Python 3.10–3.14, Rust (the version is pinned in `rust-toolchain.toml`) and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra model-s       # builds riichienv + riichienv_ext, installs the packages editable
uv sync --extra train         # Model S training (Python >= 3.11)
uv sync --extra miai          # Mikiri port: download the weights first (agents/miai/weights/README.md)
uv sync --extra pxr           # pxr (Python >= 3.11): weights downloaded on first use (agents/pxr/weights/README.md)
uv sync --all-extras          # also Epsilon Prism: generate its data first (agents/epsilon_prism/README.md)
```

Agent weights are not in git: each agent's `weights/README.md` lists the files, their hashes and where they come from.

## Use

```
python -m mjagents --list                               # installed agents
python -m mjagents model_s random --walls 200           # duplicate match, 1v3 on 200 walls, rank stats with CIs
python -m mjagents epsilon_prism model_s --walls 200
python -m riichilab model_s --mode validate             # play on RiichiLab (token: MODEL_S_TOKEN in .env)
```

```python
from mjagents import RandomAgent, default_env_factory, load_agent, play_match

agents = {"model_s": load_agent("model_s"), "random": RandomAgent()}
res = play_match(default_env_factory(), agents, "1v3", n_walls=100)
print(res.stats()["agents"]["model_s"]["avg_rank"])
```

## The agent contract

An agent answers the decision rows of a `riichienv_ext.VecEnv` poll: `act(poll) -> int16[n_decisions]`, `-1` for the
seats it does not control. It can answer a row in either of two ways. It can pick the exact engine action: it sets
`exact`, an index into the row's legal list (the poll's `leg_*` arrays, covering tedashi vs tsumogiri, which red five,
which kan), and puts that entry's Mortal-46 id (`leg_idx`) in `actions`; runners call `env.step(actions, exact=...)`.
Or it leaves `exact` at `-1` and answers with a Mortal-46 id, which the engine resolves with its own tie-breaks. The optional `exact`, `needs_omniscient`, `commit(actions)`, `reset()` and `close()` hooks are described in [`mjagents/src/mjagents/protocol.py`](mjagents/src/mjagents/protocol.py).
Agents that play one seat at a time on servers implement `act(seat, riichienv.Observation) -> riichienv.Action`.

A new agent goes in `agents/<name>/` and provides:

* `pyproject.toml` with its license and the entry points `mjagents.agents` (VecEnv) and, optionally, `mjagents.seat_bots`;
* `LICENSE`, and `README.md` (upstream link, overview, how to build and use);
* `weights/README.md` (files, sha256, source); the weights themselves stay out of git;
* a test that calls `mjagents.testing.check_agent` (plays vs random and against itself; any illegal answer fails).

Then add it to `[tool.uv.workspace]` and `[project.optional-dependencies]` in the root `pyproject.toml`.

## Tests

```
uv run pytest                 # mjagents, agents (skipped without weights), training, riichilab
cargo test --release          # riichienv_ext
cargo test --release -p epsilon_rs   # needs the generated table (agents/epsilon_prism/README.md)
cargo test --release -p miai_rs
```

## Updating the RiichiEnv fork

```
git subtree pull --prefix riichienv https://github.com/Sevoii/RiichiEnv main --squash
```

Changes meant for upstream are still made in a checkout of the fork and sent to `smly/RiichiEnv` from there.
