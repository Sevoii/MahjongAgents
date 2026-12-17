# MahjongAgents

Riichi mahjong agents in one repository, all playable in the same batched simulator out of the box: our fork of
[RiichiEnv](https://github.com/smly/RiichiEnv), extended with a batched `VecEnv` (`riichienv_ext`). Every agent
is a self-contained package that you install, import and run. Each carries its own license, so differently licensed
agents can live side by side (see [LICENSES.md](LICENSES.md)). The repository itself is MIT.

| Path | What |
|---|---|
| [`riichienv/`](riichienv) | Our RiichiEnv fork (git subtree of `Sevoii/RiichiEnv` `main`): per-round seeding, wall layouts, resuming from events, round results, stable wall. Apache-2.0. |
| [`riichienv_ext/`](riichienv_ext) | Rust + pyo3: Mortal-46 action codec, event rows, tokenizer, batched `VecEnv`. |
| [`mjagents/`](mjagents) | The agent contract, reference agents (`random`, `first`, `passive`), the mjai bridge (`StreamAgent`), the duplicate match runner and its statistics. |
| [`agents/model_s/`](agents/model_s) | Model S, our round-format transformer. |
| [`agents/epsilon_prism/`](agents/epsilon_prism) | Epsilon-Prism v760 port (placeholder: being fixed). |
| [`agents/miai/`](agents/miai) | Miai / Mikiri 2612 adapter (placeholder: port to riichienv in progress). |
| [`riichilab/`](riichilab) | Play any seat bot on RiichiLab (riichi.dev). |
| [`simulation/`](simulation) | Simulation on the fork (placeholder). |
| `converters/` | Log converters (being reworked; not in the workspace yet). |
| `data/` | Local databases and logs, ignored. |

## Setup

Needs Python 3.10–3.14, Rust (the version is pinned in `rust-toolchain.toml`) and [uv](https://docs.astral.sh/uv/).

```
uv sync --all-extras          # builds riichienv + riichienv_ext, installs every package editable
```

Agent weights are not in git: each agent's `weights/README.md` lists the files, their hashes and where they come from.

## Use

```
python -m mjagents --list                               # installed agents
python -m mjagents model_s random --walls 200           # duplicate match, 1v3 on 200 walls, rank stats with CIs
python -m riichilab model_s --mode validate             # play on RiichiLab (token: MODEL_S_TOKEN in .env)
```

```python
from mjagents import RandomAgent, default_env_factory, load_agent, play_match

agents = {"model_s": load_agent("model_s"), "random": RandomAgent()}
res = play_match(default_env_factory(), agents, "1v3", n_walls=100)
print(res.stats()["agents"]["model_s"]["avg_rank"])
```

## The agent contract

An agent answers the decision rows of a `riichienv_ext.VecEnv` poll: `act(poll) -> int16[n_decisions]`, with Mortal-46
action ids for the seats it controls and `-1` for the others. The optional `needs_omniscient`, `commit(actions)`,
`reset()` and `close()` hooks are described in [`mjagents/src/mjagents/protocol.py`](mjagents/src/mjagents/protocol.py).
Agents that play one seat at a time on servers implement `act(seat, riichienv.Observation) -> riichienv.Action`.

A new agent goes in `agents/<name>/` and provides:

* `pyproject.toml` with its license and the entry points `mjagents.agents` (VecEnv) and, optionally, `mjagents.seat_bots`;
* `LICENSE`, and `README.md` (upstream link, overview, how to build and use);
* `weights/README.md` (files, sha256, source); the weights themselves stay out of git;
* a test that calls `mjagents.testing.check_agent` (plays vs random and against itself; any illegal answer fails).

Then add it to `[tool.uv.workspace]` and `[project.optional-dependencies]` in the root `pyproject.toml`.

## Tests

```
uv run pytest                 # mjagents, agents (skipped without weights), riichilab
cargo test --release          # riichienv_ext
```

## Updating the RiichiEnv fork

```
git subtree pull --prefix riichienv https://github.com/Sevoii/RiichiEnv main --squash
```

Changes meant for upstream are still made in a checkout of the fork and sent to `smly/RiichiEnv` from there.
