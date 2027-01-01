# Model S

Our own agent: a decoder-only transformer over `riichienv_ext` token streams, trained with
[`training/model_s`](../../training/model_s) (pretraining on Tenhou logs, fine-tuned on Tenhou-i and the top 5 riichi.dev bots). The current checkpoint is
`round-tenhoui-top5-finetune` (round format: one round per sequence).

**License:** MIT (code). Weights are not distributed (see [`weights/README.md`](weights/README.md)).

## How it plays

* The policy has factored heads (`turn_action`, `discard`, `discard_copy`, `response`, `kan_select`), mapped back to the
  Mortal-46 action ids the VecEnv uses (`model/actions.py`, `pick.py`).
* In a VecEnv, one `riichienv_ext.LiveTokenizer` per (game, seat) builds the token stream; that is why the agent sets
  `needs_omniscient = True` and needs `commit(actions)` after each poll (`mjagents.play_match` does both). The agent only
  reads its own seats' streams.
* Forced decisions (a single legal action) never reach the model. Optional KV caching and CUDA graphs speed up
  self-play on GPU (`kv_cache=True`, `graphs="auto"`).

## Build

From the repository root (see the root README for the whole workspace):

```
uv sync                                 # or: pip install ./riichienv ./riichienv_ext -e ./mjagents -e ./agents/model_s
```

then put the checkpoint in `weights/` (or set `MODEL_S_CHECKPOINT`).

## Use

In a VecEnv:

```python
import riichienv_ext as X
from mjagents import RandomAgent, default_env_factory, play_match
from mjagents_model_s import make_agent

agent = make_agent(device="cuda")       # ModelAgent keywords: greedy, temperature, amp, batch_size, kv_cache, ...
res = play_match(default_env_factory(), {"model_s": agent, "random": RandomAgent()}, "1v3", n_walls=100)
print(res.stats()["agents"]["model_s"]["avg_rank"])
```

Or from the command line: `python -m mjagents model_s random --walls 100`.

One seat at a time (RiichiLab, mjai servers):

```python
from mjagents_model_s import make_seat_bot
bot = make_seat_bot()                   # bot.act(seat, riichienv.Observation) -> riichienv.Action
bot = make_seat_bot(temperature=1.0)    # samples its moves instead of playing the top one (seed=... to repeat a game)
```

On RiichiLab: `python -m riichilab model_s --mode validate` (see [`riichilab/`](../../riichilab)).

## Tests

`pytest agents/model_s/tests` runs the mjagents conformance check (vs random, and self-play) and one local seat-bot
game. Both are skipped without the weights.

## Layout

| Path | What |
|---|---|
| `model/` | The network (the training loss lives in `training/model_s`) |
| `agent.py` | VecEnv agent: live tokenizer, KV cache, batched inference (loads exported checkpoints only) |
| `pick.py`, `graph_runner.py`, `heads.py` | Action sampling on the device, CUDA-graph forward, factored policy heads |
| `_tokens.py` | Token fields and batch collation |
| `seat_bot.py` | Seat bot for RiichiLab (from RiichiLab's `model_s_bot.py`) |
