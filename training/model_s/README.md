# Model S training (`mjtrain-model-s`)

Training code for [Model S](../../agents/model_s): the shard data pipeline, supervised pretraining (Muon + AdamW, MoE
routing, EMA, safetensors checkpoints with exact resume), self-play collection on `riichienv_ext.VecEnv`, and the
attention viewer. The network is not defined here: it is `mjagents_model_s.model`, the same code the agent plays with.

MIT.

## Setup

Python 3.11 or newer (the trainer reads TOML configs with `tomllib`).

```
uv sync --extra train            # add --extra epsilon-prism for Epsilon as a self-play opponent
```

## Layout

| Path | What |
|---|---|
| `src/mjtrain_model_s/shards.py` | Shard reader (`Shard`, `ShardDataset`) and `decode_game` (exact mjai events of a game). |
| `src/mjtrain_model_s/data/` | Game index (`index`), the pretraining dataset and loaders (`pretrain`), shard scan/bench, shard upload/download. |
| `src/mjtrain_model_s/loss.py` | Pretraining loss (factored policy heads, auxiliary targets, label smoothing). |
| `src/mjtrain_model_s/train/` | Trainer (`pretrain`), checkpoints (`ckpt`, see [docs/checkpoints.md](docs/checkpoints.md)), Muon, MoE specialisation stats. |
| `src/mjtrain_model_s/checkpoint.py` | Load a model from a run dir, training checkpoint or export; `ModelAgent` over all of them. |
| `src/mjtrain_model_s/selfplay/` | Self-play collection ([docs/selfplay.md](docs/selfplay.md)). |
| `src/mjtrain_model_s/viz/` | Attention capture and HTML viewer ([docs/attention_viz.md](docs/attention_viz.md)). |
| `configs/` | Trainer configs (`round_*` are the round-format runs; `round_tenhoui_top5_finetune` produced the released weights). |
| `scripts/` | Benchmarks, evaluation, attention reports, checkpoint conversion, run supervisors. |
| `tests/` | Unit and smoke tests; those that need data skip without the sample shards. |

## Data

Training reads preprocessed shards (`data/shards/shard_*.npz`) and a game index (`data/index/games.npz`); `data/` is
ignored. The data root is `$MODEL_S_DATA_ROOT`, else `<main checkout>/data` (a git worktree resolves to the main
checkout, so worktrees share one copy). See [docs/shard_transfer.md](docs/shard_transfer.md) to move shards between
machines and `python -m mjtrain_model_s.data.index` to build the index.

**Building shards from Tenhou logs is not ported.** The original preprocessor took the decision labels and legal
masks from libriichi (Mortal, AGPL-3.0), which stays out of this repository. Existing shards work as they are; a
libriichi-free preprocessor (labels from `riichienv_ext`) is still to be written.

## Use

```
python -m mjtrain_model_s.train.pretrain --config training/model_s/configs/round_proxy.toml --name smoke --set train.max_steps=100
python -m mjtrain_model_s.train.pretrain --config training/model_s/configs/round_base.toml --name base --resume
python -m mjtrain_model_s.selfplay --learner runs/base --opponents random,agent:epsilon_prism \
    --mix learner=0.6,random=0.2,epsilon_prism=0.2 --games 200 --out data/selfplay/it0
```

Runs go to `runs/<name>/` (ignored). `best_<step>/` inside a run is an export (`config.json` + `model.safetensors`),
which is what [`agents/model_s/weights`](../../agents/model_s/weights) holds.

Self-play opponents named `agent:<name>` are loaded through the `mjagents` registry, so this MIT package never imports
an agent's code (Epsilon Prism is GPL-3.0); agents that set `exact` have their exact engine moves played.

## Tests

```
uv run pytest training/model_s/tests                                   # data tests skip without sample shards
MODEL_S_SHARDS_SAMPLE=path/to/shards_sample uv run pytest training/model_s/tests
```
