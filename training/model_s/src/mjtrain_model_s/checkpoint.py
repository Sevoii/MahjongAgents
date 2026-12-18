# SPDX-License-Identifier: MIT
"""Load Model S from anything training produces: a run directory (``best.json``), a training checkpoint
(``ckpt_*``), an export directory or a ``model.safetensors`` file.

``mjagents_model_s`` (the agent package) only reads exports; this module adds the run / checkpoint layouts of
``train.ckpt`` and gives every training tool one ``ModelAgent`` that accepts all of them.
"""
from __future__ import annotations

import json
from pathlib import Path

from mjagents_model_s import agent as _agent
from mjagents_model_s.agent import model_config_from_json
from mjagents_model_s.model import MahjongModel

from .train import ckpt as ckptio

__all__ = ["ModelAgent", "load_model", "model_config_from_json", "resolve_checkpoint"]


def resolve_checkpoint(path):
    """(weights path, trainer-config dict) of one checkpoint, resolved once so both belong together.

    * run dir with ``best.json``: the pointer is resolved a single time and the export dir gives weights and config.json;
    * export dir / ``model.safetensors`` in it: its own ``config.json``;
    * training checkpoint dir (``ckpt_*``, has ``train_state.json``): the config saved in that checkpoint (never the
      run-level ``config.json``, which may have changed since), read without loading the optimizer tensors.
    """
    p = Path(path)
    if p.is_dir() and (p / ckptio.BEST_POINTER).exists():
        p = ckptio.resolve_best(p)
    d = p if p.is_dir() else p.parent
    if (d / ckptio.JSON_FILE).is_file():
        return p, ckptio.read_saved_config(d)
    if (d / "config.json").is_file():
        return p, json.loads((d / "config.json").read_text())
    raise FileNotFoundError(f"no config.json or {ckptio.JSON_FILE} next to {path}")


def load_model(checkpoint, device="cpu"):
    """(model in eval mode, ModelConfig, trainer config dict) from any checkpoint layout (see docs/checkpoints.md)."""
    resolved, raw = resolve_checkpoint(checkpoint)
    mcfg = model_config_from_json(raw)
    if mcfg.format not in ("game", "round"):
        raise NotImplementedError(f"{checkpoint}: unknown model.format={mcfg.format!r}")
    sd = ckptio.load_model_weights(resolved)
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model = MahjongModel(mcfg)
    model.load_state_dict(sd)
    return model.to(device).eval(), mcfg, raw


class ModelAgent(_agent.ModelAgent):
    """``mjagents_model_s.agent.ModelAgent`` that also loads run directories and training checkpoints."""

    loader = staticmethod(load_model)
