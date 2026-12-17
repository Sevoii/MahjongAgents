# SPDX-License-Identifier: MIT
"""Where Model S looks for its checkpoint when none is given."""
import os
from pathlib import Path

DEFAULT_NAME = "round-tenhoui-top5-finetune"
WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"   # agents/model_s/weights (editable / source installs)


def default_checkpoint() -> Path:
    """``$MODEL_S_CHECKPOINT`` if set, else ``agents/model_s/weights/round-tenhoui-top5-finetune``."""
    env = os.environ.get("MODEL_S_CHECKPOINT")
    p = Path(env) if env else WEIGHTS_DIR / DEFAULT_NAME
    if not (p / "config.json").is_file() and not p.is_file():
        raise FileNotFoundError(
            f"Model S checkpoint not found at {p}. Put config.json + model.safetensors there "
            f"(see agents/model_s/weights/README.md) or set MODEL_S_CHECKPOINT.")
    return p
