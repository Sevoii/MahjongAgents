# SPDX-License-Identifier: MIT
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

pytest.importorskip("riichienv_ext")
torch = pytest.importorskip("torch")


@pytest.fixture(scope="session")
def round_export(tmp_path_factory):
    """A tiny randomly initialised round-format checkpoint (dense core)."""
    from mjtrain_model_s.checkpoint import model_config_from_json
    from mjagents_model_s.model.model import MahjongModel
    from mjtrain_model_s.train import ckpt as ckptio
    torch.manual_seed(0)
    cfg = {"model": {"preset": "tiny", "format": "round", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2,
                     "core_ffn": "dense"}, "data": {"max_len": 256, "format": "round"}}
    model = MahjongModel(model_config_from_json(cfg))
    d = tmp_path_factory.mktemp("sp_round") / "best_1"
    ckptio.export_model(d, model.state_dict(), 1, cfg)
    return d


from selfplay_ctx import CTX  # noqa: E402,F401  (kept importable from conftest)
