# SPDX-License-Identifier: MIT
"""Starting in a used run directory, temporary leftovers and the identity of the data index."""
from types import SimpleNamespace

import numpy as np
import pytest

from mjtrain_model_s.train import ckpt, pretrain


def test_refuses_a_run_directory_with_checkpoints(tmp_path, monkeypatch):
    run = tmp_path / "r"
    (run / "ckpt_00000100_00000100").mkdir(parents=True)
    (run / "metrics.jsonl").write_text("")
    made = []
    monkeypatch.setattr(pretrain, "Trainer", lambda cfg, d, resume: made.append(resume) or SimpleNamespace(run=lambda: None))
    args = ["--name", "r", "--set", f'runs_dir="{tmp_path.as_posix()}"']
    with pytest.raises(SystemExit, match="already has checkpoints"):
        pretrain.main(args)
    assert not made and (run / "ckpt_00000100_00000100").exists()
    pretrain.main([*args, "--overwrite"])
    assert made == [False] and sorted(p.name for p in run.iterdir()) == ["config.json", "metrics.jsonl"]


def test_clean_tmp_knows_the_current_names(tmp_path):
    (tmp_path / "ckpt_00000100_00000100.tmp-deadbeef").mkdir()
    (tmp_path / "ckpt_00000100_00000100").mkdir()
    ckpt.clean_tmp(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt_00000100_00000100"]


def test_index_identity(tmp_path):
    def identity(name, **extra):
        d = tmp_path / name
        d.mkdir()
        np.savez(d / "games.npz", shard=np.zeros(3, np.uint16), local=np.arange(3), keep=np.ones(3, bool),
                 split=np.zeros(3, np.uint8), shards=np.array(["s"]), shards_dir=np.array(name), **extra)
        t = SimpleNamespace(train_factory=None, _index_id=None, _index_path=lambda: d / "games.npz")
        return pretrain.Trainer.index_identity(t)

    a, moved = identity("a"), identity("b")
    assert a["content"] == moved["content"] and a["sha256"] != moved["sha256"]
    masks = [identity(f"m{m}", seat_mask=np.full(3, m, np.uint8))["content"] for m in (1, 8)]
    assert len({a["content"], *masks}) == 3
