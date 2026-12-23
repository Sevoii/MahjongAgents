# SPDX-License-Identifier: MIT
"""The folded static-shape forward (``model/packed.py``) and pools of games, on a tiny random model."""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import riichienv_ext as X
from mjagents import default_env_factory
from mjagents.match import play_match
from mjagents_model_s.agent import ModelAgent
from mjagents_model_s.model.config import preset
from mjagents_model_s.model.model import MahjongModel

HEADS = ("turn_action", "discard", "response", "kan_select", "discard_copy", "call_red")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    cfg = {"preset": "tiny", "format": "round", "core_ffn": "dense"}
    torch.manual_seed(0)
    model = MahjongModel(preset("tiny", format="round", core_ffn="dense"))
    with torch.no_grad():     # gains and biases away from their initial values
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.3 * torch.rand_like(p))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"model": cfg}))
    return d


def agent(checkpoint, device, **kw):
    kw = dict(amp=None, kv_cache=True, graphs="static") | kw
    return ModelAgent(checkpoint, device=device, **kw)


def compare(a, polls=25):
    """Play with ``a``; the largest difference between its folded forward's heads and the module's on the same inputs."""
    worst, folded = 0.0, a._packed.decide_packed

    def both(batch, cache, plan):
        nonlocal worst
        want = a.model.decide_packed(batch, cache, plan)      # writes the same keys / values
        got = folded(batch, cache, plan)
        for h in HEADS:
            assert got[h].shape == want[h].shape
            worst = max(worst, float((got[h].float() - want[h].float()).abs().max()))
        return got

    a._packed.decide_packed = both
    env = X.VecEnv(8, np.arange(64, dtype=np.uint64))
    for _ in range(polls):
        actions = a.act(p := env.poll(omniscient=True))
        a.commit(actions)
        env.step(actions)
        assert len(actions) == p["n_decisions"]
    a._packed.decide_packed = folded
    return worst


@pytest.mark.parametrize("device", DEVICES)
def test_folded_forward_is_the_same_function(checkpoint, device):
    a = agent(checkpoint, device)
    assert compare(a) < 1e-3
    # new weights: wrong until refreshed, then the same again
    torch.manual_seed(1)
    with torch.no_grad():
        for p in a.model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    a.invalidate_cache()
    assert compare(a, 3) > 1e-2
    a.refresh_inference_model()
    a.invalidate_cache()
    assert compare(a) < 1e-3


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_folded_fp16_is_close(checkpoint):
    a = agent(checkpoint, "cuda", amp="fp16")
    a.model.float()
    assert a._packed.dtype == torch.float16
    want = a.model.decide_packed

    def autocast(*args):
        with torch.autocast("cuda", dtype=torch.float16):
            return want(*args)
    a.model.decide_packed = autocast
    assert compare(a) < 0.05


def test_folded_forward_is_optional(checkpoint):
    assert agent(checkpoint, "cpu", packed=False).static_model is not agent(checkpoint, "cpu").static_model
    assert agent(checkpoint, "cpu", packed=False)._packed is None
    assert agent(checkpoint, "cpu", graphs=None)._packed is None


@pytest.mark.parametrize("device", DEVICES)
def test_pools_play_the_same_games(checkpoint, device):
    graphs = "cuda" if device == "cuda" else "static"
    res = []
    for lanes in (1, 3):
        both = {n: agent(checkpoint, device, graphs=graphs, batch_size=4) for n in "ab"}     # several forwards in flight
        res.append(play_match(default_env_factory(), both, n_walls=2, seating="2v2", slots=4, lanes=lanes))
    for r in res[1:]:
        np.testing.assert_array_equal(r.scores, res[0].scores)
        np.testing.assert_array_equal(r.ranks, res[0].ranks)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiled_forward_plays_the_same(checkpoint, device, dynamic):
    """``compile`` with the KV cache (traced without graph breaks: fullgraph): the picks of the uncompiled agent, one
    compilation per batch shape (or one in all), shared by the lanes, and new weights are picked up."""
    graphs = "cuda" if device == "cuda" else "static"
    plain = agent(checkpoint, device, graphs=graphs)
    comp = agent(checkpoint, device, graphs=graphs, compile={"backend": "aot_eager", "dynamic": dynamic})

    def play(lane, polls, seed):
        a, b = plain.lane(lane), comp.lane(lane)
        env = X.VecEnv(24, np.arange(seed, seed + 24, dtype=np.uint64))
        for _ in range(polls):
            p = env.poll(omniscient=True)
            want, got = a.act(p), b.act(p)
            np.testing.assert_array_equal(got, want)
            a.commit(want), b.commit(want)
            env.step(want)
        return b._runner

    runner = play(0, 30, 0)
    fns = dict(comp._compiled.fns)
    assert len(fns) == (1 if dynamic else len(runner.entries))
    assert all(layer is not None and not layer.is_inference() for layer in runner.cache.layers)
    torch.manual_seed(1)
    with torch.no_grad():
        for pa, pb in zip(plain.model.parameters(), comp.model.parameters(), strict=True):
            pa.add_(0.05 * torch.randn_like(pa))
            pb.copy_(pa)
    for a in (plain, comp):
        a.refresh_inference_model()
        a.invalidate_cache()
    other = play(1, 15, 100)
    assert other is not runner
    assert dynamic is False or comp._compiled.fns == fns
    assert all(comp._compiled.fns[k] is f for k, f in fns.items())


def test_compile_arguments(checkpoint):
    assert agent(checkpoint, "cpu", graphs="auto", compile="eager").graphs == "static"
    assert agent(checkpoint, "cpu", graphs="auto").graphs is None
    for kw, message in ((dict(compile={"mode": "reduce-overhead"}), "CUDA graphs of its own"),
                        (dict(compile=True, graphs=None), "static-shape"), (dict(compile=True, graphs="auto", fast=False), "static-shape")):
        with pytest.raises(ValueError, match=message):
            agent(checkpoint, "cpu", **kw)
