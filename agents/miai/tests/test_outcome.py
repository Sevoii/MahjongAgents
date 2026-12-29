# SPDX-License-Identifier: MIT
"""``outcome=True``: value and temperature against the upstream engine, and ``FastMikiri`` / the agent against the reference.

The frames are those of one made-up hand in which everybody discards what they draw: 140 events, so the later frames attend
to a full window. Needs the 2613 weights and ``miai_rs``, but no oracle fixtures: ``UPSTREAM`` was recorded once.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
miai_rs = pytest.importorskip("miai_rs")

from mjagents_miai import model  # noqa: E402
from mjagents_miai.model import DEFAULT_WEIGHTS, MikiriNet, read_meta  # noqa: E402

if not DEFAULT_WEIGHTS.exists() or read_meta(DEFAULT_WEIGHTS)["release"] != "Miai-4p-2613":
    pytest.skip("needs the 2613 Mikiri weights", allow_module_level=True)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
MODES = [("tf32", False), ("fp16", False), ("fp16", True)]


def hand(seat):
    """(cells, mask, reset) of every frame ``seat`` sees."""
    names = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC")
    wall = [names[t // 4] + "r" * (t in (16, 52, 88)) for t in ((37 * i + 5) % 136 for i in range(136))]
    events = [{"type": "start_game", "names": ["a", "b", "c", "d"]},
              {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0, "scores": [25000] * 4,
               "dora_marker": wall[135], "tehais": [wall[13 * s:13 * s + 13] if s == seat else ["?"] * 13 for s in range(4)]}]
    for i, tile in enumerate(wall[52:122]):
        events += [{"type": "tsumo", "actor": i % 4, "pai": tile if i % 4 == seat else "?"},
                   {"type": "dahai", "actor": i % 4, "pai": tile, "tsumogiri": True}]
    out = miai_rs.apply_batch([miai_rs.MikiriEncoder(seat, "B")], [events])[0]
    frames = [f for f, _ in out if f is not None]
    return tuple(torch.from_numpy(np.stack([np.asarray(getattr(f, k)) for f in frames])) for k in ("cells", "mask", "reset"))


# frame of ``hand(0)``: mean value and temperature by the upstream engine (nanomena/mikiri v2613, CPU)
UPSTREAM = {0: (-0.141055, 0.00203138), 1: (-0.086891, 0.00269698), 40: (-0.180640, 0.00124726), 90: (-0.216976, 0.00238780),
            127: (-0.198027, 0.00393943), 128: (-0.050885, 0.00314088), 139: (-0.104891, 0.00403938)}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_reference_matches_upstream(device):
    cells, mask, reset = hand(0)
    net = MikiriNet.from_safetensors(device=device, outcome=True)
    cache, seen = net.new_cache(1), {}
    for f in range(len(cells)):
        logits, o = net.step(cells[f:f + 1], cache, [0], reset[f:f + 1], mask[f:f + 1])
        assert logits.shape == (1, 684) and o.value_probs.shape == (1, 64)
        torch.testing.assert_close(o.value, o.value_probs @ torch.linspace(-6, 9, 64, device=device), atol=1e-5, rtol=0)
        seen[f] = float(o.value), float(o.temperature)
    for f, (value, temperature) in UPSTREAM.items():
        assert seen[f][0] == pytest.approx(value, abs=1e-3) and seen[f][1] == pytest.approx(temperature, rel=1e-3), f


def test_off_by_default():
    """No decoder weights, and the logits of the net that has them."""
    cells, mask, reset = hand(1)
    off, on = MikiriNet.from_safetensors(), MikiriNet.from_safetensors(outcome=True)
    assert off.outcome is None and off.w.keys() == on.w.keys() and all(k.startswith("actor.") for k in off.w)
    a, b = off.new_cache(1), on.new_cache(1)
    for f in range(3):
        want = off.step(cells[f:f + 1], a, [0], reset[f:f + 1], mask[f:f + 1])
        assert torch.equal(want, on.step(cells[f:f + 1], b, [0], reset[f:f + 1], mask[f:f + 1])[0])
    masked, raw, o = on.step(cells[3:4], b, [0], reset[3:4], mask[3:4], return_raw=True)
    assert masked.shape == raw.shape and o.value.shape == (1,)


def test_weights_without_decoder(monkeypatch):
    read = model._read_safetensors

    def actor_only(path):
        meta, tensors = read(path)
        return {**meta, "outcome": None}, {k: v for k, v in tensors.items() if k.startswith("actor.")}

    monkeypatch.setattr(model, "_read_safetensors", actor_only)
    MikiriNet.from_safetensors()
    with pytest.raises(ValueError, match="no outcome decoder"):
        MikiriNet.from_safetensors(outcome=True)


@cuda
@pytest.mark.parametrize("graphs", (True, False))
@pytest.mark.parametrize("precision, kernels", MODES)
def test_fast_matches_reference(precision, kernels, graphs):
    """Three seats' hands, the first frames once more after a reset, with outputs wanted for 0 to 3 of the rows."""
    from mjagents_miai.fast import FastMikiri
    net = MikiriNet.from_safetensors(device="cuda", outcome=True)
    off = FastMikiri(MikiriNet.from_safetensors(device="cuda"), 3, graphs, precision=precision, kernels=kernels)
    fast, cache, hands = FastMikiri(net, 3, graphs, precision=precision, kernels=kernels), net.new_cache(3), [hand(s) for s in range(3)]
    idx, n_frames = torch.arange(3), min(len(h[0]) for h in hands)
    assert n_frames > 128
    for t in [*range(n_frames), *range(5)]:
        cells, mask, reset = (torch.stack([h[k][t] for h in hands]) for k in range(3))
        n = (0, 1, 3, 2, 0)[t % 5]
        logits, want = net.step(cells, cache, idx, reset, mask)
        plain = off.step(cells, idx, reset, mask, n_out=n)
        got, o = fast.step(cells, idx, reset, mask, n_out=n)
        assert torch.equal(got, plain) and [len(x) for x in o] == [n] * 3
        torch.testing.assert_close(got, logits[:n], atol=0.2, rtol=0)
        torch.testing.assert_close(o.value, want.value[:n], atol=0.01, rtol=0)
        torch.testing.assert_close(o.value_probs, want.value_probs[:n], atol=0.01, rtol=0)
        torch.testing.assert_close(o.temperature, want.temperature[:n], atol=0, rtol=0.01)


@cuda
def test_fast_in_chunks():
    """More rows than the largest graph holds: the outcomes follow their rows."""
    from mjagents_miai.fast import FastMikiri
    net = MikiriNet.from_safetensors(device="cuda", outcome=True)
    cells, mask, reset = (x[:5] for x in hand(0))
    reset = torch.ones_like(reset)
    want = FastMikiri(net, 5, graphs=False).step(cells, torch.arange(5), reset, mask)
    got = FastMikiri(net, 5, buckets=(1, 2)).step(cells, torch.arange(5), reset, mask, n_out=3)
    torch.testing.assert_close(got[0], want[0][:3], atol=0.05, rtol=0)
    for x, y in zip(got[1], want[1]):
        assert len(x) == 3
        torch.testing.assert_close(x, y[:3], atol=0.01, rtol=0)


@cuda
@pytest.mark.parametrize("json", (False, True))
def test_agent(json):
    """The agent's numbers on the GPU path are the reference's for the same rows."""
    pytest.importorskip("riichienv_ext")
    from mjagents import default_env_factory, load_agent
    ref = load_agent("miai", device="cuda", fast=False, outcome=True)
    agent = load_agent("miai", device="cuda", json=json, outcome=True)
    env = default_env_factory()(2, [1, 2])
    asked = 0
    for _ in range(80):
        poll = env.poll()
        agent.act(poll)
        actions = ref.act(poll)
        known = ~np.isnan(ref.value)
        assert agent.value.dtype == np.float32 and len(agent.value) == int(poll["n_decisions"])
        assert np.array_equal(known, ~np.isnan(agent.value)) and np.array_equal(known, ~np.isnan(agent.temperature))
        np.testing.assert_allclose(agent.value[known], ref.value[known], atol=0.01)
        np.testing.assert_allclose(agent.temperature[known], ref.temperature[known], rtol=0.01)
        asked += int(known.sum())
        # both have to go on from the same move: a near tie may be decided differently
        agent_differs = not np.array_equal(agent.exact, ref.exact)
        env.step(actions, exact=ref.exact)
        if agent_differs:
            break
    assert asked > 20
