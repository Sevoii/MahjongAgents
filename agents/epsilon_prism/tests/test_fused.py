# SPDX-License-Identifier: GPL-3.0-or-later
"""The fused network (fused.py, graphs.py, epsilon_rs GraphInputs) against the reference (EpsilonPrism, batch.py)."""
import numpy as np
import pytest
import torch

from mjagents_epsilon_prism import fused as F
from mjagents_epsilon_prism import tables as T
from mjagents_epsilon_prism.model import DEFAULT_WEIGHTS

pytestmark = pytest.mark.skipif(not DEFAULT_WEIGHTS.with_suffix(".safetensors").is_file(),
                                reason="Epsilon weights not converted yet (see weights/README.md)")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def net():
    from mjagents_epsilon_prism.model import EpsilonPrism
    return EpsilonPrism.load()


@pytest.fixture(scope="module")
def blocks():
    """Merged view blocks of real decisions: 8 games answered with the first legal action, every 6th step (0-60+ events)."""
    import epsilon_rs
    import riichienv_ext as X
    env, agent = X.VecEnv(8, np.arange(8, dtype=np.uint64)), epsilon_rs.NativeAgent(False)
    out = []
    for i in range(150):
        p = env.poll(False)
        if p["all_done"]:
            break
        n = agent.observe([np.ascontiguousarray(np.ones((8, 4), bool) if k == "controlled" else p[k], np.dtype("<" + dt)).tobytes()
                           for k, dt in epsilon_rs.NativeAgent.poll_fields()])
        if n:
            block, rows = agent.encode(0, n)
            agent.finish([0] * rows)
            if rows and i % 6 == 0:
                out.append(block)
        env.step(np.frombuffer(agent.out(), "<i2").copy(), exact=np.frombuffer(agent.exact(), "<i4").copy())
    assert len(out) >= 10
    return out


def _view(block):
    from mjagents_epsilon_prism.encoded import View
    from mjagents_epsilon_prism.service import EpsilonService
    s = EpsilonService()
    try:
        return View(s._shard, None, block, raw=True)
    finally:
        s.close()


def _inputs(layout, write):
    size = sum(-(-int(np.prod(s)) * np.dtype(t).itemsize // 16) * 16 for _, t, s in layout)
    buf = np.full(size, 0xAB, np.uint8)             # the filler must overwrite everything it is responsible for
    write(buf)
    out, o = {}, 0
    for name, t, shape in layout:
        n = int(np.prod(shape)) * np.dtype(t).itemsize
        out[name] = torch.from_numpy(buf[o:o + n].view(t).reshape(shape).copy())
        o += -(-n // 16) * 16
    return out


def _fused_picks(net, block, extra_rows, extra_events):
    gi, f = F.graph_inputs(), F.Fused(net)
    ev = gi.row_events(block)
    R, E = len(ev) + extra_rows, max(ev) + extra_events
    d = _inputs(F.layout(R, E), lambda b: gi.backbone(block, 0, len(ev), R, E, b))
    states, memory = f(d, R, E)
    t, k, g, w = gi.head_prepare([block])
    key = t + 5, k + 2, g + 3, w + 2
    h = _inputs(F.head_layout(*key), lambda b: gi.head_write(*key, b))
    out = F.FusedHead(f)(h, states, memory)
    return states[:len(ev)], out[:t], gi.picks(out.numpy(), key[0])


def test_fused_matches_reference(net, blocks):
    from mjagents_epsilon_prism.batch import collate_view
    most = 0
    with torch.inference_mode():
        for i, block in enumerate(blocks):
            ref = net(collate_view(_view(block)))
            states, values, picks = _fused_picks(net, block, extra_rows=i % 3, extra_events=1 + i % 9)
            assert (states - ref["states"]).abs().max() < 1e-4 * ref["states"].abs().max()
            torch.testing.assert_close(values, ref["discard_value"], rtol=0, atol=2e-5)
            for r, (a, b) in enumerate(zip(picks, ref["greedy"].tolist())):
                s = ref["scores_ragged"][r]
                assert a == b or float(s[b] - s[a]) < 2e-5      # only a tie within rounding may flip
            most = max(most, ref["tokens_layer0"].shape[1] - T.FIXED_TOKENS)
    assert most > 20                                            # the blocks do have events


def test_bad_blocks_are_refused(blocks):
    """Out-of-range ids or an unexpected token structure must not reach the GPU (index kernels do not check there)."""
    gi, block = F.graph_inputs(), max(blocks, key=len)
    ev = gi.row_events(block)
    R, E = len(ev), max(ev)
    size = sum(-(-int(np.prod(s)) * np.dtype(t).itemsize // 16) * 16 for _, t, s in F.layout(R, E))
    gi.backbone(block, 0, R, R, E, np.empty(size, np.uint8))
    for args in ((0, R + 1, R + 1, E), (0, R, R - 1, E), (0, R, R, E - 1)):
        with pytest.raises(ValueError):
            gi.backbone(block, *args, np.empty(size, np.uint8))
    with pytest.raises(ValueError):
        gi.backbone(block, 0, R, R, E, np.empty(size - 16, np.uint8))
    a = _view(block).arrays
    raw = np.frombuffer(block, np.uint8)
    for name, row, col, where in (("ROUND_CATEGORY", 0, 0, "backbone"), ("RELATION", 7, T.REL["TILE"], "backbone"),
                                  ("TRANSITION_CODE", 0, 3, "head"), ("TRANSITION_CATEGORY", 0, 1, "head")):
        at = a[name].__array_interface__["data"][0] - raw.__array_interface__["data"][0] + row * a[name].shape[1] + col
        bad = bytearray(block)
        bad[at] = 255
        with pytest.raises(ValueError):
            if where == "head":
                gi.head_prepare([bytes(bad)])
            else:
                gi.backbone(bytes(bad), 0, R, R, E, np.empty(size, np.uint8))


@pytest.mark.parametrize("device,amp,gap", [
    ("cpu", None, 2e-5), pytest.param("cuda", None, 2e-5, marks=cuda), pytest.param("cuda", "fp16", 2e-3, marks=cuda),
    pytest.param("cuda", "bf16", 5e-3, marks=cuda)])
def test_graph_net_picks(net, blocks, device, amp, gap):
    """``GraphNet`` (captured graphs on a GPU) over several blocks per step, twice (capture, then replay), against the CPU reference."""
    import copy
    from mjagents_epsilon_prism.batch import collate_view
    from mjagents_epsilon_prism.graphs import GraphNet
    with torch.inference_mode():
        ref = [net(collate_view(_view(b)))["scores_ragged"] for b in blocks]
    g = GraphNet(copy.deepcopy(net).to(device), amp=amp)
    for _ in range(2):
        for i in range(0, len(blocks), 3):
            for b in blocks[i:i + 3]:
                g.add(b)
            scores = [s for r in ref[i:i + 3] for s in r]
            picks = g.finish()
            assert len(picks) == len(scores)
            assert all(float(s.max() - s[int(p)]) <= gap for s, p in zip(scores, picks))
    assert len(g.finish()) == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_mjai_streams_graphs_match_eager(device):
    """BatchedAgent.step: the fused network, with scores / embeddings returned, and the reference play the same moves."""
    import riichienv_ext as X
    from mjagents_epsilon_prism.agent import BatchedAgent
    from mjagents_epsilon_prism.vecenv import EpsilonVecEnvAgent
    agents = [BatchedAgent(device=device, amp="fp32"),
              BatchedAgent(device=device, amp="fp32", return_scores=True, return_embeddings=True),
              BatchedAgent(device=device, amp="fp32", graphs=False)]
    runs = []
    for a in agents:
        env, out = X.VecEnv(6, np.arange(6, dtype=np.uint64)), []
        player = EpsilonVecEnvAgent(agent=a, native=False)
        for _ in range(40):
            env.step(player.act(env.poll(False)), exact=player.exact)
            out.append(player.exact.copy())
        assert player.stats["fallback"] == 0 and player.stats["move_mismatch"] == 0
        runs.append(np.concatenate(out))
        a.close()
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[0], runs[2])


@cuda
@pytest.mark.parametrize("overlap", [0, 1])
def test_overlapping_steps_and_growing_buffers(blocks, overlap):
    """Steps submitted before earlier ones are collected, and buffers that grow (dropping captured head graphs), give the
    picks of the same blocks on their own."""
    from mjagents_epsilon_prism.graphs import GraphNet
    from mjagents_epsilon_prism.model import EpsilonPrism
    model = EpsilonPrism.load(device="cuda")
    alone, net = GraphNet(model), GraphNet(model)
    want = []
    for b in blocks:
        alone.add(b)
        want.append(alone.finish())
    jobs, grown, k = [], set(), 0

    def check(job, expected):
        assert (net.collect(job) == np.concatenate(expected)).mean() > 0.995       # (fp32: near-ties across batch shapes)

    for step in range(40):
        expected = []
        while sum(map(len, expected)) < 100 + 40 * step:
            net.add(blocks[k % len(blocks)])
            expected.append(want[k % len(blocks)])
            k += 1
        jobs.append((net.submit(), expected))
        grown.add(len(net._states))
        if len(jobs) > overlap:
            check(*jobs.pop(0))
    for j in jobs:
        check(*j)
    assert len(grown) >= 3


def test_encode_threads_give_the_same_blocks():
    import epsilon_rs
    import riichienv_ext as X
    env = X.VecEnv(24, np.arange(24, dtype=np.uint64))
    agents, asked = [epsilon_rs.NativeAgent(False) for _ in range(2)], 0
    for _ in range(80):
        p = env.poll(False)
        arrays = [np.ascontiguousarray(np.ones((24, 4), bool) if k == "controlled" else p[k], np.dtype("<" + dt)).tobytes()
                  for k, dt in epsilon_rs.NativeAgent.poll_fields()]
        n = [a.observe(arrays) for a in agents][0]
        (one, rows), many = agents[0].encode(0, n), agents[1].encode(0, n, threads=5)
        assert many == (one, rows)
        asked = max(asked, n)
        for a in agents:
            a.finish([0] * rows)
        assert agents[0].exact() == agents[1].exact()
        env.step(np.frombuffer(agents[0].out(), "<i2").copy(), exact=np.frombuffer(agents[0].exact(), "<i4").copy())
    assert asked >= 16                              # enough for several threads
