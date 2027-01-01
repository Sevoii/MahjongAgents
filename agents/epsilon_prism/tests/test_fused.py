# SPDX-License-Identifier: GPL-3.0-or-later
"""v760: the fused network (fused.py, graphs.py, epsilon_rs GraphInputs) against the reference (EpsilonPrism, batch.py)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from mjagents_epsilon_prism import fused as F
from mjagents_epsilon_prism import tables as T
from mjagents_epsilon_prism.model import VERSIONS

pytestmark = pytest.mark.skipif(not Path(f"{VERSIONS['v760']}.safetensors").is_file(),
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
    s = EpsilonService(version="v760")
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
    agents = [BatchedAgent(version="v760", device=device, amp="fp32"),
              BatchedAgent(version="v760", device=device, amp="fp32", return_scores=True, return_embeddings=True),
              BatchedAgent(version="v760", device=device, amp="fp32", graphs=False)]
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
        grown.add(len(net._outputs[0]))
        if len(jobs) > overlap:
            check(*jobs.pop(0))
    for j in jobs:
        check(*j)
    assert len(grown) >= 3


@cuda
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float16, 1.6e-2)])
def test_kernels_match_torch(blocks, dtype, atol):
    """Each CUDA kernel (kernels.py) against the torch operations it replaces, padding included."""
    from mjagents_epsilon_prism.model import EpsilonPrism
    f = F.Fused(EpsilonPrism.load(device="cuda"), dtype)
    head, gi, rng = F.FusedHead(f), F.graph_inputs(), torch.Generator("cuda").manual_seed(0)
    errors = {1: [], 30: []}
    same = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=atol)     # noqa: E731  (-inf must match too)
    with torch.inference_mode():
        for i, block in enumerate(blocks):
            ev = gi.row_events(block)
            R, E = len(ev) + i % 3, max(ev) + 1 + i % 9
            d = {k: v.cuda() for k, v in _inputs(F.layout(R, E), lambda b: gi.backbone(block, 0, len(ev), R, E, b)).items()}
            for a, b in zip(f.bias_kernel(d, R, E), f.bias(d, R, E)):
                same(a, b)
            for kind, suffix, _ in F._KINDS:
                args = kind, f.r["01stateEmbedding_table" + suffix], d[kind + "_category"], d[kind + "_scalar"]
                assert torch.equal(f.pack_kernel(*args), f.pack(*args))
            t, k, g, w = gi.head_prepare([block])
            key = t + 5, k + 2, g + 3, w + 2
            h = {k: v.cuda() for k, v in _inputs(F.head_layout(*key), lambda b: gi.head_write(*key, b)).items()}
            args = "TRANSITION", f.r["05candidate_table"], h["category"], h["scalar"], h["exact"]
            assert torch.equal(f.pack_kernel(*args), f.pack(*args))
            memory = torch.randn(R, F.FX, 256, generator=rng, device="cuda", dtype=dtype)
            for scale in (1, 30):                       # (30: one key far above the first, the kernel's rescaling)
                q = scale * torch.randn(key[0], 128, generator=rng, device="cuda", dtype=dtype)
                row, code = h["row"].long(), h["code"].long()
                key_, value = (memory.view(R, F.FX, 2, 8, 16)[row] + torch.stack([f.r["05candidate_codeKey"], f.r["05candidate_codeValue"]], 1)
                               .view(-1, 2, 8, 16)[code].double()).unbind(2)
                w_ = torch.softmax(torch.einsum("thd,tkhd->thk", q.view(-1, 8, 16).double(), key_) / 4, 2)
                exact = torch.einsum("thk,tkhd->thd", w_, value).flatten(1)[:t]
                off = [float((x[:t] - exact).abs().max()) for x in (f.attend_kernel(q, h, memory), head._attend(q, h, memory))]
                errors[scale].append(off)
    # attention: against the exact result, as softmax magnifies the rounding of large logits (30) for both
    worst = {scale: [max(x) for x in zip(*e)] for scale, e in errors.items()}
    print(worst)
    assert worst[1][0] <= atol and worst[30][0] <= max(2 * worst[30][1], atol), worst


@cuda
def test_dropping_head_graphs_keeps_the_backbones_memory(blocks):
    """Growing buffers drop the head graphs, and torch then frees cuBLAS's workspace of the stream they were captured on:
    the backbone graphs, which stay, must not have been captured with that one."""
    from mjagents_epsilon_prism.graphs import GraphNet
    from mjagents_epsilon_prism.model import EpsilonPrism
    net = GraphNet(EpsilonPrism.load(device="cuda"), amp="fp16")

    def held():     # bytes in use outside the graph pools on the backbones' capture stream
        return sum(b["size"] for s in torch.cuda.memory_snapshot() for b in s["blocks"]
                   if s["stream"] == stream and tuple(s["segment_pool_id"]) == (0, 0) and b["state"] == "active_allocated")

    net.add(blocks[0])
    net.finish()
    stream = net._streams["backbone"].cuda_stream
    before = held()
    assert before > 0 and net._heads
    net._reserve(len(net._outputs[0]) + 1)
    assert not net._heads and held() == before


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
