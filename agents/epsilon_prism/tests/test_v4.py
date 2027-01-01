# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v4.0 against the original: ``fixtures/v4-java-values.json.gz`` has the events of 15 rounds played by Epsilon's
own Java engine, and for every decision of every seat Java's legal moves, its action values (float32, CPU) and its move.
Made with ``scripts/oracle``. Among the rounds: a daisangen whose ron is offered off the liable seat (no pao then), and discards that end the round by the
fourth kan."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mjagents_epsilon_prism.model import VERSIONS

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
weights = pytest.mark.skipif(not Path(f"{VERSIONS['v4.0']}.safetensors").is_file(),
                             reason="v4.0 weights not converted yet (see weights/README.md)")


@pytest.fixture(scope="module")
def java():
    return json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "v4-java-values.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def blocks(java):
    """The encoder's view block of every decision that is not forced, in the fixture's order; the moves are checked here."""
    from mjagents_epsilon_prism.service import EpsilonService, StepItem
    got, out = [], []
    with EpsilonService(version="v4.0") as service:
        for seat in range(4):
            service.open(seat, seat, repair_tsumogiri=False)
            for i, event in enumerate(java["events"]):
                (r,) = service.step([StepItem(seat, [event])], decode=False)
                assert r.kind != "error", r.error
                if r.legal:
                    got.append([seat, i + 1, [x.code for x in r.legal]])
                if r.kind == "decision":
                    out.append(r.block)
    assert got == [d[:3] for d in java["decisions"]]
    return out


@weights
@pytest.mark.parametrize("device,amp,far", [("cpu", None, 2e-5), pytest.param("cuda", None, 2e-5, marks=cuda),
                                            pytest.param("cuda", "fp16", 3e-3, marks=cuda)])
def test_values_match_java(java, blocks, device, amp, far):
    from mjagents_epsilon_prism.graphs import GraphNet
    from mjagents_epsilon_prism.model import load_model
    want = [d[3:] for d in java["decisions"] if len(d) > 3]
    assert len(want) == len(blocks) > 700
    net = GraphNet(load_model("v4.0", device=device), amp=amp)
    for i in range(0, len(blocks), 96):
        for b in blocks[i:i + 96]:
            net.add(b)
        picks, scores = net.finish(scores=True)
        for (move, values), pick, ours in zip(want[i:i + 96], picks, scores):
            assert np.abs(ours - np.float32(values)).max() < far
            assert pick == move or values[move] - values[pick] < 2 * far


@weights
@cuda
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 2e-5), (torch.float16, 1.6e-2)])
def test_kernels_match_torch(blocks, dtype, atol):
    """Each CUDA kernel against the torch operations it replaces, padding included."""
    from mjagents_epsilon_prism import v4
    from mjagents_epsilon_prism.model import load_model
    from test_fused import _inputs
    model = load_model("v4.0", device="cuda")
    own, ref = model.net(dtype), model.net(dtype, kernels=False)
    assert own.backbone.kernels is not None and ref.backbone.kernels is None
    gi = own.inputs()
    same = lambda a, b, atol: torch.testing.assert_close(a, b, rtol=0, atol=atol)     # noqa: E731  (-inf must match too)
    with torch.inference_mode():
        for i, block in enumerate(blocks[::20]):
            E = gi.row_events(block)[0] + 1 + i % 9
            d = {k: v.cuda() for k, v in _inputs(v4.layout(2, E), lambda b: gi.backbone(block, 0, 1, 2, E, b)).items()}
            same(own.backbone.bias(d, 2, E), ref.backbone.bias(d, 2, E), atol)
            for kind in ("ROUND", "SEAT", "TILE", "EVENT"):
                args = d[kind + "_category"], d[kind + "_scalar"]
                same(own.backbone.pack(own.backbone.columns[kind], *args), ref.backbone.pack(ref.backbone.columns[kind], *args), 0)
            key = [n + 3 for n in gi.head_prepare([block])]
            h = {k: v.cuda() for k, v in _inputs(v4.head_layout(*key), lambda b: gi.head_write(*key, b)).items()}
            args = h["category"], h["scalar"], h["exact"]
            same(own.head.pack(own.head.columns, *args), ref.head.pack(ref.head.columns, *args), 0)
            _, *memories, _ = ref.backbone(d, 2, E)
            q = torch.randn(3, key[0], v4.A, generator=torch.Generator("cuda").manual_seed(i), device="cuda", dtype=dtype)
            for which, memory in enumerate(memories):
                n = key[0] - 3                  # (padded transitions have no slot in a group of their own)
                a, b = (x.head.attend(q, h, memory, which)[:, :n] for x in (own, ref))
                same(a, b, atol * max(1, float(b.abs().max())))


@weights
@pytest.mark.parametrize("amp,kernels", [("fp16", True), (None, True), ("fp16", False), ("bf16", True)])
@cuda
def test_batches_of_rows_match_the_cpu(amp, kernels, monkeypatch):
    """Merged blocks of many rows, two steps in flight, and no kernels if they do not compile."""
    import epsilon_rs
    import riichienv_ext as X
    from mjagents_epsilon_prism import kernels as K
    from mjagents_epsilon_prism.graphs import GraphNet
    from mjagents_epsilon_prism.model import load_model
    env, agent, merged = X.VecEnv(64, np.arange(64, dtype=np.uint64)), epsilon_rs.NativeAgent(False, v4=True), []
    for i in range(60):
        p = env.poll(False)
        n = agent.observe([np.ascontiguousarray(np.ones((64, 4), bool) if k == "controlled" else p[k], np.dtype("<" + dt)).tobytes()
                           for k, dt in epsilon_rs.NativeAgent.poll_fields()])
        block, rows = agent.encode(0, n)
        agent.finish([0] * rows)
        if i in (5, 30, 59) and rows:
            merged.append(block)
        env.step(np.frombuffer(agent.out(), "<i2").copy(), exact=np.frombuffer(agent.exact(), "<i4").copy())
    model = load_model("v4.0", device="cuda")
    if kernels:
        net = GraphNet(model, amp=amp)
    else:
        def fails(*a, **k):
            raise RuntimeError("no compiler")
        monkeypatch.setattr(K, "_compile", fails)
        with pytest.warns(RuntimeWarning):
            net = GraphNet(model, amp=amp)
    assert (net.net.backbone.kernels is None) == (not kernels or amp == "bf16")
    cpu, want, jobs = GraphNet(load_model("v4.0")), [], []
    for block in merged:
        cpu.add(block)
        want.append(cpu.finish(scores=True))
        net.add(block)
        jobs.append(net.submit())
        if len(jobs) == 2:
            check_step(net, jobs.pop(0), want.pop(0), {"fp16": 3e-3, "bf16": 2e-2, None: 2e-5}[amp])
    check_step(net, jobs.pop(), want.pop(), {"fp16": 3e-3, "bf16": 2e-2, None: 2e-5}[amp])


def check_step(net, job, want, far):
    picks, scores = net.collect(job, scores=True)
    assert len(picks) == len(want[0]) > 20
    for ours, pick, java in zip(scores, picks, want[1]):
        assert np.abs(ours - java).max() < far and java.max() - java[pick] < 2 * far


def test_a_block_with_wrong_ids_is_refused(blocks):
    import epsilon_rs
    from mjagents_epsilon_prism.fused import graph_inputs
    from mjagents_epsilon_prism.v4 import layout
    gi, block = epsilon_rs.GraphInputs4(), blocks[0]
    events = max(gi.row_events(block)[0], 1)
    size = sum(-(-int(np.prod(s)) * np.dtype(t).itemsize // 16) * 16 for _, t, s in layout(1, events))
    gi.backbone(block, 0, 1, 1, events, np.empty(size, np.uint8))
    gi.head_prepare([block])
    refused = 0
    for at in range(16, len(block), 7):         # whatever the byte is, nothing but a ValueError may come of it
        bad = bytearray(block)
        bad[at] = 255
        try:
            gi.head_prepare([bytes(bad)])
            gi.backbone(bytes(bad), 0, 1, 1, events, np.empty(size, np.uint8))
        except ValueError:
            refused += 1
    assert refused > 100
    with pytest.raises(ValueError):             # a block of one version with the other's network
        graph_inputs().head_prepare([block])


@weights
def test_version_option(monkeypatch):
    from mjagents import load_agent
    from mjagents_epsilon_prism.agent import BatchedAgent
    from mjagents_epsilon_prism.service import EpsilonService
    monkeypatch.delenv("EPSILON_WEIGHTS", raising=False)
    agent = load_agent("epsilon_prism", device="cpu")
    assert agent.agent.version == "v4.0" and agent.weights_path.name == "epsilon-prism-v4.0-balance.safetensors"
    agent.close()
    with pytest.raises(ValueError, match="v9"):
        load_agent("epsilon_prism", device="cpu", version="v9")
    from mjagents_epsilon_prism.model import load_model
    from mjagents_epsilon_prism.seat_bot import EpsilonSeatBot
    with BatchedAgent(load_model("v4.0")) as agent:
        for make in (lambda: BatchedAgent(agent.model, version="v760"), lambda: EpsilonSeatBot(agent=agent, version="v760")):
            with pytest.raises(ValueError, match="asked for"):
                make()
    with EpsilonService(version="v760") as old, pytest.raises(ValueError, match="encodes for v760"):
        BatchedAgent(service=old)
    if Path(f"{VERSIONS['v760']}.safetensors").is_file():
        agent = load_agent("epsilon_prism", device="cpu", version="v760")
        assert agent.agent.version == "v760" and agent.weights_path.name == "epsilon-prism-v760.safetensors"
        agent.close()
        monkeypatch.setenv("EPSILON_WEIGHTS", f"{VERSIONS['v760']}.safetensors")       # (with or without extension)
        agent = load_agent("epsilon_prism", device="cpu")
        assert agent.agent.version == "v760"
        agent.close()


@weights
def test_returned_scores():
    """``return_scores``: the values of the legal moves, of which the best is played."""
    from mjagents_epsilon_prism.agent import BatchedAgent
    import riichienv_ext as X
    from mjagents_epsilon_prism.vecenv import EpsilonVecEnvAgent
    with BatchedAgent(return_scores=True) as agent:
        seen, reply = [], agent._reply
        agent._reply = lambda r, pick, scores, *rest: seen.append((r.kind, len(r.legal), pick, scores)) or reply(r, pick, scores, *rest)
        player, env = EpsilonVecEnvAgent(agent=agent, native=False), X.VecEnv(4, np.arange(4, dtype=np.uint64))
        for _ in range(25):
            env.step(player.act(env.poll(False)), exact=player.exact)
    asked = [x for x in seen if x[0] == "decision"]
    assert len(asked) > 50
    assert all(len(scores) == n and scores.argmax() == pick for _, n, pick, scores in asked)
