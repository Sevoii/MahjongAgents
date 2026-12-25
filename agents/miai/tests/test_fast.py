# SPDX-License-Identifier: MIT
"""FastMikiri (TF32 / fp16 + CUDA graphs) against the C++ oracle logits: greedy agreement on the decision frames."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mjagents_miai import oracle  # noqa: E402
from mjagents_miai.model import PACKAGE_DIR, MikiriNet  # noqa: E402

STREAMS = (oracle.list_streams() + oracle.list_streams(handmade=True)) if oracle.OracleDir.exists() else []
ORACLE_WEIGHTS = PACKAGE_DIR / "weights" / "riichi-4p-2612.safetensors"   # the release the fixtures were recorded with
if not STREAMS or not ORACLE_WEIGHTS.exists() or not torch.cuda.is_available():
    pytest.skip("needs CUDA, the Mikiri weights and the oracle fixtures", allow_module_level=True)

NOOP = 683
TIE = 0.05      # a greedy flip is accepted only where the oracle's top-2 gap is below this (rounding)


def run(graphs: bool, paths, precision="tf32", kernels=True, cublas=False):
    from mjagents_miai.fast import FastMikiri
    net = MikiriNet.from_safetensors(ORACLE_WEIGHTS, "cuda")
    streams = [oracle.load_stream(p) for p in paths]
    fm = FastMikiri(net, len(streams), graphs=graphs, precision=precision, kernels=kernels, cublas=cublas)
    outs = [np.zeros((s.n_frames, 684), np.float32) for s in streams]
    for f in range(max(s.n_frames for s in streams)):
        live = [i for i, s in enumerate(streams) if f < s.n_frames]
        cells = torch.from_numpy(np.stack([streams[i].cells[f] for i in live]).astype(np.int64))
        reset = torch.tensor([bool(streams[i].frame_reset[f]) for i in live])
        mask = torch.from_numpy(np.stack([streams[i].masks[f] for i in live]))
        lg = fm.step(cells, torch.tensor(live), reset, mask).cpu().numpy()
        for j, i in enumerate(live):
            outs[i][f] = lg[j]
    dec = agree = ties = 0
    worst = 0.0
    for s, o in zip(streams, outs):
        legal = s.masks.astype(bool)
        worst = max(worst, float(np.abs(o - s.logits)[legal].max()))
        for f in np.nonzero(~legal[:, NOOP])[0]:
            dec += 1
            lo = np.where(legal[f], s.logits[f], -np.inf)
            ok = np.argmax(lo) == np.argmax(np.where(legal[f], o[f], -np.inf))
            agree += int(ok)
            if not ok:
                top = np.sort(lo)[::-1]
                ties += int(top[0] - top[1] < TIE)
    return outs, worst, dec, agree, ties


def test_fast_tf32_matches_oracle_greedy():
    _, worst, dec, agree, ties = run(True, STREAMS)
    print(f"tf32: max_abs_diff={worst:.3f} decisions={dec} agree={agree} near_tie_flips={ties}")
    assert agree + ties == dec
    assert worst <= 0.05      # the reference's own gate (test_model_parity.TOL)


@pytest.mark.parametrize("kernels, cublas", ((True, False), (False, False), (True, True)))
def test_fast_fp16_matches_oracle_greedy(kernels, cublas):
    outs, worst, dec, agree, ties = run(True, STREAMS, "fp16", kernels, cublas)
    err = np.concatenate([np.abs(o - s.logits)[s.masks.astype(bool)] for o, s in zip(outs, map(oracle.load_stream, STREAMS))])
    rms, high = float(np.sqrt((err ** 2).mean())), float(np.quantile(err, 0.999))
    print(f"fp16, kernels={kernels}, cublas={cublas}: rms={rms:.4f} p99.9={high:.4f} max={worst:.3f} decisions={dec} agree={agree} near_tie_flips={ties}")
    assert agree + ties == dec
    # rms / p99.9 measured: 0.0050 / 0.025 with the kernels, 0.0053 / 0.029 without. The maximum is one frame's luck: noise
    # in the last bit of the norms alone moves the worst frame (stream 20, frame 333) between 0.01 and 0.10
    # cublas (sums in fp16): 0.009 / 0.046, on parts of the streams up to 0.011 / 0.057
    assert (rms <= 0.013 and high <= 0.07) if cublas else (rms <= 0.006 and high <= 0.035)
    assert worst <= 0.2


def test_kernels_match_torch():
    """Each kernel against the torch operations it replaces, in fp32: within fp16 rounding of the output."""
    import torch.nn.functional as F

    from mjagents_miai.fast import FastMikiri, _rms
    from mjagents_miai.model import _rotate
    net = MikiriNet.from_safetensors(ORACLE_WEIGHTS, "cuda")
    fm = FastMikiri(net, 40, precision="fp16")
    torch.manual_seed(0)
    B, keys, cap = 13, 39, fm.cap

    def rand(*shape):
        return 3 * torch.randn(*shape, device="cuda", dtype=torch.half)

    def close(got, want, tol=6e-4):
        assert float(((got.float() - want.float()).abs() / (want.float().abs() + 0.01)).max()) < tol

    with torch.no_grad():
        x = rand(B, keys, 512)
        close(fm.norm(x), _rms(x.float(), 1e-6))

        gq, gk = (net.w[f"actor.blocks.0.pre_spatial.{n}_norm"] for n in "qk")
        qkv = rand(B, keys, 768)
        raw = qkv.float().view(B, keys, 12, 64)
        fm.spatial_heads.spatial(qkv, gq, gk)
        got = qkv.view(B, keys, 12, 64)
        close(got[:, :, :4], _rms(raw[:, :, :4], 1e-6, gq))
        close(got[:, :, 4:8], _rms(raw[:, :, 4:8], 1e-6, gk))
        assert torch.equal(got[:, :, 8:].float(), raw[:, :, 8:])

        gq, gk = (net.w[f"actor.blocks.0.temporal.{n}_norm"] for n in "qk")
        qkv = rand(B, keys, 640)
        raw = qkv.float().view(B, keys, 10, 64)
        idx, pos = torch.randperm(40, device="cuda")[:B], torch.randint(0, 3 * cap, (B,), device="cuda")
        slot, rope = pos % cap, fm._rope(pos)
        cos, sin = (r[:, None, None] for r in rope)
        fm.kv.fill_(7)
        q = fm.temporal_heads.temporal_(qkv, gq, gk, rope, fm.kv[0, 0], fm.kv[0, 1], idx, slot)
        close(q, _rotate(_rms(raw[:, :, :6], 1e-6, gq), cos, sin))
        k, v = (fm.kv[0, i][idx, :, slot].view(B, keys, 2, 64) for i in (0, 1))
        close(k, _rotate(_rms(raw[:, :, 6:8], 1e-6, gk), cos, sin), 5e-3)    # rounded to bf16
        assert torch.equal(v, raw[:, :, 8:].to(torch.bfloat16).half())
        assert int((fm.kv[0] != 7).any(-1).sum()) == 2 * B * keys * 2 and bool((fm.kv[1:] == 7).all())   # nothing else written

        cells = torch.randint(0, 1451, (B, keys, 72), device="cuda")
        cells[torch.rand(cells.shape, device="cuda") < 0.3] = -1
        flat = torch.where(cells < 0, 1451, cells).view(-1, 72)
        close(fm.embed(cells, fm.table, fm.key_emb),
              F.embedding_bag(flat, fm.table, mode="sum", padding_idx=1451).view(B, keys, 512) + fm.key_emb)

        fm.kv.normal_()
        q = rand(B, 78, 3, 64) / 3
        count = torch.tensor([1, 2, 63, 64, 65, 100, cap - 1, cap, cap, 5, 17, 33, 90], device="cuda")
        fm.kv[0, :, idx[0], :, 1:] = float("nan")      # slots past the count are not read
        mask = (torch.arange(cap, device="cuda")[None] < count[:, None])[:, None, None]
        hist = torch.nan_to_num(fm.kv[0][:, idx].float())
        want = F.scaled_dot_product_attention(q.float(), hist[0], hist[1], attn_mask=mask)
        assert float((fm.ring_attention(q, fm.kv[0, 0], fm.kv[0, 1], idx, count).float() - want).abs().max()) < 3e-3


def test_half_gemm():
    """The direct cuBLAS call against the exact product, new and added in place; what it cannot take is refused."""
    from mjagents.cublas import HalfGemm
    from mjagents_miai.fast import FastMikiri
    torch.manual_seed(0)
    gemm = HalfGemm()
    x, w = torch.randn(5, 39, 512, device="cuda").half(), (torch.randn(640, 512, device="cuda") / 22).half()
    y = torch.randn(5, 39, 640, device="cuda").half()
    want = x.double() @ w.double().t()
    assert float((gemm(x, w).double() - want).abs().max()) < 0.02
    assert float((gemm.add_(y.clone(), x, w).double() - want - y.double()).abs().max()) < 0.02
    assert gemm(x[:0], w).shape == (0, 39, 640)
    for bad in (x.float(), x.cpu(), x.transpose(0, 1), x[..., :256].contiguous()):
        with pytest.raises(ValueError):
            gemm(bad, w)
    net = MikiriNet.from_safetensors(ORACLE_WEIGHTS, "cuda")
    with pytest.raises(ValueError, match="cublas"):
        FastMikiri(net, 1, precision="tf32", cublas=True)


def test_graphs_equal_eager():
    paths = STREAMS[:6]
    a = run(True, paths)[0]
    b = run(False, paths)[0]
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=0.05)   # padded buckets pick other GEMM kernels (TF32 rounding)


def test_lanes_answer_like_one_agent():
    """Two lanes sharing one network answer their polls like an agent with that pool alone: only near ties may differ
    (fp16 rounding depends on the batch size)."""
    from mjagents import default_env_factory, play_match
    from mjagents_miai.vecenv import MiaiVecEnvAgent

    lanes = MiaiVecEnvAgent(device="cuda")
    alone = [MiaiVecEnvAgent(device="cuda") for _ in range(2)]
    pools, n = {}, [0, 0]
    act = MiaiVecEnvAgent.act

    def both(self, poll):
        out = act(self, poll)
        k = pools.setdefault(id(self), len(pools))
        ref = act(alone[k], poll)
        assert np.array_equal(out >= 0, ref >= 0)
        n[0] += len(out)
        n[1] += int((self.exact != alone[k].exact).sum())
        return out

    for a in (lanes, lanes.lane(1)):
        a.act = both.__get__(a)
    play_match(default_env_factory(), {"miai": lanes}, [["miai"] * 4], 4, seed=3, slots=4, lanes=2)
    print(f"{n[1]} of {n[0]} answers differ")
    assert len(pools) == 2 and n[0] > 1000 and n[1] <= 0.005 * n[0]
