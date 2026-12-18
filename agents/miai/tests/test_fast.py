# SPDX-License-Identifier: MIT
"""FastMikiri (TF32 / fp16 + CUDA graphs) against the C++ oracle logits: greedy agreement on the decision frames."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mjagents_miai import oracle  # noqa: E402
from mjagents_miai.model import DEFAULT_WEIGHTS, MikiriNet  # noqa: E402

STREAMS = (oracle.list_streams() + oracle.list_streams(handmade=True)) if oracle.OracleDir.exists() else []
if not STREAMS or not DEFAULT_WEIGHTS.exists() or not torch.cuda.is_available():
    pytest.skip("needs CUDA, the Mikiri weights and the oracle fixtures", allow_module_level=True)

NOOP = 683
TIE = 0.05      # a greedy flip is accepted only where the oracle's top-2 gap is below this (rounding)


def run(graphs: bool, paths, precision="tf32"):
    from mjagents_miai.fast import FastMikiri
    net = MikiriNet.from_safetensors(DEFAULT_WEIGHTS, "cuda")
    streams = [oracle.load_stream(p) for p in paths]
    fm = FastMikiri(net, len(streams), graphs=graphs, precision=precision)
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


def test_fast_fp16_matches_oracle_greedy():
    _, worst, dec, agree, ties = run(True, STREAMS, "fp16")
    print(f"fp16: max_abs_diff={worst:.3f} decisions={dec} agree={agree} near_tie_flips={ties}")
    assert agree + ties == dec
    assert np.isfinite(worst) and worst <= 0.1   # measured 0.066; fp16 also rounds the attention inputs


def test_graphs_equal_eager():
    paths = STREAMS[:6]
    a = run(True, paths)[0]
    b = run(False, paths)[0]
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=0.05)   # padded buckets pick other GEMM kernels (TF32 rounding)
