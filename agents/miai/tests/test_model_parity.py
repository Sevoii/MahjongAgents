# SPDX-License-Identifier: MIT
"""Parity of the PyTorch Mikiri actor (incremental, batched streams) against the C++ oracle logits in the fixtures."""
from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mjagents_miai import oracle  # noqa: E402
from mjagents_miai.model import PACKAGE_DIR, MikiriNet  # noqa: E402

WEIGHTS = PACKAGE_DIR / "weights" / "riichi-4p-2612.safetensors"   # the release the fixtures were recorded with
STREAMS = (oracle.list_streams() + oracle.list_streams(handmade=True)) if oracle.OracleDir.exists() else []
if not STREAMS or not WEIGHTS.exists():
    pytest.skip("Mikiri weights or oracle fixtures absent", allow_module_level=True)

NOOP = 683
# bf16 ring rounding flips and fp32 summation order give noise that grows with position (max seen ~0.036 on logits of
# magnitude ~30); the argmax may only differ on oracle near-ties (top-2 gap < TIE).
TOL = 0.05  # set after observing 0.035 on all 94 streams (CPU and CUDA): a regression gate, not a spec bound
TIE = 1e-3
torch.set_num_threads(4)


def run_lockstep(net, streams, chunk, device):
    """Feed streams in lock-step batches of ``chunk``; returns per-stream (max_diff, decisions, argmax_ok)."""
    res = {}
    for c0 in range(0, len(streams), chunk):
        grp = streams[c0:c0 + chunk]
        cache = net.new_cache(len(grp))
        outs = [np.zeros((s.n_frames, 684), np.float32) for s in grp]
        for f in range(max(s.n_frames for s in grp)):
            live = [i for i, s in enumerate(grp) if f < s.n_frames]
            cells = torch.from_numpy(np.stack([grp[i].cells[f] for i in live]).astype(np.int64))
            reset = torch.tensor([bool(grp[i].frame_reset[f]) for i in live])
            mask = torch.from_numpy(np.stack([grp[i].masks[f] for i in live]))
            lg = net.step(cells, cache, torch.tensor(live), reset, mask).cpu().numpy()
            for j, i in enumerate(live):
                outs[i][f] = lg[j]
        for s, o in zip(grp, outs):
            res[s.name] = (s, o)
    return res


def check(device, chunk=16, paths=None):
    net = MikiriNet.from_safetensors(WEIGHTS, device)
    streams = [oracle.load_stream(p) for p in (paths or STREAMS)]
    res = run_lockstep(net, streams, chunk, device)
    worst, dec, agree, ties = 0.0, 0, 0, 0
    for s, o in res.values():
        legal = s.masks.astype(bool)
        d = np.abs(o - s.logits)[legal]
        worst = max(worst, float(d.max()))
        # a decision frame is one without NOOP: the oracle session acts exactly there (mjai_session.cpp; P0 checks)
        for f in np.nonzero(~legal[:, NOOP])[0]:
            dec += 1
            lo = np.where(legal[f], s.logits[f], -np.inf)
            ok = np.argmax(lo) == np.argmax(np.where(legal[f], o[f], -np.inf))
            agree += int(ok)
            if not ok:
                top = np.sort(lo)[::-1]
                ties += int(top[0] - top[1] < TIE)
    print(f"[{device}] streams={len(streams)} max_abs_diff={worst:.3e} decisions={dec} argmax_agree={agree} near_tie_flips={ties}")
    assert agree + ties == dec
    assert worst <= TOL


def test_parity_cpu():
    # CPU is slow (~20 min for all 94 streams): by default 1 game (4 seats) + all hand-made streams;
    # MIKIRI_PARITY_FULL=1 runs every stream. CUDA (below) always runs all of them.
    full = os.environ.get("MIKIRI_PARITY_FULL") == "1"
    games = [p for p in oracle.list_streams() if p.name.startswith("g000_")]
    check("cpu", paths=None if full else games + oracle.list_streams(handmade=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_parity_cuda():
    torch.backends.cuda.matmul.allow_tf32 = False
    check("cuda", chunk=80)
