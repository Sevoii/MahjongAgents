# SPDX-License-Identifier: GPL-3.0-or-later
import os
from pathlib import Path

import numpy as np
import pytest

from mjagents_epsilon_prism.cuda_native import _find_lib_path, _resolve_weights_prefix


def _has_safetensors() -> bool:
    root = Path(__file__).resolve().parents[1]
    prefix = Path(os.environ.get("EPSILON_WEIGHTS", root / "weights" / "epsilon-prism-v760"))
    return prefix.with_suffix(".safetensors").is_file()


def _has_native_cuda() -> bool:
    try:
        _find_lib_path()
    except FileNotFoundError:
        return False
    return Path(f"{_resolve_weights_prefix()}.pack.json").is_file()


@pytest.mark.skipif(not _has_safetensors(), reason="Epsilon weights not converted yet (see weights/README.md)")
def test_conformance_with_exact_moves():
    """vs random and self-play through mjagents.play_match; play_match passes agent.exact to env.step."""
    from mjagents import load_agent
    from mjagents.testing import check_agent

    holder = {}

    def make():
        holder["a"] = load_agent("epsilon_prism")
        return holder["a"]

    check_agent(make, n_walls=1, slots=8)
    s = holder["a"].stats
    assert s["fallback"] == 0 and s["inexact"] == 0 and s["move_mismatch"] == 0
    assert s["moves_checked"] > 0


@pytest.mark.skipif(not _has_safetensors(), reason="Epsilon weights not converted yet (see weights/README.md)")
def test_seat_bot_local_game():
    from mjagents_epsilon_prism import make_seat_bot
    from mjagents_epsilon_prism.seat_bot import test_local

    bot = make_seat_bot()
    try:
        scores, ranks, _ = test_local(bot, seed=3)
    finally:
        bot.close()
    assert sorted(ranks) == [1, 2, 3, 4]
    assert bot.stats["unmatched"] == 0 and bot.stats["inexact"] == 0


def test_native_cuda_max_input_bytes():
    """Verify _max_input_bytes accounts for 4 seats/row and 34 tiles/row matching pack_blocks_into."""
    from mjagents_epsilon_prism.cuda_native import _align256, _max_input_bytes, SECTION_ELEM_BYTES

    # Exact v760 section widths from tables.json.
    widths = (21, 1, 21, 2, 18, 12, 1, 9, 18, 6, 39, 8, 6, 10, 7)
    unit_bytes = tuple(w * eb for w, eb in zip(widths, SECTION_ELEM_BYTES))
    r, e, t, a = 1, 110, 192, 32
    expected = 0
    for c, ub in zip((r, r, 4 * r, 4 * r, 34 * r, e, e, 39 * r + e, t, t, t, t, a, a, r), unit_bytes):
        expected = _align256(expected) + c * ub
    assert _max_input_bytes(r, e, t, a, unit_bytes) == _align256(expected)
    # 1 extra row must reserve >= 4*seat + 34*tile bytes beyond the 1-row-per-section mistake.
    assert _max_input_bytes(1, 0, 0, 0, unit_bytes) >= 4 * 21 + 4 * 4 + 34 * 18


def test_native_cuda_arg_validation():
    from mjagents_epsilon_prism.vecenv import EpsilonVecEnvAgent

    with pytest.raises(ValueError, match="CUDA device"):
        EpsilonVecEnvAgent(device="cpu", backend="cuda-native")
    with pytest.raises(ValueError, match="agent"):
        EpsilonVecEnvAgent(device="cuda", backend="cuda-native", agent=object())
    with pytest.raises(ValueError, match="native=True"):
        EpsilonVecEnvAgent(device="cuda", backend="cuda-native", native=False)
    with pytest.raises(ValueError, match="encode_threads"):
        EpsilonVecEnvAgent(device="cuda", backend="cuda-native", encode_threads=-1)


@pytest.mark.skipif(not _has_native_cuda(), reason="native CUDA library or .pack.json not built yet")
def test_native_cuda_conformance_with_exact_moves():
    from mjagents import load_agent
    from mjagents.testing import check_agent

    holder = {}

    def make():
        holder["a"] = load_agent("epsilon_prism", device="cuda", backend="cuda-native", batch_size=256, cuda_lanes=2)
        return holder["a"]

    check_agent(make, n_walls=1, slots=8)
    s = holder["a"].stats
    assert s["fallback"] == 0 and s["inexact"] == 0 and s["move_mismatch"] == 0
    assert s["moves_checked"] > 0


@pytest.mark.skipif(
    not (_has_native_cuda() and _has_safetensors()),
    reason="native CUDA library/pack or safetensors weights not available",
)
def test_native_cuda_bf16_parity_and_argmax():
    """Compare native CUDA BF16 action scores and sync_argmax against PyTorch CPU FP32."""
    torch = pytest.importorskip("torch")
    import ctypes
    import epsilon_rs
    import riichienv_ext as X
    from mjagents_epsilon_prism.batch import collate_view
    from mjagents_epsilon_prism.cuda_native import NativeCudaAgent
    from mjagents_epsilon_prism.encoded import View
    from mjagents_epsilon_prism.model import EpsilonPrism
    from mjagents_epsilon_prism.service import EpsilonService

    pt = EpsilonPrism.load(device="cpu").eval()
    svc = EpsilonService(backend="rust")
    env = X.VecEnv(32, np.arange(32, dtype=np.uint64))
    ref_rs = epsilon_rs.NativeAgent(False, 1)
    cmp_rs = epsilon_rs.NativeAgent(False, 1)
    fields = epsilon_rs.NativeAgent.poll_fields()
    max_abs, total_abs, total_n, rows_total = 0.0, 0.0, 0, 0

    try:
        with NativeCudaAgent(device=0, max_batch=64, lanes=1) as cuda_agent:
            lane = cuda_agent.lanes[0]
            # Verify GreedyPlayer tie / NaN-at-0 rules and row_actions <= 0 guard.
            synth = (ctypes.c_float * 7)(float("nan"), 9.0, 1.0, 2.0, 2.0, -5.0, -5.0)
            ctypes.memmove(int(lane.scores_buf.value), synth, ctypes.sizeof(synth))
            first = (ctypes.c_int32 * 3)(0, 2, 5)
            counts = (ctypes.c_int32 * 3)(2, 3, 2)
            out_p = (ctypes.c_int32 * 3)(-1, -1, -1)
            assert cuda_agent.lib.prism_plan_sync_argmax(
                lane.stream, lane.scores_buf, first, counts, 3, out_p, cuda_agent.err, len(cuda_agent.err)
            ) == 0
            assert list(out_p) == [0, 1, 0]
            bad = (ctypes.c_int32 * 1)(0)
            assert cuda_agent.lib.prism_plan_sync_argmax(
                lane.stream, lane.scores_buf, first, bad, 1, out_p, cuda_agent.err, len(cuda_agent.err)
            ) != 0

            for _ in range(15):
                poll = env.poll(False)
                if poll["all_done"]:
                    break
                ctrl = np.ones((32, 4), bool)
                arrays = [np.ascontiguousarray(ctrl if n == "controlled" else poll[n], np.dtype("<" + dt)) for n, dt in fields]
                n1 = ref_rs.observe_bufs(arrays)
                n2 = cmp_rs.observe_bufs(arrays)
                assert n1 == n2
                picks = []
                for i0 in range(0, n1, 64):
                    i1 = min(i0 + 64, n1)
                    raw_blk, n_rows = ref_rs.encode(i0, i1)
                    cu_scores, cu_first, cu_cnt = cuda_agent.eval_packed_scores(cmp_rs, i0, i1)
                    if n_rows == 0:
                        assert not cu_scores
                        continue
                    b = collate_view(View(svc._shard, None, raw_blk, raw=True), 0, n_rows)
                    with torch.no_grad():
                        pt_ragged = pt(b)["scores_ragged"]
                    pt_scores = np.concatenate([t.cpu().numpy() for t in pt_ragged])
                    cu_arr = np.asarray(cu_scores, dtype=np.float32)
                    assert cu_arr.shape == pt_scores.shape
                    diff = np.abs(cu_arr - pt_scores)
                    max_abs = max(max_abs, float(diff.max()))
                    total_abs += float(diff.sum())
                    total_n += int(diff.size)
                    for r in range(n_rows):
                        lane.row_first[r] = cu_first[r]
                        lane.row_counts[r] = cu_cnt[r]
                    rc = cuda_agent.lib.prism_plan_sync_argmax(
                        lane.stream, lane.scores_buf, lane.row_first, lane.row_counts,
                        n_rows, lane.picks, cuda_agent.err, len(cuda_agent.err),
                    )
                    assert rc == 0
                    for r in range(n_rows):
                        a0, na = int(cu_first[r]), int(cu_cnt[r])
                        pt_s = pt_scores[a0:a0 + na]
                        pt_p = int(np.argmax(pt_s))
                        cu_p = int(lane.picks[r])
                        if cu_p != pt_p:
                            gap = float(pt_s[pt_p] - pt_s[cu_p])
                            assert gap <= 2e-3, f"argmax mismatch with large FP32 gap={gap}"
                        picks.append(pt_p)
                    rows_total += n_rows
                if n1:
                    ref_rs.finish(picks)
                    cmp_rs.finish(picks)
                env.step(np.frombuffer(ref_rs.out(), "<i2").copy(), exact=np.frombuffer(ref_rs.exact(), "<i4").copy())
    finally:
        svc.close()

    assert rows_total > 0 and total_n > 0
    assert max_abs <= 2e-3, f"max_abs={max_abs}"
    assert (total_abs / total_n) <= 2e-4, f"mean_abs={total_abs / total_n}"
