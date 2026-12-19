# SPDX-License-Identifier: MIT
"""The native Miai agent (Rust encoder + PyTorch network) on riichienv_ext.VecEnv and against the oracle fixtures.

* ``test_conformance_with_exact_moves``: vs random and self-play through ``check_agent`` (``play_match`` passes ``agent.exact`` to
  ``env.step``): no fallbacks / inexact answers / move mismatches / windows without a frame.
* ``test_fixture_replay_picks_oracle_actions``: the agent's stream machinery replays recorded streams and picks the
  recorded move on every decision (``MIAI_REPLAY_FULL=1`` for all 94 streams, default: one game + the hand-made ones).
* ``test_find_entry``: the MJAI move -> engine legal entry mapping (red fives, tsumogiri, kans).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("miai_rs")
pytest.importorskip("riichienv_ext")

from mjagents_miai import oracle  # noqa: E402
from mjagents_miai.model import DEFAULT_WEIGHTS  # noqa: E402
from mjagents_miai.vecenv import MiaiVecEnvAgent, find_entry, resolve_weights  # noqa: E402

if not DEFAULT_WEIGHTS.exists():
    pytest.skip("Mikiri weights absent (weights/README.md)", allow_module_level=True)

torch.set_num_threads(4)


def norm_move(mv: dict) -> tuple:
    return (mv.get("type"), mv.get("actor"), mv.get("target"), mv.get("pai"),
            None if mv.get("tsumogiri") is None else bool(mv["tsumogiri"]), tuple(sorted(mv.get("consumed") or ())))


def test_resolve_weights():
    assert resolve_weights(None) == (DEFAULT_WEIGHTS, "B")
    assert resolve_weights("4p-H")[0].name == "riichi-4p-H-2612.safetensors" and resolve_weights("4p-H")[1] == "H"
    assert resolve_weights("x.safetensors") == ("x.safetensors", "B")


def _legal(entries):
    """entries: (type, tile136, consumed136 (padded with 255), tsumogiri) -> the poll's leg_* lists."""
    lt = [e[0] for e in entries]
    ltile = [e[1] for e in entries]
    lcons = [list(e[2]) + [255] * (4 - len(e[2])) for e in entries]
    lts = [e[3] for e in entries]
    return len(entries), lt, ltile, lcons, lts


def test_find_entry():
    D, CHI, PON, DMK, RON, RIICHI, TSUMO, PASS, ANK, KAK, KYU = range(11)
    # discards: red 5m (136-id 16) vs plain 5m (17), tsumogiri vs tedashi of 1m (0)
    n, lt, ltile, lcons, lts = _legal([(D, 16, [], False), (D, 17, [], False), (D, 0, [], False), (D, 1, [], True),
                                       (RIICHI, 255, [], False)])
    f = lambda mv: find_entry(mv, 0, n, lt, ltile, lcons, lts)  # noqa: E731
    assert f({"type": "dahai", "pai": "5mr", "tsumogiri": False}) == 0
    assert f({"type": "dahai", "pai": "5m", "tsumogiri": False}) == 1
    assert f({"type": "dahai", "pai": "1m", "tsumogiri": False}) == 2
    assert f({"type": "dahai", "pai": "1m", "tsumogiri": True}) == 3
    assert f({"type": "dahai", "pai": "9m", "tsumogiri": True}) is None
    assert f({"type": "reach", "actor": 0}) == 4
    # calls: pon of 5p (res 53) with red (52) + plain (54) or two plain; chi
    n, lt, ltile, lcons, lts = _legal([(PON, 53, [52, 54], False), (PON, 53, [54, 55], False), (CHI, 4, [8, 12], False),
                                       (PASS, 255, [], False)])
    f = lambda mv: find_entry(mv, 0, n, lt, ltile, lcons, lts)  # noqa: E731
    assert f({"type": "pon", "pai": "5p", "consumed": ["5p", "5pr"]}) == 0
    assert f({"type": "pon", "pai": "5p", "consumed": ["5p", "5p"]}) == 1
    assert f({"type": "chi", "pai": "2m", "consumed": ["3m", "4m"]}) == 2
    assert f({"type": "none"}) == 3
    # kans by kind, wins by type
    n, lt, ltile, lcons, lts = _legal([(ANK, 255, [12, 13, 14, 15], False), (KAK, 20, [], False), (TSUMO, 255, [], False)])
    f = lambda mv: find_entry(mv, 0, n, lt, ltile, lcons, lts)  # noqa: E731
    assert f({"type": "ankan", "consumed": ["4m", "4m", "4m", "4m"]}) == 0
    assert f({"type": "kakan", "pai": "6m", "consumed": ["6m"] * 3}) == 1
    assert f({"type": "hora"}) == 2
    assert f({"type": "ryukyoku"}) is None
    # an offset window
    assert find_entry({"type": "hora"}, 2, 3, lt, ltile, lcons, lts) == 0


def test_conformance_with_exact_moves():
    from mjagents import load_agent
    from mjagents.testing import check_agent

    holder = {}

    def make():
        holder["a"] = load_agent("miai", device="cpu")
        return holder["a"]

    check_agent(make, n_walls=1, slots=8)
    s = holder["a"].stats
    assert s["fallback"] == 0 and s["inexact"] == 0 and s["move_mismatch"] == 0 and s["no_window"] == 0
    assert s["kan_select"] == 0 and s["forced_disagree"] == 0
    assert s["moves_checked"] > 0 and s["asked"] > 0


# --------------------------------------------------------------------------------------------- fixture replay
STREAMS = (oracle.list_streams() + oracle.list_streams(handmade=True)) if oracle.OracleDir.exists() else []


def _replay(paths, agent):
    """Replay recorded streams through the agent's stream machinery (one slot each, lock-step rounds): between two
    acted events the new events are fed, the frames run through the network, and the pick is compared with the
    recorded reply."""
    import miai_rs
    from mjagents_miai.vecenv import _Stream

    streams = [oracle.load_stream(p) for p in paths]
    agent._ensure_cache(len(streams))
    sts = [_Stream(s.seat, i, miai_rs.MikiriEncoder(s.seat, s.bot)) for i, s in enumerate(streams)]
    pos = [0] * len(streams)
    n_dec = 0
    while any(pos[i] < len(streams[i].events) for i in range(len(streams))):
        todo = []
        for i, s in enumerate(streams):
            if pos[i] >= len(s.events):
                continue
            j = pos[i]
            while j < len(s.events) and not s.session[j]["acted"]:
                j += 1
            j = min(j, len(s.events) - 1)
            todo.append((i, j))
        agent._feed_all([(sts[i], streams[i].events[pos[i]:j + 1]) for i, j in todo])
        agent._forward([sts[i] for i, _ in todo if sts[i].frames])
        for i, j in todo:
            s, st = streams[i], sts[i]
            rec = s.session[j]
            if rec["acted"]:
                mv = agent._pick(st)
                assert mv is not None, f"{s.name} event {j}: recorded decision without a window"
                assert norm_move(mv) == norm_move(rec["reply"]), f"{s.name} event {j}: {mv} != {rec['reply']}"
                n_dec += 1
            pos[i] = j + 1
    return n_dec


@pytest.mark.skipif(not STREAMS, reason="data/miai_oracle fixtures absent")
def test_fixture_replay_picks_oracle_actions():
    full = os.environ.get("MIAI_REPLAY_FULL") == "1"
    games = [p for p in oracle.list_streams() if full or p.name.startswith("g000_")]
    hand = oracle.list_streams(handmade=True)
    agent = MiaiVecEnvAgent(device="cpu")
    n = 0
    for grp in (games, hand):
        for k in range(0, len(grp), 8):
            n += _replay(grp[k:k + 8], agent)
    print(f"replayed {n} decisions")
    assert n > 0


def test_no_cpp_dependency():
    """Nothing committed (the package and its tests) may import ctypes, the mikiri binding or anything under vendor/."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bad = re.compile(r"^\s*(import ctypes|from ctypes|import mikiri|from mikiri|import engine\b|from engine\b)", re.M)
    for f in [*root.glob("src/**/*.py"), *root.glob("tests/*.py")]:
        assert not bad.search(f.read_text(encoding="utf-8")), f"{f} depends on the C++ engine"
