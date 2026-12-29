# SPDX-License-Identifier: MIT
"""The native Miai agent (Rust encoder + PyTorch network) on riichienv_ext.VecEnv and against the oracle fixtures.

* ``test_conformance_with_exact_moves``: vs random and self-play through ``check_agent`` (``play_match`` passes ``agent.exact`` to
  ``env.step``): no fallbacks / inexact answers / move mismatches / windows without a frame.
* ``test_fixture_replay_picks_oracle_actions``: the agent's stream machinery replays recorded streams and picks the
  recorded move on every decision (``MIAI_REPLAY_FULL=1`` for all 94 streams, default: one game + the hand-made ones).
* ``test_direct_path_matches_dict_path``: the default path (``miai_rs.MikiriSeats``) gives the dict path's answers.
* ``test_outcome_rows``: ``value`` / ``temperature`` stand on the rows they belong to, on both paths.
* ``test_lanes``: two pools of games taking turns play the games one pool plays.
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
from mjagents_miai.model import DEFAULT_WEIGHTS, PACKAGE_DIR, Outcome  # noqa: E402
from mjagents_miai.vecenv import MiaiVecEnvAgent, find_entry, resolve_weights  # noqa: E402

ORACLE_WEIGHTS = PACKAGE_DIR / "weights" / "riichi-4p-2612.safetensors"   # the release the fixtures were recorded with
if not DEFAULT_WEIGHTS.exists():
    pytest.skip("Mikiri weights absent (weights/README.md)", allow_module_level=True)

torch.set_num_threads(4)


def norm_move(mv: dict) -> tuple:
    return (mv.get("type"), mv.get("actor"), mv.get("target"), mv.get("pai"),
            None if mv.get("tsumogiri") is None else bool(mv["tsumogiri"]), tuple(sorted(mv.get("consumed") or ())))


def test_resolve_weights():
    assert resolve_weights(None) == (DEFAULT_WEIGHTS, "B")
    assert resolve_weights("4p-H")[0].name == "riichi-4p-H-2612.safetensors" and resolve_weights("4p-H")[1] == "H"
    hard = PACKAGE_DIR / "weights" / "riichi-4p-H-2612.safetensors"
    assert resolve_weights(str(hard)) == (str(hard), "H")             # a path: the bot follows the file's release
    with pytest.raises(FileNotFoundError):
        resolve_weights("x.safetensors")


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


class HashNet:
    """Stands in for the network: pseudo-random logits from every frame the stream has had since its last reset, so that
    a lost, reordered or changed frame changes the moves. Fast, and plays every kind of move."""

    spec = {"keys": 39, "slots": 72, "actions": 684}

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.a = torch.randint(1, 1 << 20, (39 * 72,), generator=g)
        self.b = torch.randint(1, 1 << 20, (684,), generator=g)
        fam = torch.arange(684) % 20
        self.bias = 300 * ((fam >= 4) & (fam <= 8)) + 2000 * ((fam == 9) | (fam == 10))    # riichi and kans; wins
        self.bias[680:] = 0

    def new_cache(self, n):
        from types import SimpleNamespace
        return SimpleNamespace(n_streams=n, kv=[], pos=torch.zeros(n, dtype=torch.long))

    outcome = False      # True: ``value`` is that history's hash, ``temperature`` its negative

    def step(self, cells, cache, idx, reset, mask):
        assert cells.dtype == torch.long and reset.dtype == torch.bool and len(set(idx.tolist())) == len(idx)
        h = torch.where(reset, 0, cache.pos[idx]) * 31 + (cells.reshape(len(idx), -1) * self.a).sum(1)
        cache.pos[idx] = h = h % 1_000_003
        logits = torch.where(mask.bool(), (h[:, None] * self.b % 1009 + self.bias).float(), -1e9)
        return (logits, Outcome(h.float(), -h.float(), None)) if self.outcome else logits


def _hash_agent(**kw):
    a = MiaiVecEnvAgent(device="cpu", strict=True, **kw)
    a.net = a._shared.net = HashNet()
    a.net.outcome = a.outcome
    return a


COUNTS = ("decisions", "asked", "forced", "fallback", "inexact", "no_window", "kan_select", "forced_disagree",
          "forced_no_frame", "moves_checked", "move_mismatch", "frames", "forwards", "new_games")


@pytest.mark.parametrize("threads", [1, 3])
def test_direct_path_matches_dict_path(threads):
    from mjagents import default_env_factory, play_match

    ref, new = _hash_agent(json=True), _hash_agent(threads=threads)

    class Both:
        def act(self, poll):
            # some seats belong to nobody we ask: they must stay unanswered on both paths
            ref.controlled = new.controlled = self.controlled
            a, b = ref.act(poll), new.act(poll)
            assert a.dtype == b.dtype and np.array_equal(a, b)
            assert np.array_equal(ref.exact, new.exact) and new.exact.dtype == ref.exact.dtype
            self.exact = new.exact
            return b

    from mjagents.baseline import RandomAgent
    play_match(default_env_factory(), {"both": Both(), "random": RandomAgent(seed=3)}, "1v3", 8, seed=5, slots=16)
    ref.reset(), new.reset()
    play_match(default_env_factory(), {"both": Both()}, [["both"] * 4], 40, seed=50, slots=20)
    assert {k: ref.stats[k] for k in COUNTS} == {k: new.stats[k] for k in COUNTS}
    assert new.stats["moves_checked"] > 1000 and new.stats["fallback"] == 0


def test_outcome_rows():
    from mjagents import default_env_factory, play_match

    plain, ref, new = _hash_agent(), _hash_agent(json=True, outcome=True), _hash_agent(outcome=True)
    n = {"value": 0, "none": 0, "other": 0}

    class All:
        def act(self, poll):
            for a in (plain, ref, new):
                a.controlled = self.controlled
            out = [a.act(poll) for a in (plain, ref, new)]
            assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])
            assert np.array_equal(plain.exact, new.exact) and plain.value is None and plain.temperature is None
            assert new.value.dtype == np.float32 and new.value.shape == out[0].shape
            assert np.array_equal(ref.value, new.value, equal_nan=True) and np.array_equal(-new.value, new.temperature, equal_nan=True)
            mine, known = out[0] >= 0, ~np.isnan(new.value)
            assert not known[~mine].any()
            n["value"] += int(known.sum())
            n["none"] += int((mine & ~known).sum())      # the discards of our riichis
            n["other"] += int((~mine).sum())
            self.exact = new.exact
            return out[0]

    from mjagents.baseline import RandomAgent
    play_match(default_env_factory(), {"all": All(), "random": RandomAgent(seed=3)}, "1v3", 8, seed=5, slots=16)
    assert n["value"] > 1000 and n["other"] > 1000 and 0 < n["none"] < 0.1 * n["value"]
    assert n["none"] == new.stats["asked"] + new.stats["forced"] - n["value"]


@pytest.mark.parametrize("json", [False, True])
def test_lanes(json):
    from mjagents import default_env_factory, play_match

    def games(lanes):
        a = _hash_agent(json=json)
        for k in range(1, lanes):
            assert a.lane(k).net is a.net
        r = play_match(default_env_factory(), {"miai": a}, [["miai"] * 4], 12, seed=9, slots=6, lanes=lanes)
        return r.scores, sum(a.lane(k).stats["decisions"] for k in range(lanes))

    (one, n1), (two, n2) = games(1), games(3)
    assert np.array_equal(one, two) and n1 == n2


def test_submit_checks():
    from mjagents import default_env_factory

    a, env = _hash_agent(), default_env_factory()(2, [1, 2])
    p = env.poll()
    a.submit(p)
    with pytest.raises(RuntimeError, match="submit"):
        a.submit(p)
    with pytest.raises(RuntimeError, match="another poll"):
        a.act(dict(p))
    a.reset()
    a.act(p)
    with pytest.raises(ValueError, match="reset"):
        a.act(default_env_factory()(3, [1, 2, 3]).poll())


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


@pytest.mark.skipif(not STREAMS or not ORACLE_WEIGHTS.exists(), reason="v2612 weights or data/miai_oracle fixtures absent")
def test_fixture_replay_picks_oracle_actions():
    full = os.environ.get("MIAI_REPLAY_FULL") == "1"
    games = [p for p in oracle.list_streams() if full or p.name.startswith("g000_")]
    hand = oracle.list_streams(handmade=True)
    agent = MiaiVecEnvAgent(device="cpu", weights=ORACLE_WEIGHTS)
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
