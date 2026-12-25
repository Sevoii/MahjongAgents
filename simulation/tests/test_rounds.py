# SPDX-License-Identifier: MIT
"""Round simulation from starting conditions."""
import csv

import numpy as np
import pytest

from mjagents.baseline import RandomAgent
from mjsim.rounds import RoundSimResult, StartConditions, compare, main, simulate_rounds, t_pvalue
from mjsim.tiles import id_name

START = dict(round="S3", honba=2, kyotaku=1, scores=[30000, 20000, 24000, 25000],
             hands={0: "123m", 2: "234567m340p678s5z"}, draws={2: "5z1m", 3: "9s"}, dora_indicator="4p")


class Probe(RandomAgent):
    """Random play that records the first round of every new game from the omniscient stream."""
    needs_omniscient = True

    def __init__(self):
        super().__init__(seed=0)
        self.draws, self.live, self.ours, self.seat2 = [], {}, {}, []

    def act(self, p):
        eo = p["om_ev_offsets"]
        for g in range(len(p["new_game"])):
            for r in range(int(eo[g]), int(eo[g + 1])):
                t = int(p["om_ev_type"][r])
                if t == 0:
                    self.live[g] = {s: [] for s in range(4)}
                    self.draws.append(self.live[g])
                    self.ours[g] = []
                    self.seat2.append(self.ours[g])
                elif t == 14:
                    self.live.pop(g, None)
                    self.ours.pop(g, None)
                elif t in (3, 4, 5, 6, 7, 8, 10, 12) and g in self.ours and int(p["om_ev_actor"][r]) == 2:
                    self.ours[g].append((t, int(p["om_ev_pai"][r])))
                elif t == 2 and g in self.live:
                    self.live[g][int(p["om_ev_actor"][r])].append(int(p["om_ev_pai"][r]))
        return super().act(p)


def test_layout_keeps_fixed_tiles():
    s = StartConditions(**START)
    a, b = (s.layout(np.random.default_rng(i)) for i in range(2))
    for lay in (a, b):
        tiles = sum(lay["haipai"], []) + lay["live"] + lay["rinshan"] + lay["dora_ind"] + lay["ura_ind"]
        assert sorted(tiles) == list(range(136))
        assert [id_name(t) for t in lay["haipai"][0]] == "2m 3m 4m 5m 6m 7m 3p 4p 5pr 6s 7s 8s P".split()
        assert [id_name(t) for t in lay["haipai"][2][:3]] == ["1m", "2m", "3m"]   # seat 0 is West in S3
        assert [id_name(lay["live"][i]) for i in (0, 4, 1)] == ["P", "1m", "9s"]
        assert id_name(lay["dora_ind"][0]) == "4p"
    assert a["live"] != b["live"]


@pytest.mark.parametrize("bad", [dict(round="E5"), dict(hands={0: "12345678912345m"}), dict(hands={4: "1m"}),
                                 dict(hands={0: "11m"}, draws={1: "111m"}), dict(dora_indicator="12m"),
                                 dict(scores=[1, 2, 3]), dict(honba=-1), dict(honba=256), dict(dora_indicator=""),
                                 dict(discards={0: "1m"}), dict(hands={0: "0m"}, discards={0: "5m"}),
                                 dict(hands={0: "1m"}, draws={0: "2m3m"}, discards={0: "3m"}),
                                 dict(hands={0: "1m"}, discards={0: "1m1m"})])
def test_bad_conditions(bad):
    with pytest.raises(ValueError):
        StartConditions(**bad)


def test_rounds_follow_conditions_and_points_balance():
    n = 300
    probe = Probe()
    r = simulate_rounds(StartConditions(**START), probe, n, seed=1, slots=32, threads=2)
    # every point is accounted for: the stick on the table goes to a winner, riichi sticks stay on it in a draw
    want = np.where(r.drawn, -1000 * r.riichi.sum(axis=1), 1000)
    assert (r.deltas.sum(axis=1) == want).all()
    assert (r.won.any(axis=1) ^ r.drawn).all()
    assert not (r.won & r.dealt_in).any()
    assert r.won.any() and r.drawn.any()
    # the fixed draws reach their seats although others call
    ours = [tuple(d[2][:2]) for d in probe.draws if len(d[2]) >= 2]
    assert len(probe.draws) == n and len(ours) > n // 2
    assert ours.count((31, 0)) > 0.9 * len(ours)      # P, 1m; the rest drew a kan replacement tile in between


def test_forced_discards():
    n = 200
    probe = Probe()
    r = simulate_rounds(StartConditions(**START, discards={2: "2m1m"}), probe, n, seed=1, slots=32, threads=2)
    assert r.forced.mean() > 0.8 and len(probe.seat2) == n
    # seat 2 does nothing but the two discards first (no call, riichi, kan or win)
    full = [x[:2] for x in probe.seat2 if len(x) >= 2]
    assert len(full) >= r.forced.sum() > 0 and all(x == [(3, 1), (3, 0)] for x in full)
    assert all(x in ([], [(3, 1)]) for x in probe.seat2 if len(x) < 2)


def test_walls_do_not_depend_on_slots():
    from mjagents import load_agent

    a, b = (simulate_rounds(StartConditions(), load_agent("first"), 40, seed=5, slots=k, threads=2) for k in (7, 40))
    assert (a.deltas == b.deltas).all()


def test_lanes_play_the_same_rounds():
    from mjagents import load_agent

    class Laned:
        def __init__(self):
            self.bot, self.lanes, self.polls = load_agent("first"), {}, 0

        def lane(self, k):
            return self.lanes.setdefault(k, Laned())

        def submit(self, p):
            self.last, self.polls = p, self.polls + 1

        def act(self, p):
            assert p is self.last
            return self.bot.act(p)

    top = Laned()
    one = simulate_rounds(StartConditions(), load_agent("first"), 41, seed=5, slots=9, threads=2)
    two = simulate_rounds(StartConditions(), top, 41, seed=5, slots=9, threads=2, lanes=2)
    assert (one.deltas == two.deltas).all() and (one.riichi == two.riichi).all()
    assert sorted(top.lanes) == [0, 1] and all(x.polls for x in top.lanes.values()) and not top.polls


def test_an_agent_with_lanes_can_be_used_again():
    """A second run on the same agent, with more slots, starts every lane anew; every answered poll is committed."""
    from mjagents import load_agent

    class Strict:
        def __init__(self):
            self.bot, self.lanes, self.games, self.open = load_agent("first"), {}, 0, False
            self.resets = 0

        def lane(self, k):
            return self if k == 0 else self.lanes.setdefault(k, Strict())

        def reset(self):
            self.games, self.open, self.resets = 0, False, self.resets + 1

        def submit(self, poll):
            assert not self.open, "the last answer was not committed"
            n = len(poll["new_game"])
            assert self.games in (0, n), "streams of an earlier run"
            self.games = n

        def act(self, poll):
            self.open = True
            return self.bot.act(poll)

        def commit(self, actions):
            assert self.open
            self.open = False

    agent = Strict()
    small = simulate_rounds(StartConditions(), agent, 40, seed=5, slots=6, threads=2, lanes=2)
    large = simulate_rounds(StartConditions(), agent, 40, seed=5, slots=16, threads=2, lanes=2)
    assert (small.deltas == large.deltas).all() and agent.resets == agent.lanes[1].resets == 2


def test_cli(tmp_path, capsys):
    out = tmp_path / "x" / "r.csv"
    main(["random", "-n", "20", "--round", "E2", "--hand", "1=19m19p19s1234567z", "--dora", "4p", "--out", str(out)])
    assert "20 rounds" in capsys.readouterr().out
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 20 and int(rows[0]["score0"]) == 25000 + int(rows[0]["delta0"])
    with pytest.raises(SystemExit):
        main(["random", "--hand", "1=1m", "--hand", "1=2m"])


def test_cli_compares_discards(tmp_path, capsys):
    args = ["first", "-n", "30", "--hand", "3=4506m344566789p", "--draw", "3=5s", "--out", str(tmp_path / "r.csv")]
    main([*args, "--discard", "3=9p,5m"])
    out = capsys.readouterr().out
    assert "H_α: EV 5m ≠ 9p" in out and "riichi%" not in out and (tmp_path / "r_9p.csv").exists() and (tmp_path / "r_5m.csv").exists()
    for bad in (["3=1z"], ["3=9p,"], ["3="], ["3=9p,9p"], ["3=9p", "--discard", "3=5m"]):
        with pytest.raises(SystemExit):
            main([*args, "--discard", *bad])


@pytest.mark.parametrize("t,df,p", [(2.228139, 10, 0.05), (-12.7062, 1, 0.05), (1.959964, 10**6, 0.05), (0, 5, 1), (39, 1, 0.01632),
                                    (0.99995, 1, 0.5), (60, 10**4, 0)])
def test_t_pvalue(t, df, p):
    assert t_pvalue(t, df) == pytest.approx(p, abs=1e-4)


def test_compare_numbers():
    z = np.zeros((4, 4), np.int32)
    a, b = z.copy(), z.copy()
    a[:, 3], b[:, 3] = [0, 0, 1000, 1000], [1000, 2000, 3000, 2000]     # b - a = 1000, 2000, 2000, 1000
    f = np.zeros(4, bool)
    make = lambda d: RoundSimResult(StartConditions(), d, d > 0, f, d < 0, d < 0, f, f, 1.0, ~f)
    out = compare({"9p": make(a), "5m": make(b)}, 3)
    assert "d=1500.00, s=288.68" in out and "p=0.0138" in out     # t = 5.196, df = 3
    assert "50.0%" in out and "100.0%" in out


def test_bad_bot_name():
    with pytest.raises(SystemExit):
        main(["nobody"])
