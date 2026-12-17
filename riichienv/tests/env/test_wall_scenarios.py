# SPDX-License-Identifier: Apache-2.0
"""Deterministic rounds: live draw order, haitei, kans and the dead wall."""

import pytest

from riichienv import ActionType, RemainingWall, RiichiEnv, WallLayout, round_wall

from .wall_helpers import PER_ROUND
from .wall_scenarios import make_layout, mjai, of_type, scripted_policy, start


def run(env, obs, policy, limit=1000):
    for _ in range(limit):
        if env.done():
            return
        obs = env.step(policy(env, obs))
    raise AssertionError("round did not end")


def test_live_draws_come_out_in_layout_order_until_haitei():
    layout = WallLayout.from_permutation(round_wall(3, 0, 1, 0))
    env, obs = start(layout, PER_ROUND)
    run(env, obs, scripted_policy(lambda *_: None))
    log = env.mjai_log
    draws = [e["pai"] for e in log if e["type"] == "tsumo"]
    assert draws == [mjai(t) for t in layout.live]  # all 70, in order; the last is the haitei draw
    ryukyoku = next(e for e in log if e["type"] == "ryukyoku")
    assert ryukyoku["reason"] == "exhaustive_draw"
    # The draw order is also the order of the events: the exhaustive draw follows the last tsumo.
    last_tsumo = max(i for i, e in enumerate(log) if e["type"] == "tsumo")
    assert log[last_tsumo]["pai"] == mjai(layout.live[69])
    assert log.index(ryukyoku) > last_tsumo
    assert env.get_remaining_wall().live == []


KAN_HANDS = [
    "1m 1m 1m 1m 2m 2m 2m 2m 3m 3m 3m 3m 4m",  # seat 0 can make 3 kans at once, 4m is the fourth
    "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
    "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
    "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
]


def kan_round():
    # live[0] = 4m, rinshan = 4m, 4m, then two fillers; the three 4m make the fourth kan.
    return make_layout(KAN_HANDS, live_head="4m", rinshan_head="4m 4m 9m E", dora_head="5s 6s 7s 8s 9s")


def kan_policy(env, pid, legals):
    if pid == 0:
        kans = of_type(legals, ActionType.ANKAN)
        if kans:
            return kans[0]
    return None


def test_four_kans_by_one_player_shift_the_dead_wall():
    layout = kan_round()
    env, obs = start(layout)
    snaps = [(0, env.get_remaining_wall())]
    policy = scripted_policy(kan_policy)
    n_kans = 0
    while not env.done() and n_kans < 4:
        obs = env.step(policy(env, obs))
        k = sum(e["type"] == "ankan" for e in env.mjai_log)
        if k > n_kans:
            n_kans = k
            snaps.append((k, env.get_remaining_wall()))
    assert n_kans == 4
    log = env.mjai_log
    kan_at = [i for i, e in enumerate(log) if e["type"] == "ankan"]
    # Each kan is followed by the next rinshan tile of the layout, in order.
    rinshan = [next(e for e in log[i + 1 :] if e["type"] == "tsumo")["pai"] for i in kan_at]
    assert rinshan == [mjai(t) for t in layout.rinshan]
    # Each kan reveals the next dora indicator.
    doras = [e["dora_marker"] for e in log if e["type"] == "dora"]
    assert doras == [mjai(t) for t in layout.dora_ind[1:5]]
    for k, rem in snaps:
        # k rinshan draws are gone; no live tile was drawn after the first, however many kans.
        assert rem.rinshan == layout.rinshan[k:]
        assert rem.live == layout.live[1:]
        assert rem.dora_ind == layout.dora_ind[1 + k :]
        assert rem.ura_ind == layout.ura_ind
    # The round goes on after the fourth kan; only live[1:66] can be drawn now (4 tiles went to the dead wall).
    run(env, obs, policy)
    log = env.mjai_log
    live_draws = [e["pai"] for e in log if e["type"] == "tsumo"][1 + 4 :]
    assert live_draws == [mjai(t) for t in layout.live[1:66]]
    assert next(e for e in log if e["type"] == "ryukyoku")["reason"] == "exhaustive_draw"


def test_two_kans_leave_two_fewer_live_draws():
    layout = kan_round()
    env, obs = start(layout)
    taken = {"n": 0}

    def two_kans(env, pid, legals):
        kans = of_type(legals, ActionType.ANKAN)
        if pid == 0 and kans and taken["n"] < 2:
            taken["n"] += 1
            return kans[0]
        return None

    run(env, obs, scripted_policy(two_kans))
    log = env.mjai_log
    assert taken["n"] == 2
    live_draws = [e["pai"] for e in log if e["type"] == "tsumo"]
    assert len(live_draws) == 70 - 2 + 2  # 68 live draws plus 2 rinshan draws
    assert live_draws[:1] == [mjai(layout.live[0])]


# --- resume at every boundary of hand-built rounds ------------------------------------------------


def remaining_after(prefix, layout):
    """The wall left after the events of `prefix`, read off the layout."""
    live = rinshan = 0
    doras = 1
    after_kan = False
    for e in prefix:
        t = e["type"]
        if t == "tsumo":
            rinshan += after_kan
            live += not after_kan
            after_kan = False
        elif t == "dahai":
            after_kan = False
        elif t in ("ankan", "kakan", "daiminkan"):
            after_kan = True
        elif t == "dora":
            doras += 1
    return RemainingWall(layout.live[live:], layout.rinshan[rinshan:], layout.dora_ind[doras:], layout.ura_ind)


def resume_at_every_prefix(env, layout, policy):
    """Resume from each prefix of the round's events and play on; the round must come out the same."""
    full = env.mjai_log
    first = next(i for i, e in enumerate(full) if e["type"] == "start_kyoku")
    resumed = []
    for n in range(first + 1, len(full) + 1):
        prefix = full[:n]
        env2 = RiichiEnv(game_mode=0, seed=1)
        rem = remaining_after(prefix, layout)
        if prefix[-1]["type"] in ("hora", "ryukyoku", "end_kyoku", "end_game"):
            with pytest.raises(ValueError, match="nothing to resume"):
                env2.start_from_events(prefix, rem)
            continue
        try:
            obs2 = env2.start_from_events(prefix, rem)
        except ValueError as err:
            # Only a kan dora that the next action reveals has no state to stop at.
            assert prefix[-1]["type"] == "dora" and "no action has caused" in str(err), (n, err)
            continue
        got = env2.mjai_log
        assert got[1 : n if len(got) >= n else len(got)] == full[1 : len(got) if len(got) < n else n], n
        assert got[1:] == full[1 : len(got)], n
        run(env2, obs2, policy)
        assert env2.mjai_log[1:] == full[1:], n
        resumed.append(n)
    return resumed


def chankan_round(double):
    seat0 = "1m 1m 2p 4p 6p 8p 1s 3s 5s 7s 9s N W"
    seat1 = "1m 2p 4p 6p 8p 1s 3s 5s 7s 9s S E F"
    seat2 = "2m 3m 4p 5p 6p 7s 8s 9s S S S 7m 7m"
    seat3 = "2m 3m 4s 5s 6s 7p 8p 9p W W W 5p 5p" if double else "2p 4p 6p 8p 1s 3s 7s 9s C C 7m 9m 9m"
    return make_layout([seat0, seat1, seat2, seat3], live_head="P C F N N 1m")


def chankan_policy(env, pid, legals):
    for kind in (ActionType.RON, ActionType.KAKAN, ActionType.PON):
        acts = of_type(legals, kind)
        if acts and (kind != ActionType.PON or pid == 0):
            return acts[0]
    if pid == 1 and env.hands[1].count(env.hands[1][0]) and any(t // 4 == 0 for t in env.hands[1]):
        # Seat 1 gives away its 1m.
        discards = [a for a in of_type(legals, ActionType.DISCARD) if a.tile // 4 == 0]
        if discards:
            return discards[0]
    return None


@pytest.mark.parametrize("double", [False, True])
def test_resume_at_a_chankan_window(double):
    layout = chankan_round(double)
    env, obs = start(layout)
    policy = scripted_policy(chankan_policy)
    run(env, obs, policy)
    types = [e["type"] for e in env.mjai_log]
    k = types.index("kakan")
    assert types[k + 1 : k + 1 + (2 if double else 1)] == ["hora"] * (2 if double else 1)
    assert env.mjai_log[k + 1]["actor"] == 2 and env.mjai_log[k + 1]["target"] == 0
    assert types[k + 1 + (2 if double else 1)] != "hora"
    n = resume_at_every_prefix(env, layout, policy)
    assert k + 1 in n  # the prefix that ends at the kakan, with the window open


def riichi_round():
    seat0 = "1m 2m 3m 4p 5p 6p 7s 8s 9s E E E S"
    junk = "2p 4p 6p 8p 1s 3s 5s 7s 9s N W C F"
    return make_layout([seat0, junk, "2p 4p 6p 8p 1s 3s 5s 7s 9s N W C F", "1p 3p 5p 7p 9p 2s 4s 6s 8s 9m 9m 7m 7m"], live_head="P")


def test_resume_at_riichi_boundaries():
    layout = riichi_round()
    env, obs = start(layout)

    def riichi(env, pid, legals):
        acts = of_type(legals, ActionType.RIICHI)
        return acts[0] if pid == 0 and acts else None

    policy = scripted_policy(riichi)
    run(env, obs, policy)
    types = [e["type"] for e in env.mjai_log]
    r = types.index("reach")
    assert types[r : r + 3] == ["reach", "dahai", "reach_accepted"]
    n = resume_at_every_prefix(env, layout, policy)
    # Prefixes that end at the announcement, the discard and the acceptance.
    assert {r + 1, r + 2, r + 3} <= set(n)


def test_resume_at_a_plain_discard_double_ron_window():
    junk0 = "2p 4p 6p 8p 1s 3s 5s 7s 9s N W S E"
    junk1 = "2p 4p 6p 8p 1s 3s 5s 7s 9s N W C E"
    seat2 = "2m 3m 4p 5p 6p 7s 8s 9s P P P 7m 7m"  # waits on 1m/4m, haku is the yaku
    seat3 = "2m 3m 4s 5s 6s 7p 8p 9p F F F 5p 5p"  # same wait, hatsu is the yaku
    layout = make_layout([junk0, junk1, seat2, seat3], live_head="1m")
    env, obs = start(layout)

    def ron(env, pid, legals):
        acts = of_type(legals, ActionType.RON)
        return acts[0] if acts else None

    policy = scripted_policy(ron)
    run(env, obs, policy)
    types = [e["type"] for e in env.mjai_log]
    d = types.index("dahai")
    assert types[d + 1 : d + 3] == ["hora", "hora"]
    assert {e["actor"] for e in env.mjai_log[d + 1 : d + 3]} == {2, 3}
    assert all(e["target"] == 0 for e in env.mjai_log[d + 1 : d + 3])
    n = resume_at_every_prefix(env, layout, policy)
    assert d + 1 in n  # the prefix that ends at the discard, with both rons still open
