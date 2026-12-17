# SPDX-License-Identifier: Apache-2.0
"""GameRule.stable_wall: a seat's draws do not depend on what the other seats call."""

import random

import pytest

from riichienv import ActionType, GameRule, RemainingWall, RiichiEnv, SeedMode
from riichienv import convert as cvt

from .wall_helpers import make_policy, play

PLAIN = GameRule(seed_mode=SeedMode.PerRound)
STABLE = GameRule(seed_mode=SeedMode.PerRound, stable_wall=True)
KANS = {"ankan", "kakan", "daiminkan"}


def new_env(seed, rule=STABLE):
    env = RiichiEnv(game_mode=0, seed=0, rule=rule)
    return env, env.reset(seed=seed)


def agent_policy(styles):
    """`styles[seat]` is "pass" (discard, never call), "call" (pon / daiminkan / chi when possible)
    or "kan" (like "call", and also ankan / kakan). Nobody wins, so a round runs to the end of the wall."""

    def act(env, obs):
        actions = {}
        for pid, o in obs.items():
            legals = o.legal_actions()
            style = styles[pid]

            def first(*types, legals=legals):
                return next((a for t in types for a in legals if a.action_type == t), None)

            pick = None
            if style == "kan":
                pick = first(ActionType.ANKAN, ActionType.KAKAN)
            if pick is None and style in ("call", "kan"):
                pick = first(ActionType.DAIMINKAN, ActionType.PON, ActionType.CHI)
            if pick is None:
                pick = first(ActionType.DISCARD, ActionType.PASS)
            actions[pid] = pick
        return actions

    return act


def live_draws(log):
    """Live wall draws of each seat in order, as mjai tile strings."""
    draws = [[] for _ in range(4)]
    after_kan = False
    for e in log:
        t = e["type"]
        if t == "tsumo":
            if not after_kan:
                draws[e["actor"]].append(e["pai"])
            after_kan = False
        elif t == "dahai":
            after_kan = False
        elif t in KANS:
            after_kan = True
    return draws


def nominal_queues(env_layout, oya):
    live = env_layout.live
    return [[cvt.tid_to_mjai(t) for t in live[(s - oya) % 4 :: 4]] for s in range(4)]


def kans(log):
    return sum(e["type"] in KANS for e in log)


def run(seed, styles, rule=STABLE):
    env, obs = new_env(seed, rule)
    layout, oya = env.get_wall_layout(), env.oya
    play(env, obs, agent_policy(styles))
    return env, layout, oya


@pytest.mark.parametrize("seed", range(12))
def test_a_seats_draws_are_independent_of_the_other_seats_calls(seed):
    base, layout, oya = run(seed, ["pass"] * 4)
    queues = nominal_queues(layout, oya)
    assert live_draws(base.mjai_log) == queues  # nobody calls: the plain order
    for caller in range(4):
        styles = ["pass"] * 4
        styles[caller] = "kan"
        env, _, _ = run(seed, styles)
        log = env.mjai_log
        draws = live_draws(log)
        assert sum(map(len, draws)) == 70 - kans(log)
        overflow = sum(max(0, len(draws[s]) - len(queues[s])) for s in range(4))
        for s in range(4):
            safe = max(0, min(len(draws[s]), len(queues[s]) - overflow - kans(log)))
            assert draws[s][:safe] == queues[s][:safe]


def test_without_the_flag_calls_shift_everybody():
    """The same scenarios on the plain wall do move the draws of the other seats."""
    shifted = 0
    for seed in range(10):
        base, layout, oya = run(seed, ["pass"] * 4, PLAIN)
        env, _, _ = run(seed, ["pass", "call", "pass", "pass"], PLAIN)
        a, b = live_draws(base.mjai_log), live_draws(env.mjai_log)
        shifted += any(a[s] != b[s] for s in (0, 2, 3))
    assert shifted >= 6


def test_duplicate_rotation_sanity():
    """Same seed, one calling agent rotated through the four seats: the other seats keep their draws."""
    total_calls = 0
    for seed in (7, 8, 9):
        total_calls += _rotation_sanity(seed)
    assert total_calls >= 6


def _rotation_sanity(seed):
    env0, layout, oya = run(seed, ["pass"] * 4)
    queues = nominal_queues(layout, oya)
    agents = ["call", "pass", "pass", "pass"]
    total_calls = 0
    for rot in range(4):
        styles = [agents[(s - rot) % 4] for s in range(4)]  # agent a sits at seat (a + rot) % 4
        env, layout2, oya2 = run(seed, styles)
        assert layout2 == layout and oya2 == oya
        draws = live_draws(env.mjai_log)
        calls = sum(e["type"] in ({"chi", "pon"} | KANS) for e in env.mjai_log)
        total_calls += calls
        assert env.mjai_log[1] == env0.mjai_log[1]
        for s in range(4):
            safe = min(len(draws[s]), len(queues[s]) - 3)
            assert draws[s][:safe] == queues[s][:safe]
        # The haipai and the first draw of every seat are those of the base game.
        for s in range(4):
            assert draws[s][:1] == queues[s][:1]
    return total_calls


def test_no_calls_equals_the_plain_engine_with_kans():
    for seed in range(15):
        a, _, _ = run(seed, ["pass"] * 4, PLAIN)
        b, _, _ = run(seed, ["pass"] * 4, STABLE)
        assert a.mjai_log == b.mjai_log


def test_haitei_and_exhaustive_draw_timing_with_kans():
    saw_kan = False
    for seed in range(30):
        env, _, _ = run(seed, ["kan", "pass", "kan", "pass"])
        log = env.mjai_log
        k = kans(log)
        saw_kan |= k > 0
        draws = sum(map(len, live_draws(log)))
        ends = [e for e in log if e["type"] == "ryukyoku"]
        if ends and ends[-1].get("reason", "") != "exhaustive_draw" and "suukaikan" in str(ends[-1]):
            continue
        assert draws == 70 - k or k == 4, (seed, draws, k)
    assert saw_kan


def test_oracle_snapshot_and_remaining_wall_per_seat_views():
    env, obs = new_env(3)
    policy = agent_policy(["call", "kan", "pass", "call"])
    while not env.done():
        snap = env.oracle_snapshot()
        q = snap.seat_queues
        assert q is not None and len(q) == 4
        assert sorted(sum(q, [])) == sorted(snap.live_wall)
        rem = env.get_remaining_wall()
        assert rem.seat_queues == q
        obs = env.step(policy(env, obs))
    env2, _ = new_env(3, PLAIN)
    assert env2.oracle_snapshot().seat_queues is None
    assert env2.get_remaining_wall().seat_queues is None


def test_observations_do_not_expose_queues():
    env, obs = new_env(5)
    policy = agent_policy(["pass"] * 4)
    while not env.done():
        for o in obs.values():
            names = [n for n in dir(o) if not n.startswith("_")]
            assert not [n for n in names if "queue" in n or "wall" in n or "oracle" in n]
            # Tiles drawn by other seats are hidden in the events a seat sees.
            for e in o.events:
                if e["type"] == "tsumo" and e["actor"] != o.player_id:
                    assert e["pai"] == "?"
        obs = env.step(policy(env, obs))


def test_resume_under_the_stable_wall():
    """Cut every decision of games with calls, kans, riichi and wins, resume at each one."""
    for g in range(40):
        env, obs = new_env(900 + g)
        snaps = []
        play(
            env,
            obs,
            make_policy(f"st{g}"),
            lambda e, o, snaps=snaps: snaps.append((len(e.mjai_log), e.get_remaining_wall())),
        )
        full = env.mjai_log
        for n, rem in snaps[:: max(1, len(snaps) // 12)]:
            env2 = RiichiEnv(game_mode=0, seed=0, rule=STABLE)
            obs2 = env2.start_from_events(full[:n], rem)
            assert env2.mjai_log[1:n] == full[1:n]
            assert env2.get_remaining_wall() == rem
            play(env2, obs2, make_policy(f"st{g}"))
            assert env2.mjai_log[1:] == full[1:], f"game {g} cut {n}"


def test_resume_checks_the_queues():
    env, obs = new_env(11)
    env.step(agent_policy(["pass"] * 4)(env, obs))
    prefix = env.mjai_log
    rem = env.get_remaining_wall()
    plain = RiichiEnv(game_mode=0, seed=0, rule=PLAIN)
    with pytest.raises(ValueError):
        plain.start_from_events(prefix, rem)  # queues for a plain-wall game
    no_queues = RemainingWall(rem.live, rem.rinshan, rem.dora_ind, rem.ura_ind)
    with pytest.raises(ValueError):
        RiichiEnv(game_mode=0, seed=0, rule=STABLE).start_from_events(prefix, no_queues)
    q = [list(x) for x in rem.seat_queues]
    q[0].pop()
    bad = RemainingWall(rem.live, rem.rinshan, rem.dora_ind, rem.ura_ind, q)
    with pytest.raises(ValueError):
        RiichiEnv(game_mode=0, seed=0, rule=STABLE).start_from_events(prefix, bad)


def test_random_games_play_to_the_end_and_keep_the_tile_count():
    rng = random.Random(0)
    for g in range(20):
        env, obs = new_env(rng.randrange(10**6))
        play(env, obs, make_policy(f"r{g}"))
        assert sum(map(len, live_draws(env.mjai_log))) <= 70


@pytest.mark.parametrize("mode", ["3p-red-single", "3p-red-east", "3p-red-half", 3, 4, 5])
def test_stable_wall_is_rejected_for_sanma(mode):
    with pytest.raises(ValueError, match="four-player"):
        RiichiEnv(game_mode=mode, rule=STABLE)
    RiichiEnv(game_mode=mode, rule=PLAIN)  # the plain rule is fine
    RiichiEnv(game_mode="4p-red-east", rule=STABLE)


def test_resume_rejects_queues_in_the_wrong_order_and_keeps_the_env():
    env, obs = new_env(21)
    policy = agent_policy(["pass"] * 4)
    for _ in range(6):
        obs = env.step(policy(env, obs))
    prefix = env.mjai_log
    rem = env.get_remaining_wall()
    q = [list(x) for x in rem.seat_queues]
    q[2][0], q[2][1] = q[2][1], q[2][0]
    bad = RemainingWall(rem.live, rem.rinshan, rem.dora_ind, rem.ura_ind, q)
    target, _ = new_env(21)
    log = list(target.mjai_log)
    queues = target.oracle_snapshot().seat_queues
    with pytest.raises(ValueError):
        target.start_from_events(prefix, bad)
    assert target.mjai_log == log
    assert target.oracle_snapshot().seat_queues == queues
