# SPDX-License-Identifier: Apache-2.0
"""start_round and start_from_events."""

import random

import pytest
from .wall_helpers import PER_ROUND, make_policy, play

from riichienv import RiichiEnv, WallLayout, round_wall
from riichienv._riichienv import RemainingWall


# --- start_round ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scores", "round_wind", "oya", "honba", "kyotaku"),
    [([25000] * 4, 0, 0, 0, 0), ([31000, 12000, 40000, 17000], 1, 2, 3, 2), ([1000, 50000, 24000, 25000], 2, 3, 1, 1)],
)
def test_start_round_equals_load_wall(scores, round_wind, oya, honba, kyotaku):
    rng = random.Random(oya * 7 + honba)
    w = list(range(136))
    rng.shuffle(w)
    layout = WallLayout.from_permutation(w)
    logs = []
    for use_layout in (False, True):
        env = RiichiEnv(game_mode=0, seed=1, rule=PER_ROUND)
        if use_layout:
            obs = env.start_round(layout, scores, round_wind, oya, honba=honba, kyotaku=kyotaku, kyoku=oya + 1)
        else:
            obs = env.reset(oya=oya, wall=w, round_wind=round_wind, scores=scores, honba=honba, kyotaku=kyotaku)
        play(env, obs, make_policy("sr"))
        logs.append((env.mjai_log, env.scores()))
    assert logs[0] == logs[1]
    start = next(e for e in logs[0][0] if e["type"] == "start_kyoku")
    assert (start["oya"], start["honba"], start["kyotaku"]) == (oya, honba, kyotaku)
    assert start["scores"] == scores


def test_start_round_checks_arguments():
    layout = WallLayout.from_permutation(list(range(136)))
    env = RiichiEnv(game_mode=0, seed=1, rule=PER_ROUND)
    with pytest.raises(ValueError):
        env.start_round(layout, [25000] * 4, 0, 1, kyoku=3)
    with pytest.raises(ValueError):
        env.start_round(layout, [25000] * 3, 0, 1)
    with pytest.raises(ValueError):
        env.start_round(layout, [25000] * 4, 0, 4)


def test_start_round_does_not_change_the_seed():
    env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=PER_ROUND)
    env.reset(seed=11)
    env.start_round(WallLayout.from_permutation(list(range(136))), [25000] * 4, 1, 1)
    env.reset()
    assert env.get_wall_layout() == WallLayout.from_permutation(round_wall(11, 0, 1, 0))


# --- start_from_events ---------------------------------------------------------------------------


def collect_cut_points(n_games, per_game, seed0):
    """(prefix events, remaining wall, full log, final scores) at random decisions of random games."""
    cuts = []
    for g in range(n_games):
        env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
        obs = env.reset(seed=seed0 + g)
        policy = make_policy(f"cut{g}")
        snaps = []

        def on_decision(env, obs):
            snaps.append((len(env.mjai_log), env.get_remaining_wall()))

        play(env, obs, policy, on_decision)
        rng = random.Random(g)
        for idx in rng.sample(range(len(snaps)), min(per_game, len(snaps))):
            n, rem = snaps[idx]
            cuts.append((g, env.mjai_log[:n], rem, env.mjai_log, env.scores()))
    return cuts


def test_prefix_resume_equals_full_replay_at_random_cut_points():
    cuts = collect_cut_points(25, 2, 1000)
    assert len(cuts) == 50
    kinds = set()
    for g, prefix, rem, full, scores in cuts:
        kinds.update(e["type"] for e in prefix)
        env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
        obs = env.start_from_events(prefix, rem)
        # Same state as the original run: same log so far, same continuation.
        assert env.mjai_log[1 : len(prefix)] == prefix[1:], f"game {g}"
        play(env, obs, make_policy(f"cut{g}"))
        assert env.mjai_log[1:] == full[1:], f"game {g}"
        assert env.scores() == scores
    # The sample exercises the interesting events.
    assert {"chi", "pon", "dora"} <= kinds


def test_resume_covers_kans_riichi_and_wins():
    """Cut every decision of games with kans, riichi and wins, and resume at each one."""
    need = {"kan": 3, "reach": 3, "hora": 3}
    have = dict.fromkeys(need, 0)
    for g in range(400):
        env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
        obs = env.reset(seed=500 + g)
        snaps = []
        play(env, obs, make_policy(f"all{g}"), lambda e, o: snaps.append((len(e.mjai_log), e.get_remaining_wall())))
        full = env.mjai_log
        kinds = {e["type"] for e in full}
        got = {
            "kan": bool(kinds & {"ankan", "kakan", "daiminkan"}),
            "reach": "reach" in kinds,
            "hora": "hora" in kinds,
        }
        if not any(got[k] and have[k] < need[k] for k in need):
            continue
        for k in need:
            have[k] += got[k]
        for n, rem in snaps:
            env2 = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
            obs2 = env2.start_from_events(full[:n], rem)
            assert env2.mjai_log[1:n] == full[1:n]
            play(env2, obs2, make_policy(f"all{g}"))
            assert env2.mjai_log[1:] == full[1:], f"game {g} cut {n}"
        if all(have[k] >= need[k] for k in need):
            break
    assert all(have[k] >= need[k] for k in need), have


def test_resume_prefix_ending_before_the_engine_draw():
    """A prefix may stop right after a discard nobody claims; the engine draws from the wall."""
    checked = 0
    for g in range(30):
        env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
        obs = env.reset(seed=900 + g)
        snaps = []
        play(env, obs, make_policy(f"d{g}"), lambda e, o: snaps.append((len(e.mjai_log), e.get_remaining_wall())))
        full = env.mjai_log
        cut_lengths = {n for n, _ in snaps}
        for n, rem in snaps:
            if full[n - 1]["type"] != "tsumo" or full[n - 2]["type"] not in ("dahai", "reach_accepted"):
                continue
            if n - 1 in cut_lengths:
                continue  # somebody could claim the discard: the engine waits for the claim instead
            # The tile drawn at n-1 goes back to the front of the live wall.
            layout = env.get_wall_layout()
            from riichienv import convert as cvt

            live_events = [e for e in full[:n] if e["type"] == "tsumo"]
            tile = layout.live[len(live_events) - 1]
            assert cvt.tid_to_mjai(tile) == full[n - 1]["pai"]
            rem2 = RemainingWall([tile] + rem.live, rem.rinshan, rem.dora_ind, rem.ura_ind)
            env2 = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
            env2.start_from_events(full[: n - 1], rem2)
            assert env2.mjai_log[1:n] == full[1:n]
            checked += 1
            break
    assert checked >= 10


def one_cut():
    env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
    obs = env.reset(seed=77)
    snaps = []
    play(env, obs, make_policy("v"), lambda e, o: snaps.append((len(e.mjai_log), e.get_remaining_wall())))
    n, rem = snaps[len(snaps) // 2]
    return env.mjai_log[:n], rem


def test_resume_validates_the_tile_multiset():
    prefix, rem = one_cut()
    env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
    env.start_from_events(prefix, rem)  # fine

    # A tile of the remaining wall also drawn in the events: the wall holds a tile twice.
    live = rem.live
    dup = RemainingWall([live[0]] + live[:-1], rem.rinshan, rem.dora_ind, rem.ura_ind)
    with pytest.raises(ValueError, match="more than once"):
        env.start_from_events(prefix, dup)

    # Wrong number of tiles left.
    with pytest.raises(ValueError, match="live"):
        env.start_from_events(prefix, RemainingWall(live[:-1], rem.rinshan, rem.dora_ind, rem.ura_ind))
    with pytest.raises(ValueError, match="rinshan"):
        env.start_from_events(prefix, RemainingWall(live, rem.rinshan[:-1], rem.dora_ind, rem.ura_ind))

    # An event tile that the remaining wall leaves no copy for (a fifth copy of a tile).
    bad = [dict(e) for e in prefix]
    start = next(e for e in bad if e["type"] == "start_kyoku")
    hands = [list(h) for h in start["tehais"]]
    target = hands[0][0]
    for seat in (1, 2, 3):
        for k in range(13):
            hands[seat][k] = target
    start["tehais"] = hands
    with pytest.raises(ValueError, match="no tile"):
        env.start_from_events(bad, rem)

    # Hidden tiles cannot be placed.
    masked = [dict(e) for e in prefix]
    next(e for e in masked if e["type"] == "tsumo")["pai"] = "?"
    with pytest.raises(ValueError, match="unknown or hidden"):
        env.start_from_events(masked, rem)


def test_resume_rejects_events_that_do_not_match_the_engine():
    prefix, rem = one_cut()
    env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
    # Swap the tile of a discard for one that is not in the hand.
    wrong = [dict(e) for e in prefix]
    d = next(e for e in wrong if e["type"] == "dahai")
    d["pai"] = "C" if d["pai"] != "C" else "F"
    with pytest.raises(ValueError):
        env.start_from_events(wrong, rem)
    with pytest.raises(ValueError, match="start_kyoku"):
        env.start_from_events([{"type": "start_game"}], rem)
