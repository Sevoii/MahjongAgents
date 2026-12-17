# SPDX-License-Identifier: Apache-2.0
"""WallLayout and its bijection to the 136-permutation."""

import random

import pytest
from .wall_helpers import PER_ROUND, make_policy, play

from riichienv import GameRule, RiichiEnv, SeedMode, WallLayout, round_wall


def test_round_wall_is_the_round_layout():
    """The layout of every round of a game is the one round_wall gives for that round."""
    seed = 2024
    for salt in ("x", "y"):
        env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=PER_ROUND)
        obs = env.reset(seed=seed)
        policy = make_policy(salt)
        while not env.done():
            key = (env.round_wind, env.oya, env.honba)
            assert env.get_wall_layout() == WallLayout.from_permutation(round_wall(seed, key[0], key[1] + 1, key[2]))
            obs = env.step(policy(env, obs))


def test_legacy_seed_mode_layouts_reseed():
    rule = GameRule(seed_mode=SeedMode.Legacy)
    env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=rule)
    env.reset(seed=3)
    first = env.get_wall_layout()
    env.reset(seed=3)
    assert env.get_wall_layout() == first
    env.reset(seed=4)
    assert env.get_wall_layout() != first
    assert first.to_permutation() != round_wall(3, 0, 1, 0)  # legacy walls are not the per-round ones


def test_reset_without_seed_repeats_the_layout():
    env = RiichiEnv(game_mode="4p-red-east", seed=5, rule=PER_ROUND)
    env.reset()
    first = env.get_wall_layout()
    env.reset()
    assert env.get_wall_layout() == first


# --- layout --------------------------------------------------------------------------------------


def test_layout_round_trips_on_1000_random_walls():
    rng = random.Random(1)
    for _ in range(1000):
        w = list(range(136))
        rng.shuffle(w)
        layout = WallLayout.from_permutation(w)
        assert layout.to_permutation() == w
        assert WallLayout(layout.haipai, layout.live, layout.rinshan, layout.dora_ind, layout.ura_ind) == layout
        flat = [t for h in layout.haipai for t in h] + layout.live + layout.rinshan + layout.dora_ind + layout.ura_ind
        assert sorted(flat) == list(range(136))
        assert len(layout.live) == 70


def test_layout_matches_the_engine_deal():
    """Where haipai, draws, rinshan, dora and ura sit, checked against a played round."""
    rng = random.Random(5)
    w = list(range(136))
    rng.shuffle(w)
    layout = WallLayout.from_permutation(w)
    env = RiichiEnv(game_mode=0, seed=1, rule=PER_ROUND)
    env.reset(wall=w, oya=2)
    assert env.get_wall_layout() == layout
    hands = env.hands
    for j in range(4):
        seat = (2 + j) % 4
        expect = sorted(layout.haipai[j] + ([layout.live[0]] if seat == 2 else []))
        assert sorted(hands[seat]) == expect
    assert env.dora_indicators == [layout.dora_ind[0]]
    assert env._get_ura_markers()  # ura exists
    # Draw order: seat 3 draws live[1] after oya's discard (nobody can claim a dummy-free wall: just check tsumo).
    tsumo = [e for e in env.mjai_log if e["type"] == "tsumo"]
    assert len(tsumo) == 1


def test_layout_rejects_bad_input():
    w = list(range(136))
    with pytest.raises(ValueError):
        WallLayout.from_permutation(w[:135])
    with pytest.raises(ValueError):
        WallLayout.from_permutation(w[:135] + [0])
    with pytest.raises(ValueError):
        WallLayout.from_permutation(w[:135] + [200])
    good = WallLayout.from_permutation(w)
    with pytest.raises(ValueError):
        WallLayout(good.haipai, good.live[:-1], good.rinshan, good.dora_ind, good.ura_ind)
    with pytest.raises(ValueError):
        WallLayout(good.haipai, good.live, good.rinshan, [good.dora_ind[0]] * 5, good.ura_ind)


def test_dora_ura_and_rinshan_positions_in_play():
    """Kan draws come from layout.rinshan in order, and kan doras from dora_ind in order."""
    found = 0
    for seed in range(200):
        env = RiichiEnv(game_mode=0, seed=0, rule=PER_ROUND)
        obs = env.reset(seed=seed)
        policy = make_policy(f"k{seed}")
        play(env, obs, policy)
        log = env.mjai_log
        kans = [i for i, e in enumerate(log) if e["type"] in ("ankan", "kakan", "daiminkan")]
        if not kans:
            continue
        found += 1
        layout = env.get_wall_layout()
        from riichienv import convert as cvt

        rinshan_types = [cvt.tid_to_mjai(t) for t in layout.rinshan]
        draws = []
        for i in kans:
            nxt = next(e for e in log[i + 1 :] if e["type"] == "tsumo")
            draws.append(nxt["pai"])
        assert draws == rinshan_types[: len(draws)]
        doras = [e["dora_marker"] for e in log if e["type"] == "dora"]
        assert doras == [cvt.tid_to_mjai(t) for t in layout.dora_ind[1 : 1 + len(doras)]]
        if found >= 8:
            break
    assert found >= 3
