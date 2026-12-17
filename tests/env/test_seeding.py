# SPDX-License-Identifier: Apache-2.0
"""Deterministic per-round seeding."""

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from .wall_helpers import PER_ROUND, game_log, make_policy, perm_digest, play

from riichienv import GameRule, RiichiEnv, SeedMode, round_wall


GOLDEN = [
    ((0, 0, 1, 0), [33, 123, 50, 46, 57, 79, 109, 5], "5c2a69bd9e500871a0496077c4a32c60219ec96d4036246fd448500a11e02814"),
    ((42, 1, 3, 2), [108, 97, 82, 11, 0, 53, 84, 100], "cafad0f0d0cdb84d3818d6dc7dec8e5f83a924e66fb64c0ed1c0b74138a429e6"),
    (
        (2**64 - 1, 0, 4, 5),
        [53, 19, 97, 21, 72, 90, 25, 16],
        "dfa46023c39135ec259ec47397eff4c3cdea3c97d079b568c4319d0a660033d4",
    ),
]


@pytest.mark.parametrize(("args", "head", "digest"), GOLDEN)
def test_round_wall_golden_vectors(args, head, digest):
    w = round_wall(*args)
    assert sorted(w) == list(range(136))
    assert w[:8] == head
    assert perm_digest(w) == digest


def test_round_wall_depends_on_every_input():
    base = round_wall(7, 0, 1, 0)
    assert round_wall(7, 0, 1, 0) == base
    for other in [(8, 0, 1, 0), (7, 1, 1, 0), (7, 0, 2, 0), (7, 0, 1, 1)]:
        assert round_wall(*other) != base


def test_same_seed_same_log_across_resets():
    env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=PER_ROUND)
    logs = []
    for _ in range(2):
        obs = env.reset(seed=123)
        play(env, obs, make_policy("a"))
        logs.append(env.mjai_log)
    assert len(logs[0]) > 100
    assert logs[0] == logs[1]
    # A different seed gives a different game.
    obs = env.reset(seed=124)
    play(env, obs, make_policy("a"))
    assert env.mjai_log != logs[0]


def test_reset_without_seed_keeps_the_seed():
    env = RiichiEnv(game_mode="4p-red-east", seed=5, rule=PER_ROUND)
    env.reset()
    first = env.get_observation(0).hand
    env.reset()
    assert env.get_observation(0).hand == first


def test_same_seed_same_log_across_processes():
    code = textwrap.dedent(
        """
        import hashlib, json, sys
        sys.path.insert(0, %r)
        from wall_helpers import game_log
        print(hashlib.sha256(json.dumps(game_log(99, "p")).encode()).hexdigest())
        """
    ) % str(Path(__file__).parent)
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout for _ in range(2)]
    assert outs[0] == outs[1]
    assert outs[0].strip() == hashlib.sha256(json.dumps(game_log(99, "p")).encode()).hexdigest()


def _round_starts(env):
    return [(e["bakaze"], e["kyoku"], e["honba"], e["tehais"], e["dora_marker"]) for e in env.mjai_log if e["type"] == "start_kyoku"]


def test_round_wall_is_a_pure_function_of_the_round():
    """Whatever was played before, a round is dealt from the wall round_wall says."""
    seed = 2024
    starts = {}
    for salt in ("x", "y"):
        env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=PER_ROUND)
        obs = env.reset(seed=seed)
        policy = make_policy(salt)
        while not env.done():
            obs = env.step(policy(env, obs))
        starts[salt] = {s[:3]: s for s in _round_starts(env)}
    shared = starts["x"].keys() & starts["y"].keys()
    assert ("E", 1, 0) in shared
    assert game_log(seed, "x") != game_log(seed, "y")  # the games were played differently
    for key in shared:
        assert starts["x"][key] == starts["y"][key]  # same deal, same dora, whatever happened before


def test_reset_seed_fully_reseeds_the_legacy_shuffle_too():
    rule = GameRule(seed_mode=SeedMode.Legacy)
    assert GameRule().seed_mode == SeedMode.Legacy
    assert GameRule.default_mjsoul().seed_mode == SeedMode.Legacy
    env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=rule)
    first = env.reset(seed=3)[0].hand
    env.reset(seed=3)  # the hand counter does not carry over
    assert env.get_observation(0).hand == first
    assert env.reset(seed=4)[0].hand != first
    # With no rule given the default is the same legacy mode.
    plain = RiichiEnv(game_mode="4p-red-east", seed=0)
    assert plain.reset(seed=3)[0].hand == first


