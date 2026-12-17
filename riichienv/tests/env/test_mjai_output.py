# SPDX-License-Identifier: Apache-2.0
"""mjai output options: start_game fields and strict_mjai."""

import random

import pytest

from riichienv import RiichiEnv

from .play_helpers import greedy_action, play_game

NON_STANDARD = {"ryukyoku": {"reason"}, "hora": {"tsumo"}, "ankan": {"pai"}}

# The keys of every event type in the standard mjai shape (the shape of mjai logs of
# real games, as Tenhou and Mahjong Soul converters write them).
STANDARD_KEYS = {
    "start_game": {"type", "names", "kyoku_first", "aka_flag"},
    "start_kyoku": {"type", "bakaze", "dora_marker", "kyoku", "honba", "kyotaku", "oya", "scores", "tehais"},
    "tsumo": {"type", "actor", "pai"},
    "dahai": {"type", "actor", "pai", "tsumogiri"},
    "chi": {"type", "actor", "target", "pai", "consumed"},
    "pon": {"type", "actor", "target", "pai", "consumed"},
    "daiminkan": {"type", "actor", "target", "pai", "consumed"},
    "kakan": {"type", "actor", "pai", "consumed"},
    "ankan": {"type", "actor", "consumed"},
    "dora": {"type", "dora_marker"},
    "reach": {"type", "actor"},
    "reach_accepted": {"type", "actor"},
    "hora": {"type", "actor", "target", "deltas", "ura_markers"},
    "ryukyoku": {"type", "deltas"},
    "end_kyoku": {"type"},
    "end_game": {"type"},
}

SEEDS = range(40)


def test_default_start_game_is_unchanged():
    env = RiichiEnv(game_mode="4p-red-east", seed=1)
    assert env.mjai_log[0] == {"type": "start_game"}
    env.reset()
    assert env.mjai_log[0] == {"type": "start_game"}
    assert env.strict_mjai is False


def test_start_game_fields():
    names = ["a", "b", "c", "d"]
    env = RiichiEnv(game_mode="4p-red-east", seed=1, names=names, kyoku_first=0, aka_flag=True)
    assert env.mjai_log[0] == {"type": "start_game", "names": names, "kyoku_first": 0, "aka_flag": True}
    # The first start_kyoku is still what it was.
    assert env.mjai_log[1]["type"] == "start_kyoku"
    # Fields are optional one by one, and stay after a reset.
    env = RiichiEnv(game_mode="4p-red-east", seed=1, aka_flag=False)
    assert env.mjai_log[0] == {"type": "start_game", "aka_flag": False}
    env.reset()
    assert env.mjai_log[0] == {"type": "start_game", "aka_flag": False}


def test_start_game_fields_reach_every_seat_log():
    env = RiichiEnv(game_mode="4p-red-east", seed=1, names=list("abcd"))
    for pid in range(4):
        events = env.get_observation(pid).events
        assert events[0]["type"] == "start_game" and events[0]["names"] == list("abcd")


def test_names_need_four():
    with pytest.raises(ValueError):
        RiichiEnv(names=["a", "b", "c"])


def test_options_can_be_set_after_construction():
    env = RiichiEnv(game_mode="4p-red-east", seed=1)
    env.set_mjai_options(strict_mjai=True, names=list("wxyz"))
    assert env.strict_mjai
    assert env.mjai_log[0] == {"type": "start_game", "names": list("wxyz"), "kyoku_first": 0, "aka_flag": True}


def test_strict_start_game_defaults():
    env = RiichiEnv(game_mode="4p-red-east", seed=1, strict_mjai=True)
    assert env.mjai_log[0] == {
        "type": "start_game",
        "names": ["Player 0", "Player 1", "Player 2", "Player 3"],
        "kyoku_first": 0,
        "aka_flag": True,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_strict_log_has_only_standard_keys(seed):
    env = play_game(seed, strict_mjai=True)
    for e in env.mjai_log:
        assert set(e) == STANDARD_KEYS[e["type"]], e


def test_strict_games_exercise_the_dropped_fields():
    seen = set()
    for seed in SEEDS:
        env = play_game(seed)  # not strict: the fields are there
        seen |= {e["type"] for e in env.mjai_log if set(e) & NON_STANDARD.get(e["type"], set())}
    assert seen == set(NON_STANDARD), seen


@pytest.mark.parametrize("seed", SEEDS)
def test_strict_log_is_the_default_log_without_the_extras(seed):
    plain = play_game(seed)
    strict = play_game(seed, strict_mjai=True)
    expected = []
    for event in plain.mjai_log:
        e = {k: v for k, v in event.items() if k not in NON_STANDARD.get(event["type"], set())}
        if e["type"] == "start_game":
            e.update(names=["Player 0", "Player 1", "Player 2", "Player 3"], kyoku_first=0, aka_flag=True)
        expected.append(e)
    assert strict.mjai_log == expected
    assert strict.scores() == plain.scores()


def test_strict_per_seat_logs_match_the_main_log():
    env = play_game(3, strict_mjai=True)
    for pid in range(4):
        for e in env.get_observation(pid).events:
            assert set(e) == STANDARD_KEYS[e["type"]]


def test_strict_does_not_touch_the_sanma_default():
    # 3-player games do not have the options yet; asking for them is an explicit error.
    with pytest.raises(NotImplementedError):
        RiichiEnv(game_mode="3p-red-east", strict_mjai=True)


def test_strict_env_can_resume_a_round_and_stays_strict():
    src = RiichiEnv(game_mode="4p-red-east", seed=5)
    obs = src.reset()
    rng = random.Random(5)
    for _ in range(30):
        obs = src.step({pid: greedy_action(rng, obs[pid]) for pid in sorted(obs)})
    log = src.mjai_log
    prefix = log[max(i for i, e in enumerate(log) if e["type"] == "start_kyoku") :]
    env = RiichiEnv(game_mode="4p-red-east", seed=5, strict_mjai=True)
    obs = env.start_from_events(prefix, src.get_remaining_wall())
    while not env.done():
        obs = env.step({pid: greedy_action(rng, obs[pid]) for pid in sorted(obs)})
    assert all(set(e) == STANDARD_KEYS[e["type"]] for e in env.mjai_log if e["type"] != "start_kyoku")
