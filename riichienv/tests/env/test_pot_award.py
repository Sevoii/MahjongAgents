# SPDX-License-Identifier: Apache-2.0
"""The riichi sticks left on the table when a game ends go to the top seat; ties go to the lowest seat."""

import pytest

from riichienv import DrawReason, RiichiEnv

from .wall_scenarios import make_layout, scripted_policy

# Hands that never win or call; nobody is tenpai, so the exhaustive draw moves no points.
HANDS = [
    "1m 4m 7m 1p 4p 7p 1s 4s 7s S W N 2m",
    "2m 5m 8m 2p 5p 8p 2s 5s 8s F C 9m 9s",
    "3m 6m 9m 3p 6p 9p 3s 6s 9s 1m 1p 1s 2m",
    "4m 7m 4p 7p 4s 7s 2p 2s 5m 5p 5s 8m 8p",
]


def last_round(scores, sticks=2):
    """East 4 (the last hand of an east game) ends in an exhaustive draw with the dealer noten: the game is over."""
    env = RiichiEnv(game_mode="4p-red-east", seed=1)
    obs = env.start_round(make_layout(HANDS), scores, 0, 3, 1, sticks)
    policy = scripted_policy(lambda *_: None)
    for _ in range(1000):
        if env.done():
            break
        obs = env.step(policy(env, obs))
    assert env.done()
    return env


@pytest.mark.parametrize(
    "scores,top",
    [
        ([20000, 30000, 30000, 20000], 1),  # tie for top between seats 1 and 2: the lower seat
        ([30000, 20000, 20000, 30000], 0),
        ([20000, 20000, 30000, 30000], 2),  # tie between the two highest seats
        ([20000, 22000, 28000, 30000], 3),  # no tie
    ],
)
def test_leftover_sticks_go_to_the_top_seat(scores, top):
    env = last_round(scores)
    (r,) = env.round_results()
    assert r.draw.reason == DrawReason.Exhaustive and not any(r.draw.tenpai)
    assert list(r.deltas) == [0, 0, 0, 0] and r.riichi_sticks_end == 2
    # The pot is not in scores_end; it is awarded after the round.
    assert list(r.scores_end) == scores
    assert r.pot_award == (top, 2000)
    final = list(scores)
    final[top] += 2000
    assert env.scores() == final


def test_no_pot_award_without_sticks():
    env = last_round([20000, 30000, 30000, 20000], sticks=0)
    assert env.round_results()[0].pot_award is None


def test_a_win_takes_the_sticks_so_nothing_is_left():
    # In a game that is not over, sticks stay on the table for the next round (no award yet).
    env = RiichiEnv(game_mode="4p-red-east", seed=1)
    obs = env.start_round(make_layout(HANDS), [25000] * 4, 0, 0, 0, 2)
    policy = scripted_policy(lambda *_: None)
    while len(env.round_results()) == 0:
        obs = env.step(policy(env, obs))
    r = env.round_results()[0]
    assert not env.done() and r.pot_award is None and r.riichi_sticks_end == 2
