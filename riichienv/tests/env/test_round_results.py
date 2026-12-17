# SPDX-License-Identifier: Apache-2.0
"""Round results of whole games played by a seeded policy, checked against the mjai log and the scoring table."""

import random
from collections import Counter

import pytest

from riichienv import DrawReason, RiichiEnv

from .play_helpers import greedy_action, play_game
from .result_checks import check_win, mjai

MODES = ["4p-red-east", "4p-red-half"]
GAMES = [(mode, seed) for mode in MODES for seed in range(60)]

REASONS = {
    "exhaustive_draw": DrawReason.Exhaustive,
    "nagashimangan": DrawReason.Exhaustive,
    "kyushu_kyuhai": DrawReason.KyuushuKyuuhai,
    "sufuurenta": DrawReason.SuufonRenda,
    "suucha_riichi": DrawReason.SuuchaRiichi,
    "suukansansen": DrawReason.Suukaikan,
    "sanchaho": DrawReason.Sanchahou,
}


def split_rounds(log):
    """The events of each round: from start_kyoku to end_kyoku."""
    rounds, cur = [], None
    for e in log:
        if e["type"] == "start_kyoku":
            cur = []
        if cur is not None:
            cur.append(e)
        if e["type"] == "end_kyoku" and cur is not None:
            rounds.append(cur)
            cur = None
    return rounds


def check_header(r, events, scores, sticks):
    start = events[0]
    assert (r.round_wind, r.kyoku, r.honba, r.oya) == (
        "ESWN".index(start["bakaze"]),
        start["kyoku"],
        start["honba"],
        start["oya"],
    )
    assert list(r.scores_start) == start["scores"] == list(scores)
    assert r.riichi_sticks_start == start["kyotaku"] == sticks
    # Scores and sticks move together: whatever leaves the players is on the table.
    assert [e - s for s, e in zip(r.scores_start, r.scores_end)] == list(r.deltas)
    assert sum(r.deltas) == -1000 * (r.riichi_sticks_end - r.riichi_sticks_start)
    accepted = sorted(e["actor"] for e in events if e["type"] == "reach_accepted")
    assert [i for i in range(4) if r.riichi[i]] == accepted
    assert mjai(r.dora_indicators) == [e["dora_marker"] for e in events if e["type"] in ("start_kyoku", "dora")]
    assert len(r.ura_indicators) == len(r.dora_indicators)


def check_win_round(r, events):
    horas = [e for e in events if e["type"] == "hora"]
    assert r.draw is None and not [e for e in events if e["type"] == "ryukyoku"]
    assert [(w.seat, w.from_seat) for w in r.wins] == [(e["actor"], e["target"]) for e in horas]
    for w, e in zip(r.wins, horas):
        check_win(r, w)
        assert list(w.deltas) == e["deltas"]
        assert w.is_tsumo == (e["actor"] == e["target"]) == e.get("tsumo", False)
        assert mjai(w.ura_indicators) == e["ura_markers"]
    assert r.dealer_continues == any(w.seat == r.oya for w in r.wins)
    # The first winner takes the honba and the sticks, once.
    assert sum(w.honba for w in r.wins) == r.honba
    assert r.wins[0].honba == r.honba and r.wins[0].riichi_sticks == r.riichi_sticks_start + sum(r.riichi)
    assert r.riichi_sticks_end == 0
    assert sum(w.points for w in r.wins) == sum(
        -d for w in r.wins for i, d in enumerate(w.deltas) if i != w.seat and d < 0
    )
    assert list(r.deltas) == [sum(w.deltas[i] for w in r.wins) - 1000 * r.riichi[i] for i in range(4)]


def check_exhaustive(r, d):
    for seat in range(4):
        assert (d.revealed_hands[seat] != []) == d.tenpai[seat]
    n = sum(d.tenpai)
    paid = [1000 * x for x in r.riichi]
    if d.nagashi_seats:
        assert all(r.deltas[s] > 0 for s in d.nagashi_seats)
    elif 0 < n < 4:
        assert [x + p for x, p in zip(r.deltas, paid)] == [3000 // n if t else -3000 // (4 - n) for t in d.tenpai]
    else:
        assert list(r.deltas) == [-p for p in paid]
    assert r.dealer_continues == d.tenpai[r.oya]


def check_draw_round(r, events):
    (e,) = [e for e in events if e["type"] == "ryukyoku"]
    d = r.draw
    assert r.wins == [] and not [e for e in events if e["type"] == "hora"]
    assert d.reason == REASONS[e["reason"]]
    assert (e["reason"] == "nagashimangan") == bool(d.nagashi_seats)
    # The ryukyoku event leaves out the riichi sticks that were paid.
    assert list(r.deltas) == [x - 1000 * r.riichi[i] for i, x in enumerate(e["deltas"])]
    assert r.riichi_sticks_end == r.riichi_sticks_start + sum(r.riichi)
    if d.reason == DrawReason.Exhaustive:
        check_exhaustive(r, d)
        return
    assert d.reason.is_abortive and r.dealer_continues
    assert not any(d.tenpai) and d.nagashi_seats == []
    assert all(x == -1000 * r.riichi[i] for i, x in enumerate(r.deltas))
    if d.reason == DrawReason.KyuushuKyuuhai:
        prev = events[events.index(e) - 1]
        assert prev["type"] == "tsumo" and d.actors == [prev["actor"]]
    elif d.reason == DrawReason.Sanchahou:
        assert len(d.actors) == 3
    else:
        assert d.actors == []


@pytest.mark.parametrize("mode,seed", GAMES)
def test_results_match_the_game(mode, seed):
    env = play_game(seed, game_mode=mode)
    results = env.round_results()
    rounds = split_rounds(env.mjai_log)
    assert env.done()
    assert len(results) == len(rounds) > 0
    assert [r.index for r in results] == list(range(len(results)))

    scores, sticks = results[0].scores_start, 0
    for r, events in zip(results, rounds):
        check_header(r, events, scores, sticks)
        scores, sticks = r.scores_end, r.riichi_sticks_end
        assert r.is_win == (r.draw is None)
        (check_win_round if r.is_win else check_draw_round)(r, events)

    # The last result closes the game: final scores are its end scores, plus the pot.
    last = results[-1]
    final = list(last.scores_end)
    if last.pot_award:
        seat, pts = last.pot_award
        final[seat] += pts
    assert final == env.scores()


def test_results_persist_until_reset():
    env = play_game(5)
    first = env.round_results()
    assert env.done() and first
    # Reading does not consume them, and the copies do not change the env.
    assert [r.index for r in env.round_results()] == [r.index for r in first]
    env.reset(seed=6)
    assert env.round_results() == []


def test_results_are_there_as_soon_as_the_round_ends():
    """A round's result can be read before the next round is played, and keeps its facts afterwards."""
    env = RiichiEnv(game_mode="4p-red-east", seed=11)
    obs = env.reset()
    rng = random.Random(11)
    seen = []
    while not env.done():
        obs = env.step({pid: greedy_action(rng, obs[pid]) for pid in sorted(obs)})
        results = env.round_results()
        assert len(results) >= len(seen)
        assert [repr(r) for r in results[: len(seen)]] == [repr(r) for r in seen]
        seen = results
    assert len(seen) == len(split_rounds(env.mjai_log))


def test_coverage_of_random_games():
    """The checks above are only worth something if the games hold wins, draws and both kinds of win."""
    kinds = Counter()
    for seed in range(60):
        env = play_game(seed)
        for r in env.round_results():
            for w in r.wins:
                kinds["tsumo" if w.is_tsumo else "ron"] += 1
                kinds["riichi"] += w.riichi
                kinds["open"] += bool(w.melds)
                kinds["yakuman"] += w.is_yakuman
                kinds["multi"] += len(r.wins) > 1
            if r.draw:
                kinds[r.draw.reason.name] += 1
    for k in ("tsumo", "ron", "riichi", "open", "exhaustive"):
        assert kinds[k] > 10, kinds
