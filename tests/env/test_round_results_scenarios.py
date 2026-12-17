# SPDX-License-Identifier: Apache-2.0
"""Hand-built rounds that end every way a round can end, checked through round_results()."""

import pytest

from riichienv import ActionType, DrawReason, GameRule, RiichiEnv, WallLayout
from riichienv import convert as cvt

from .result_checks import check_win
from .wall_scenarios import Deck, make_layout, of_type, scripted_policy

# Hands that never win or call anything; the policies below only ever discard what they draw.
JUNK = [
    "1m 4m 7m 1p 4p 7p 1s 4s 7s S W N P",
    "2m 5m 8m 2p 5p 8p 2s 5s 8s F C 9m 9s",
    "3m 6m 9m 3p 6p 9p 3s 6s 9s 1m 1p 1s 2m",
    "4m 7m 4p 7p 4s 7s 2p 2s 5m 5p 5s 8m 8p",
]


def start(layout, rule=None, honba=0, kyotaku=0):
    env = RiichiEnv(game_mode=0, seed=1, **({"rule": rule} if rule else {}))
    obs = env.start_round(layout, [25000] * 4, 0, 0, honba, kyotaku)
    return env, obs


def run(env, obs, policy, limit=2000):
    for _ in range(limit):
        if env.done():
            return
        obs = env.step(policy(env, obs))
    raise AssertionError("round did not end")


def only_result(env):
    (r,) = env.round_results()
    return r


def test_kyushu_kyuuhai():
    hands = ["1m 9m 1p 9p 1s 9s E S W 2m 3m 4m 5m"] + JUNK[1:]
    env, obs = start(make_layout(hands, live_head="N"))

    def declare(env, pid, legals):
        return (of_type(legals, ActionType.KYUSHU_KYUHAI) or [None])[0] if pid == 0 else None

    run(env, obs, scripted_policy(declare))
    r = only_result(env)
    assert r.draw.reason == DrawReason.KyuushuKyuuhai and r.draw.actors == [0]
    assert r.draw.reason.is_abortive and str(r.draw.reason) == "kyuushu"
    assert not r.is_win and r.wins == []
    assert list(r.deltas) == [0, 0, 0, 0]
    assert r.dealer_continues  # an abortive draw repeats the round
    assert not any(r.draw.tenpai) and r.draw.revealed_hands == [[], [], [], []]


def test_suufon_renda():
    hands = [h for h in JUNK]
    env, obs = start(make_layout(hands, live_head="E E E E"))
    run(env, obs, scripted_policy(lambda *_: None))
    r = only_result(env)
    assert r.draw.reason == DrawReason.SuufonRenda and r.draw.actors == []
    assert list(r.deltas) == [0, 0, 0, 0] and r.dealer_continues


TENPAI = [
    "1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p S",  # waits S
    "1m 2m 3m 4m 5m 6m 7m 8m 9m 4p 5p 6p W",  # waits W
    "1s 2s 3s 4s 5s 6s 7s 8s 9s 1p 2p 3p N",  # waits N
    "1s 2s 3s 4s 5s 6s 7s 8s 9s 4p 5p 6p P",  # waits P
]


def test_suucha_riichi():
    # Each seat draws a tile that completes nothing and declares riichi on it.
    layout = make_layout(TENPAI, live_head="9p 8p 9p 8p")

    def riichi(env, pid, legals):
        # The riichi action only declares; the discard is the next decision, the drawn tile by default.
        return (of_type(legals, ActionType.RIICHI) or [None])[0]

    env, obs = start(layout)
    run(env, obs, scripted_policy(riichi))
    r = only_result(env)
    assert r.draw.reason == DrawReason.SuuchaRiichi and r.draw.actors == []
    assert list(r.riichi) == [True] * 4
    # The sticks of the four riichi stay on the table.
    assert r.riichi_sticks_end == 4 and list(r.deltas) == [-1000] * 4
    assert r.dealer_continues


def test_suukaikan():
    quads = [
        "1m 1m 1m 1m 2m 2m 2m 2m 4s 6s 8s E S",
        "1p 1p 1p 1p 2p 2p 2p 2p 4s 6s 8s W N",
        "3p 4p 5p 6p 7p 8p 9p 3s 5s 7s 9s C C",
        "3p 4p 5p 6p 7p 8p 9p 3s 5s 7s 9s F F",
    ]
    layout = make_layout(quads, live_head="3s 4s", rinshan_head="3p 6p 3p 6p")

    def kan(env, pid, legals):
        kans = of_type(legals, ActionType.ANKAN)
        return kans[0] if pid in (0, 1) and kans else None

    env, obs = start(layout)
    run(env, obs, scripted_policy(kan))
    log = env.mjai_log
    assert [e["actor"] for e in log if e["type"] == "ankan"] == [0, 0, 1, 1]
    r = only_result(env)
    assert r.draw.reason == DrawReason.Suukaikan and r.dealer_continues
    assert len(r.dora_indicators) == 5  # four kans


def test_four_kans_by_one_player_are_not_an_abortive_draw():
    quads = [
        "1m 1m 1m 1m 2m 2m 2m 2m 3m 3m 3m 3m 4m",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
    ]
    layout = make_layout(quads, live_head="4m", rinshan_head="4m 4m 9m E")

    def kan(env, pid, legals):
        kans = of_type(legals, ActionType.ANKAN)
        return kans[0] if pid == 0 and kans else None

    env, obs = start(layout)
    run(env, obs, scripted_policy(kan))
    assert only_result(env).draw.reason == DrawReason.Exhaustive


def ron_layout(third_wins):
    hands = [
        "E S W N P F C 1m 4m 7m 1p 4p 7p",
        "2m 3m 4m 5m 6m 7m 2p 3p 4p 5p 6p 7p 8s",
        "3m 4m 5m 6m 7m 8m 2p 3p 4p 5p 6p 7p 8s",
        "4m 5m 6m 3p 4p 5p 6p 7p 8p 2s 3s 4s 8s" if third_wins else "1m 4m 7m 1s 4s 7s 2s 5s 9p 9p 1p 9m 9m",
    ]
    return make_layout(hands, live_head="8s")


def ron_when_possible(env, pid, legals):
    rons = of_type(legals, ActionType.RON)
    return rons[0] if rons else None


def test_sanchahou_is_a_draw_when_the_rules_say_so():
    env, obs = start(ron_layout(True), GameRule(sanchaho_is_draw=True))
    run(env, obs, scripted_policy(ron_when_possible))
    r = only_result(env)
    assert r.draw.reason == DrawReason.Sanchahou
    assert sorted(r.draw.actors) == [1, 2, 3] and r.wins == []
    assert list(r.deltas) == [0, 0, 0, 0] and r.dealer_continues


def test_triple_ron_is_three_wins_otherwise():
    env, obs = start(ron_layout(True), GameRule(sanchaho_is_draw=False), honba=2, kyotaku=2)
    run(env, obs, scripted_policy(ron_when_possible))
    r = only_result(env)
    assert r.draw is None and [w.seat for w in r.wins] == [1, 2, 3]
    for w in r.wins:
        check_win(r, w)
        assert w.from_seat == 0 and not w.is_tsumo and w.win_tile in w.hand
    # The seat next to the discarder takes the honba and the sticks; nobody else does.
    assert [w.honba for w in r.wins] == [2, 0, 0]
    assert [w.riichi_sticks for w in r.wins] == [2, 0, 0]
    assert r.wins[0].points == r.wins[1].points + 600
    assert list(r.deltas) == [sum(w.deltas[i] for w in r.wins) for i in range(4)]
    assert r.riichi_sticks_end == 0 and not r.dealer_continues
    assert r.wins[0].deltas[0] == -(r.wins[0].points)


def test_double_ron_splits_nothing_but_the_first_winner_takes_honba_and_sticks():
    env, obs = start(ron_layout(False), honba=3, kyotaku=1)
    run(env, obs, scripted_policy(ron_when_possible))
    r = only_result(env)
    assert [w.seat for w in r.wins] == [1, 2]
    a, b = r.wins
    check_win(r, a)
    check_win(r, b)
    assert (a.honba, a.riichi_sticks, b.honba, b.riichi_sticks) == (3, 1, 0, 0)
    assert a.deltas[0] == -a.points and b.deltas[0] == -b.points
    assert list(r.deltas) == [a.deltas[i] + b.deltas[i] for i in range(4)]
    assert [y.name for y in a.yaku] == ["Tanyao"] and a.han == 1


NAGASHI_HANDS = [
    "2m 2m 3m 3m 4m 4m 5m 5m 6m 6m 7m 7m 8m",
    "2p 2p 3p 3p 4p 4p 5p 5p 6p 6p 7p 7p 8p",
    "2s 2s 3s 3s 4s 4s 5s 5s 6s 6s 7s 7s 8s",
    "3m 3m 4m 4m 6m 6m 7m 7m 3p 3p 4p 4p 8p",
]
TERMINALS = ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C"]


def nagashi_round(seats, draw_order):
    """A layout where the seats in `seats` only draw terminals and honors.

    `draw_order` is the seat that draws live tile i, for each i; the other draws are tiles
    nobody could use.
    """
    hands = list(NAGASHI_HANDS)
    return hands, [i for i, seat in enumerate(draw_order) if seat in seats]


def make_nagashi_layout(hands, terminal_positions):
    d = Deck()
    hs = [d.take(h) for h in hands]
    taken = {pos: d.take([TERMINALS[n % len(TERMINALS)]])[0] for n, pos in enumerate(terminal_positions)}
    rest = d.rest()
    live = [taken[i] if i in taken else rest.pop(0) for i in range(70)]
    rin = [rest.pop(0) for _ in range(4)]
    dora = [rest.pop(0) for _ in range(5)]
    ura = [rest.pop(0) for _ in range(5)]
    return WallLayout(hs, live, rin, dora, ura)


def mangan_deltas(seats):
    """What nagashi mangan pays: a mangan tsumo from each seat that is not paid itself."""
    expected = [0, 0, 0, 0]
    for s in seats:
        for i in range(4):
            if i != s:
                pay = 4000 if (s == 0 or i == 0) else 2000
                expected[i] -= pay
                expected[s] += pay
    return expected


@pytest.mark.parametrize("seats", [[0], [2], [0, 2]])
def test_nagashi_mangan(seats):
    hands, positions = nagashi_round(seats, [i % 4 for i in range(70)])
    env, obs = start(make_nagashi_layout(hands, positions))
    run(env, obs, scripted_policy(lambda *_: None))
    r = only_result(env)
    assert r.draw.reason == DrawReason.Exhaustive
    assert r.draw.nagashi_seats == seats
    assert list(r.deltas) == mangan_deltas(seats)
    # Noten payments are not made on top. The dealer stays only if tenpai, as in any exhaustive draw.
    assert r.dealer_continues == r.draw.tenpai[0]


def test_a_called_discard_ends_nagashi_mangan():
    # Seat 0 draws only terminals, but seat 1 pons its first discard (1m).
    hands = list(NAGASHI_HANDS)
    hands[1] = "1m 1m 3p 3p 4p 4p 5p 5p 6p 6p 7p 7p 8p"
    # Draw order after the pon: 0, (1 pons: no draw), 2, 3, 0, 1, 2, 3, ...
    order = [0, 2, 3] + [(i + 1) % 4 for i in range(3, 70)]
    positions = [i for i, seat in enumerate(order) if seat == 0]
    env, obs = start(make_nagashi_layout(hands, positions))

    def pon_once(env, pid, legals):
        pons = of_type(legals, ActionType.PON)
        if pid == 1 and pons and not any(e["type"] == "pon" for e in env.mjai_log):
            return pons[0]
        return None

    run(env, obs, scripted_policy(pon_once))
    assert [e["actor"] for e in env.mjai_log if e["type"] == "pon"] == [1]
    r = only_result(env)
    # Seat 0 discarded only terminals and honors, but the first was called.
    discards = [cvt.mjai_to_tid(e["pai"]) // 4 for e in env.mjai_log if e["type"] == "dahai" and e["actor"] == 0]
    assert len(discards) > 10 and all(t % 9 in (0, 8) or t >= 27 for t in discards)
    assert r.draw.reason == DrawReason.Exhaustive and r.draw.nagashi_seats == []
