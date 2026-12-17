# SPDX-License-Identifier: Apache-2.0
"""Pao (liability) for daisangen, built from layouts: who pays under each pao rule, tsumo and ron."""

import pytest

from riichienv import ActionType, GameRule, RiichiEnv

from .result_checks import check_win
from .wall_scenarios import make_layout, of_type, scripted_policy

# Seat 1 (not the dealer) pons haku from seat 0, then hatsu and chun from seat 2 (so seat 2 is
# liable), and waits on south: daisangen and tsuuiisou, two yakuman, only one of them by pao.
HANDS = [
    "1m 4m 7m 1p 3p 5p 7p 9p 2s 4s 8s W W",
    "P P F F C C E E E S 4p 8p 6s",
    "2m 5m 8m 2p 6p 9p 1s 3s 5s 7s N N 9m",
    "3m 6m 9m 3p 5p 7p 4s 6s 9s 1s 2s W N",
]
JUNK_TYPES = (12, 16, 23)  # 4p 8p 6s: what seat 1 discards after each pon
PAO_SEAT = 2
UNIT = 32000  # one yakuman for a non-dealer


def layout(tsumo):
    # Draws: seat 0 haku, seat 2 hatsu and chun (called), then junk until the winning tile.
    live = "P F C 9m 2p 3m S" if tsumo else "P F C 9m S"
    return make_layout(HANDS, live_head=live)


def play(tsumo, rule, honba):
    env = RiichiEnv(game_mode=0, seed=1, rule=rule)
    obs = env.start_round(layout(tsumo), [50000] * 4, 0, 0, honba, 0)

    def want(env, pid, legals):
        if pid != 1:
            return None
        win = of_type(legals, ActionType.TSUMO) or of_type(legals, ActionType.RON)
        if win:
            return win[0]
        pons = [a for a in of_type(legals, ActionType.PON) if a.tile // 4 >= 31]
        if pons:
            return pons[0]
        if env.drawn_tile is None:  # after a pon: discard a junk tile, not the dragons or the wait
            junk = [a for a in of_type(legals, ActionType.DISCARD) if a.tile // 4 in JUNK_TYPES]
            return junk[0] if junk else None
        return None

    policy = scripted_policy(want)
    for _ in range(500):
        if env.done():
            break
        obs = env.step(policy(env, obs))
    assert env.done()
    (r,) = env.round_results()
    return env, r


RULES = {
    "tenhou": GameRule(yakuman_pao_is_liability_only=False),
    "majsoul": GameRule(yakuman_pao_is_liability_only=True),
}


def expected(rule, tsumo, honba):
    h = 300 * honba
    d = [0, 0, 0, 0]
    total = 2 * UNIT + h
    d[1] = total
    if rule == "tenhou":
        if tsumo:
            d[PAO_SEAT] = -total  # pao pays everything
        else:
            d[PAO_SEAT] = -(UNIT + h)  # half of the yakuman, and the honba
            d[3] = -UNIT  # the discarder pays the other half
    elif tsumo:
        d[PAO_SEAT] = -(UNIT + h)  # the pao yakuman only (daisangen)
        d[0] -= UNIT // 2  # the other yakuman is paid as usual: dealer 16000
        d[2] -= UNIT // 4  # ... and 8000 each
        d[3] -= UNIT // 4
    else:
        d[PAO_SEAT] = -(UNIT // 2 + h)  # half of the pao yakuman
        d[3] = -(total - (UNIT // 2 + h))  # the discarder pays the rest
    return d


@pytest.mark.parametrize("honba", [0, 2])
@pytest.mark.parametrize("tsumo", [True, False])
@pytest.mark.parametrize("rule", list(RULES))
def test_daisangen_pao(rule, tsumo, honba):
    env, r = play(tsumo, RULES[rule], honba)
    (w,) = r.wins
    check_win(r, w)
    assert sorted(p.id for p in w.yaku) == [37, 39]  # daisangen, tsuuiisou
    assert w.is_yakuman and w.han == 26 and w.seat == 1
    assert w.is_tsumo == tsumo and w.from_seat == (1 if tsumo else 3)
    # Seat 2 fed the last dragon, so it is liable, whoever discarded the winning tile.
    assert w.pao_payer == PAO_SEAT
    assert len(w.melds) == 3
    assert w.points == 2 * UNIT + 300 * honba
    assert list(w.deltas) == expected(rule, tsumo, honba)
    assert list(r.deltas) == expected(rule, tsumo, honba)
