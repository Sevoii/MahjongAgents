# SPDX-License-Identifier: Apache-2.0
"""Checks that every win record must pass, whatever game it came from."""

from riichienv import calculate_score
from riichienv import convert as cvt

YAKU_CHANKAN, YAKU_RINSHAN, YAKU_HAITEI, YAKU_HOUTEI, YAKU_TSUMO = 3, 4, 5, 6, 1
YAKU_RIICHI, YAKU_DOUBLE_RIICHI, YAKU_IPPATSU = 2, 18, 30


def mjai(tiles):
    return [cvt.tid_to_mjai(t) for t in tiles]


def expected_points(win, oya):
    """The engine's own table: points a win is worth, from han, fu and honba."""
    han = win.han if win.is_yakuman else min(win.han, 13)
    score = calculate_score(han, win.fu, win.seat == oya, win.is_tsumo, win.honba, 4)
    return score.total if win.is_tsumo else score.pay_ron


def check_win(r, win):
    assert sum(y.han for y in win.yaku) == win.han, (win, [(y.name, y.han) for y in win.yaku])
    assert win.points == expected_points(win, r.oya), (win, r)
    ids = {y.id for y in win.yaku}
    if not win.is_yakuman:  # a yakuman hand does not list the ordinary yaku
        assert (YAKU_CHANKAN in ids) == win.chankan
        assert (YAKU_RINSHAN in ids) == win.rinshan
        assert (YAKU_HAITEI in ids) == win.haitei
        assert (YAKU_HOUTEI in ids) == win.houtei
        assert bool(ids & {YAKU_RIICHI, YAKU_DOUBLE_RIICHI}) == win.riichi
        assert (YAKU_DOUBLE_RIICHI in ids) == win.double_riichi
        assert (YAKU_IPPATSU in ids) == win.ippatsu
    if win.is_tsumo:
        assert win.from_seat == win.seat and not win.chankan and not win.houtei
    else:
        assert win.from_seat != win.seat and not win.rinshan and not win.haitei
    if win.is_yakuman:
        assert win.han % 13 == 0 and all(y.han in (13, 26) for y in win.yaku)
    # The winner's score change: the payments and the riichi sticks they took.
    assert win.deltas[win.seat] == win.points + 1000 * win.riichi_sticks
    assert sum(win.deltas) == 1000 * win.riichi_sticks
    assert (not win.riichi) == (win.ura_indicators == [])
    assert len(win.ura_indicators) in (0, len(win.dora_indicators))
    assert win.win_tile in win.hand if not win.is_tsumo else True
    assert len(win.hand) + 3 * len(win.melds) == 14 or any(len(m.tiles) == 4 for m in win.melds)
