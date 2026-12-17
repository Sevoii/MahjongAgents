# SPDX-License-Identifier: MIT
from mjagents import load_seat_bot
from riichilab import RiichiLabClient


def test_tsumogiri_local_game():
    scores, ranks, _ = RiichiLabClient(load_seat_bot("tsumogiri"), None, mode="validate").test_local()
    assert sorted(ranks) == [1, 2, 3, 4]
