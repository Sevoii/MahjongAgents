# SPDX-License-Identifier: MIT
"""Triple-ron abortive draws through the seat bot's token stream (no weights needed)."""
import pytest
import riichienv_ext as X
from mjagents.seat import player_view

from mjagents_model_s.seat_bot import PASS, RON, ModelSSeatBot

RONNER = ["1m", "2m", "1p", "2p", "3p", "4p", "5p", "6p", "1s", "2s", "3s"]  # + a pair: waits on 3m
HANDS = [["3m", "9m", "9p", "9s", "7s", "7s", "7s", "8s", "8s", "8s", "E", "E", "E"],
         RONNER + ["P", "P"], RONNER + ["F", "F"], RONNER + ["C", "C"]]
MASK = 1 << RON | 1 << PASS
DISCARD = [{"type": "tsumo", "actor": 0, "pai": "N"},
           {"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": False}]
# seat 0 pons 3m, then adds the fourth to it
KAKAN_HANDS = [["3m", "3m", "9m", "9p", "9s", "7s", "7s", "7s", "8s", "8s", "8s", "E", "E"], *HANDS[1:3],
               ["3m", *RONNER[2:], "C", "C", "W"]]
KAKAN = [{"type": "tsumo", "actor": 0, "pai": "N"},
         {"type": "dahai", "actor": 0, "pai": "N", "tsumogiri": True},
         {"type": "tsumo", "actor": 1, "pai": "N"},
         {"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": True},
         {"type": "tsumo", "actor": 2, "pai": "N"},
         {"type": "dahai", "actor": 2, "pai": "N", "tsumogiri": True},
         {"type": "tsumo", "actor": 3, "pai": "S"},
         {"type": "dahai", "actor": 3, "pai": "3m", "tsumogiri": False},
         {"type": "pon", "actor": 0, "target": 3, "pai": "3m", "consumed": ["3m", "3m"]},
         {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
         {"type": "tsumo", "actor": 1, "pai": "S"},
         {"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": True},
         {"type": "tsumo", "actor": 2, "pai": "S"},
         {"type": "dahai", "actor": 2, "pai": "S", "tsumogiri": True},
         {"type": "tsumo", "actor": 3, "pai": "W"},
         {"type": "dahai", "actor": 3, "pai": "W", "tsumogiri": True},
         {"type": "tsumo", "actor": 0, "pai": "3m"},
         {"type": "kakan", "actor": 0, "pai": "3m", "consumed": ["3m", "3m", "3m"]}]


def start_kyoku(hands, honba):
    return {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": honba, "kyotaku": 0, "oya": 0,
            "dora_marker": "9m", "scores": [25000] * 4, "tehais": hands}


@pytest.mark.parametrize("reason", ["sanchaho", "sanchahou"])
@pytest.mark.parametrize("hands,events", [(HANDS, DISCARD), (KAKAN_HANDS, KAKAN)], ids=["discard", "chankan"])
@pytest.mark.parametrize("seat", range(4))
def test_triple_ron_draw(seat, hands, events, reason):
    bot = ModelSSeatBot.__new__(ModelSSeatBot)  # only the token stream: no model
    bot.seats = {}

    def feed(evs):
        bot.observe(seat, [player_view(e, seat) for e in evs])

    feed([{"type": "start_game"}, start_kyoku(hands, 0), *events])
    st = bot.seats[seat]
    if seat != 0:
        st.held = [(RON, MASK, False)]
    feed([{"type": "ryukyoku", "reason": reason, "deltas": [0] * 4}, {"type": "end_kyoku"},
          start_kyoku(HANDS, 1), DISCARD[0]])

    kinds = st.tk.tokens()["kind"].tolist()
    assert kinds.count(X.KINDS["ACT_AGARI"]) == (seat != 0)  # our own ron stays in the stream
    assert kinds.count(X.KINDS["ROUND_START"]) == 2           # and the next round goes on
    assert st.tentative([]).tokens()["kind"].tolist() == kinds


def _bot():
    bot = ModelSSeatBot.__new__(ModelSSeatBot)  # only the token stream: no model
    bot.seats = {}
    return bot


TURN = [{"type": "start_game"}, start_kyoku(HANDS, 0), DISCARD[0]]


@pytest.mark.parametrize("played,kept", [("3m", True), ("N", False)], ids=["ours", "the server's"])
def test_own_answer_counts_only_if_it_was_played(played, kept):
    bot = _bot()
    bot.observe(0, TURN)
    st = bot.seats[0]
    before = st.tk.tokens()["kind"].tolist()
    st.held = [(2, 1 << 2 | 1 << 30, False)]          # 3m
    bot.observe(0, [{"type": "dahai", "actor": 0, "pai": played, "tsumogiri": played == "N"},
                    {"type": "tsumo", "actor": 1, "pai": "?"}])
    pushed = [x for kind, x in st.log if kind == "act"]
    assert len(pushed) == kept and st.held == []
    assert len(st.tk.tokens()["kind"]) > len(before)


def test_stream_starts_over_after_an_event_it_does_not_take():
    bot = _bot()
    bot.observe(0, TURN)
    try:
        bot.observe(0, [{"type": "dahai", "actor": 0, "pai": "not a tile", "tsumogiri": False}])
    except ValueError:
        pass
    bot.seats[0].events.pop()                         # the unreadable one
    bot.observe(0, [DISCARD[1], {"type": "tsumo", "actor": 1, "pai": "?"}])
    whole = _bot()
    whole.observe(0, [*TURN, DISCARD[1], {"type": "tsumo", "actor": 1, "pai": "?"}])
    assert bot.seats[0].tk.tokens()["kind"].tolist() == whole.seats[0].tk.tokens()["kind"].tolist()
