# SPDX-License-Identifier: MIT
"""The pxr agent on riichienv_ext.VecEnv.

* ``test_seats_take_poll_legal_lists``: ``pxr_rs.Seats`` takes a row's legal list as the poll has it and answers a
  one-action row at once (no weights needed).
* ``test_conformance_with_exact_moves``: vs random and four-seat self-play through ``check_agent`` (``play_match``
  passes ``agent.exact`` to ``env.step``, and ``pxr_rs.Seats`` checks every seat's events against the game's).

Parity with upstream pxr-mahjong (its own pxr_rs built on yamawake, its runner) was checked once, locally: see
``agents/pxr/README.md``.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pxr_rs = pytest.importorskip("pxr_rs")
pytest.importorskip("riichienv_ext")

from mjagents.testing import check_agent  # noqa: E402
from mjagents_pxr import make_agent  # noqa: E402
from mjagents_pxr.paths import MODELS, default_model, models  # noqa: E402

START = [json.dumps({"type": "start_game", "names": ["a", "b", "c", "d"]}),
         json.dumps({"type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1, "honba": 0, "kyotaku": 0,
                     "oya": 0, "scores": [25000] * 4,
                     "tehais": [["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"]]
                     + [["?"] * 13] * 3}),
         json.dumps({"type": "tsumo", "actor": 0, "pai": "5p"})]


def test_seats_take_poll_legal_lists():
    seats = pxr_rs.Seats(4, 1)
    # one legal action (a discard of the drawn 5p, 136-id 4 * 13 + 1): played without the policy, place 0
    assert seats.add(0, 0, START, [(0, 53, [])], 53) == 0


def _weights_present() -> bool:
    return (MODELS / models()[default_model()]["path"]).exists()


@pytest.mark.skipif(not _weights_present(), reason="pxr weights absent (agents/pxr/weights/README.md)")
def test_conformance_with_exact_moves():
    agent_box = {}

    def make():
        agent_box["a"] = make_agent(device="cpu")
        return agent_box["a"]

    res = check_agent(make, n_walls=1)
    stats = agent_box["a"].stats
    assert stats["decisions"] > 0 and stats["asked"] > 0
    assert res["vs_random"].ranks.shape[-1] == 4
