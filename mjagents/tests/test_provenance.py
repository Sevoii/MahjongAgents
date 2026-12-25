# SPDX-License-Identifier: MIT
"""Fingerprints, options per agent, fallbacks and the note for matches with few walls."""
import numpy as np
import pytest

from mjagents import default_env_factory, load_agent, play_match
from mjagents.provenance import describe, engine, file_sha256
from mjagents.stream import fallback_entry


def test_describe_changes_with_weights_and_options(tmp_path):
    a = load_agent("random", seed=1)
    w = tmp_path / "w.bin"
    w.write_bytes(b"one")
    a.weights_path = w
    first = describe(a)
    assert first["weights"] == {"file": "w.bin", "sha256": file_sha256(w)} and first["options"] == {"seed": 1}
    assert first["code"] == describe(load_agent("random"))["code"]
    w.write_bytes(b"another")
    assert describe(a)["weights"] != first["weights"] and describe(load_agent("random", seed=2))["options"] != first["options"]
    assert any(n.startswith("riichienv") for n in engine())
    a.weights_path = tmp_path / "gone"
    with pytest.raises(FileNotFoundError):
        describe(a)


@pytest.mark.parametrize("ids,tsumogiri,want", [
    ([3, 45, 43], [0, 0, 0], 2),      # win
    ([3, 38, 45], [0, 0, 0], 2),      # pass
    ([3, 9, 9], [0, 0, 1], 2),        # the drawn tile
    ([42, 9, 3], [0, 0, 0], 2)])      # lowest id
def test_fallback_order(ids, tsumogiri, want):
    assert fallback_entry(ids, tsumogiri) == want


def test_match_result_says_who_played():
    r = play_match(default_env_factory(threads=1), {"a": load_agent("random", seed=3), "b": load_agent("first")},
                   [["a", "b", "b", "b"], ["b", "a", "b", "b"]], 2, seed=0, slots=4)
    assert np.asarray(r.ranks).shape[:2] == (2, 2)
    p = r.to_dict()["provenance"]
    assert set(p["agents"]) == {"a", "b"} and p["agents"]["a"]["options"] == {"seed": 3}
    assert p["agents"]["a"]["class"] != p["agents"]["b"]["class"] and p["engine"]
