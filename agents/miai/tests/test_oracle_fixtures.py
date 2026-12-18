# SPDX-License-Identifier: MIT
"""Smoke test of the Mikiri oracle fixtures (README.md, "Reference fixtures"): shapes and internal consistency."""
from __future__ import annotations

import numpy as np
import pytest

from mjagents_miai import oracle  # noqa: E402

STREAMS = oracle.list_streams() if oracle.OracleDir.exists() else []
if not STREAMS:
    pytest.skip("data/miai_oracle fixtures are not generated (README.md: Reference fixtures)", allow_module_level=True)

NOOP = 683


@pytest.mark.parametrize("path", STREAMS + oracle.list_streams(handmade=True))
def test_stream_shapes_and_consistency(path):
    s = oracle.load_stream(path)
    E, F = len(s.events), s.n_frames
    assert s.events[0]["type"] == "start_game" and len(s.session) == E and F > 0
    assert s.cells.shape == (F, 39, 72) and s.cells.dtype == np.int16
    assert s.masks.shape == (F, 684) and s.logits.shape == (F, 684) and s.held.shape == (F, 14)
    assert len(s.actions) == F and s.event_reset.shape == (E,)
    assert np.all(np.diff(s.frame_event) > 0) and s.frame_event[-1] < E
    assert np.all(np.isfinite(s.logits))
    assert s.frame_reset[0] and s.frame_reset.sum() == s.event_reset.sum() - 1  # start_game's reset merges into start_kyoku's
    for f in range(F):
        legal = np.flatnonzero(s.masks[f])
        assert {a for a, _ in s.actions[f]} <= set(legal.tolist())
        if s.masks[f, NOOP]:
            assert len(legal) == 1
            continue
        r = s.session[s.frame_event[f]]
        assert r["acted"] and r["chosen_action"] in legal
        lg = s.logits[f][legal]  # greedy; the oracle breaks exact ties arbitrarily (unstable sort)
        assert s.logits[f][r["chosen_action"]] >= lg.max() - 1e-6
    assert not any(k.startswith("BAD") for k in s.meta["checks"])
