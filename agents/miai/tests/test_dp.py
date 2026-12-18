# SPDX-License-Identifier: MIT
"""Parity of the Rust hand-distance DPs (miai_rs.private_distances[_batch]) against recorded reference outputs.

`data/miai_oracle/dp_cases.npz` (gitignored, see PORT.md) holds seeded random legal 4p hands with melds plus edge hands
over all 16 (seat wind, round wind) pairs, with the reference `tile_struct`, `seat_yaku` and wait masks. Skipped if absent."""
from __future__ import annotations

import numpy as np
import pytest

X = pytest.importorskip("miai_rs")
from mjagents_miai.oracle import OracleDir

PATH = OracleDir / "dp_cases.npz"
pytestmark = pytest.mark.skipif(not PATH.exists(), reason="data/miai_oracle/dp_cases.npz missing (PORT.md)")

EMPTY = 65535


@pytest.fixture(scope="module")
def cases():
    return np.load(PATH)


def _mismatches(H, M, MC, SW, RW, ts, sy, wt):
    chunk, bad = 50000, []
    for o in range(0, len(H), chunk):
        s = slice(o, o + chunk)
        r_ts, r_sy, r_wt = X.private_distances_batch(H[s], M[s], MC[s], SW[s], RW[s], threads=2)
        b = (r_ts != ts[s]).any(axis=(1, 2)) | (r_sy != sy[s]).any(axis=1) | (r_wt != wt[s]).any(axis=1)
        bad += (np.flatnonzero(b) + o).tolist()
    return bad


def test_random_hands(cases):
    c = cases
    bad = _mismatches(c["H"], c["M"], c["MC"], c["SW"], c["RW"], c["ts"], c["sy"], c["wt"])
    assert len(c["H"]) >= 1000 and not bad, f"{len(bad)} mismatches, first {bad[:5]}"


def test_edge_hands(cases):
    c = cases
    bad = _mismatches(c["eH"], c["eM"], c["eMC"], c["eSW"], c["eRW"], c["ets"], c["esy"], c["ewt"])
    assert len(c["eH"]) > 50 * 16 and not bad, f"{len(bad)} mismatches, first {bad[:5]}"


def test_single_matches_batch_and_errors(cases):
    c = cases
    n = 300
    b_ts, b_sy, b_wt = X.private_distances_batch(c["H"][:n], c["M"][:n], c["MC"][:n], c["SW"][:n], c["RW"][:n])
    for i in range(0, n, 7):
        ts, sy, wt = X.private_distances(c["H"][i].tolist(), c["M"][i].tolist(), int(c["MC"][i]), int(c["SW"][i]), int(c["RW"][i]))
        assert (ts == b_ts[i]).all() and (sy == b_sy[i]).all() and (wt == b_wt[i]).all()
        assert ts.shape == (34, 16) and sy.shape == (16,) and wt.shape == (35,) and wt.dtype == np.uint64
    z = [0] * 34
    pk = lambda a, t, s: a | (t << 7) | (s << 13)
    for args in [(z, [EMPTY] * 4, 5, 0, 0), (z, [EMPTY] * 4, 0, 4, 0), (z[:33], [EMPTY] * 4, 0, 0, 0),
                 ([5] + z[1:], [EMPTY] * 4, 0, 0, 0), (z, [pk(1, 3, 1)] + [EMPTY] * 3, 1, 0, 0),
                 (z, [pk(80, 0, 1)] + [EMPTY] * 3, 1, 0, 0)]:
        with pytest.raises(ValueError):
            X.private_distances(*args)
