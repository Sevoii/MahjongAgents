# SPDX-License-Identifier: MIT
"""Parity of the Rust Mikiri encoder (`miai_rs.MikiriEncoder`: event application, frame projection, decision
gating, pending riichi, policy id -> mjai action) against the oracle fixtures written by
the reference tooling (upstream engine; `data/miai_oracle/`, gitignored).

Every stream (80 seat streams of 20 hanchan + the hand-made scenarios) is fed event by event; frame by frame the
`cells`, `mask`, `held`, action tables, frame/event alignment, ring resets, `acted`, the chosen replies and the cached
riichi discard must be identical. Skipped when the fixtures are absent."""
from __future__ import annotations

import time

import numpy as np
import pytest

X = pytest.importorskip("miai_rs")

from mjagents_miai.oracle import OracleDir, list_streams, load_stream  # noqa: E402

STREAMS = (list_streams() + list_streams(handmade=True)) if OracleDir.exists() else []

# only the parity tests need the fixtures; the API-contract tests below run without them
needs_fixtures = pytest.mark.skipif(not STREAMS, reason="data/miai_oracle fixtures absent")

NOOP = 683


def _cell_diff(a: np.ndarray, b: np.ndarray) -> str:
    idx = np.argwhere(a != b)
    return "; ".join(f"cell[{k},{s}]: rust {a[k, s]} != oracle {b[k, s]}" for k, s in idx[:6]) + f" ({len(idx)} cells)"


def check_stream(path) -> dict:
    """Run one stream, raise AssertionError with context on the first mismatch. Returns counters."""
    st = load_stream(path)
    enc = X.MikiriEncoder(st.seat, st.bot)
    frame_of = {int(e): f for f, e in enumerate(st.frame_event)}
    n_frames = n_cached = n_acted = 0

    def fail(i, msg):
        e = st.events[i]
        raise AssertionError(f"{st.name} event {i} {e['type']} {e}: {msg}")

    for i, e in enumerate(st.events):
        s = st.session[i]
        r = enc.consume_reach(e)
        if r is not None:
            if i in frame_of:
                fail(i, "cached riichi answer but the oracle emitted a frame")
            if not (s["acted"] and s["frames_consumed"] == 0 and r[0] == s["chosen_action"] and r[1] == s["reply"]):
                fail(i, f"cached riichi: rust {r} vs oracle session {s}")
            n_cached += 1
            continue
        fr = enc.apply(e)
        if enc.last_event_reset != bool(st.event_reset[i]):
            fail(i, f"ring reset flag {enc.last_event_reset} != {bool(st.event_reset[i])}")
        f = frame_of.get(i)
        if fr is None:
            if f is not None:
                fail(i, f"oracle has frame {f}, rust none")
            if s["acted"] or s["frames_consumed"]:
                fail(i, f"no frame but oracle session {s}")
            continue
        if f is None:
            fail(i, "rust emitted a frame, oracle none")
        n_frames += 1
        cells = fr.cells
        assert cells.dtype == np.int16 and cells.shape == (39, 72)
        if not np.array_equal(cells, st.cells[f]):
            fail(i, "cells differ: " + _cell_diff(cells, st.cells[f]))
        if not np.array_equal(fr.mask, st.masks[f]):
            d = np.flatnonzero(fr.mask != st.masks[f])
            fail(i, f"mask differs at ids {d[:10].tolist()}")
        if list(fr.held) != st.held_tiles(f):
            fail(i, f"held {list(fr.held)} != {st.held_tiles(f)}")
        if fr.reset != bool(st.frame_reset[f]):
            fail(i, f"frame reset {fr.reset} != {bool(st.frame_reset[f])}")
        got = [[a, d] for a, d in fr.actions]
        if got != st.actions[f]:
            fail(i, f"action table differs: rust {got[:4]}... vs oracle {st.actions[f][:4]}...")
        if s["frames_consumed"] != 1:
            fail(i, f"oracle session frames_consumed {s['frames_consumed']}")
        if fr.acted != s["acted"]:
            fail(i, f"acted {fr.acted} != oracle {s['acted']}")
        if fr.acted:
            n_acted += 1
            if not fr.mask[s["chosen_action"]] or fr.mask[NOOP]:
                fail(i, f"oracle chose illegal id {s['chosen_action']}")
            reply = enc.choose(s["chosen_action"])
            if reply != s["reply"]:
                fail(i, f"reply {reply} != oracle {s['reply']}")
    assert n_frames == st.n_frames, f"{st.name}: {n_frames} frames vs {st.n_frames}"
    return {"frames": n_frames, "cached_riichi": n_cached, "acted": n_acted}


@needs_fixtures
@pytest.mark.parametrize("path", STREAMS, ids=[p.stem for p in STREAMS])
def test_stream_parity(path):
    check_stream(path)


@needs_fixtures
def test_throughput_report(capsys):
    """Not an assertion: events/s of the encoder on one core (apply only, no network)."""
    streams = [load_stream(p) for p in STREAMS[:8]]
    n = 0
    t0 = time.perf_counter()
    for st in streams:
        enc = X.MikiriEncoder(st.seat, st.bot)
        for e in st.events:
            if enc.consume_reach(e) is None:
                enc.apply(e)
            n += 1
    dt = time.perf_counter() - t0
    with capsys.disabled():
        print(f"\nmikiri encoder: {n} events in {dt:.2f}s = {n / dt:.0f} events/s (dict input, frames materialised)")
    assert n > 0


def test_bad_inputs():
    with pytest.raises(ValueError):
        X.MikiriEncoder(4, "A")
    with pytest.raises(ValueError):
        X.MikiriEncoder(0, "Z")
    enc = X.MikiriEncoder(0, "B")
    with pytest.raises(ValueError):
        enc.apply({"type": "kita", "actor": 0, "pai": "N"})
    with pytest.raises(ValueError):
        enc.choose(683)


# ---- API-contract / robustness (no oracle fixtures needed) -------------------------------------------------------

def _hand13():
    return ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "S", "S"]


def _start(scores=(25000, 25000, 25000, 25000), tehais=None, **kw):
    ev = {"type": "start_kyoku", "bakaze": "E", "dora_marker": "9s", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
          "scores": list(scores), "tehais": tehais or [_hand13()] + [["?"] * 13] * 3}
    ev.update(kw)
    return ev


def _riichi_enc():
    """Viewer 0 in tenpai, just drew C: a riichi tsumogiri is legal. Returns (encoder, riichi id, plain discard id)."""
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    fr = enc.apply({"type": "tsumo", "actor": 0, "pai": "C"})
    rid = next(i for i, a in fr.actions if a["type"] == "reach_dahai" and a["pai"] == "C" and a["tsumogiri"])
    plain = next(i for i, a in fr.actions if a["type"] == "dahai" and a["pai"] == "C" and a["tsumogiri"])
    return enc, rid, plain


def test_choose_requires_a_legal_current_frame():
    enc = X.MikiriEncoder(0, "B")
    with pytest.raises(ValueError):  # no frame yet
        enc.choose(0)
    enc.apply(_start())
    fr = enc.apply({"type": "tsumo", "actor": 0, "pai": "C"})
    illegal = int(np.flatnonzero(fr.mask == 0)[0])
    with pytest.raises(ValueError):
        enc.choose(illegal)
    with pytest.raises(ValueError):
        enc.choose(-1)
    with pytest.raises(ValueError):
        enc.choose(10_000)
    legal = fr.actions[0][0]
    enc.choose(legal)
    # any later apply clears the frame: choosing again is refused
    enc.apply({"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": True})
    with pytest.raises(ValueError):
        enc.choose(legal)


def test_non_riichi_choose_clears_stale_pending_riichi():
    enc, rid, plain = _riichi_enc()
    enc.choose(rid)
    assert enc.pending_riichi == rid
    enc.choose(plain)  # the caller changed its mind on the same frame
    assert enc.pending_riichi == -1


def test_reach_while_pending_without_consume_raises_and_is_recoverable():
    enc, rid, _ = _riichi_enc()
    enc.choose(rid)
    reach = {"type": "reach", "actor": 0}
    with pytest.raises(ValueError):
        enc.apply(reach)
    assert enc.pending_riichi == rid  # not silently cleared, not poisoned
    r = enc.consume_reach(reach)
    assert r is not None and r[0] == rid


def test_failed_apply_poisons_the_encoder():
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    with pytest.raises(ValueError) as ei:
        enc.apply({"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False})  # viewer holds no 5m
    first = str(ei.value)
    for call in (lambda: enc.apply({"type": "tsumo", "actor": 0, "pai": "C"}),
                 lambda: enc.consume_reach({"type": "reach", "actor": 0}),
                 lambda: enc.choose(0),
                 lambda: enc.action_to_mjai(0)):
        with pytest.raises(RuntimeError, match="error state after") as e2:
            call()
        assert first in str(e2.value)


def test_unparsable_event_does_not_poison():
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    with pytest.raises(ValueError):
        enc.apply({"type": "tsumo", "actor": 99999999999, "pai": "C"})  # rejected while parsing, state untouched
    assert enc.apply({"type": "tsumo", "actor": 0, "pai": "C"}) is not None


@pytest.mark.parametrize("ev", [
    {"type": "tsumo", "actor": 2**31, "pai": "C"},
    {"type": "tsumo", "actor": -2**31 - 1, "pai": "C"},
    _start(oya=2**40),
    _start(kyoku=2**32 + 1),
    _start(honba=2**31),
    _start(scores=(25000, 25000, 25000, 2**31)),
    _start(scores=(25000, 25000, "x", 25000)),
    _start(scores=(25000, 25000, 25000.5, 25000)),
])
def test_out_of_range_or_non_integer_numbers_are_rejected(ev):
    with pytest.raises(ValueError):
        X.MikiriEncoder(0, "B").apply(ev)


def test_hora_ryukyoku_field_types_are_checked():
    base = {"type": "ryukyoku", "scores": [25000] * 4}
    for bad in ({**base, "scores": [25000, "a", 1, 2]}, {**base, "deltas": [0, 0, 0, 2**31]},
                {**base, "reason": 5}, {**base, "reason": ["x"]}):
        enc = X.MikiriEncoder(0, "B")
        enc.apply(_start())
        with pytest.raises(ValueError):
            enc.apply(bad)
    # absent optional fields stay fine
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    assert enc.apply({"type": "ryukyoku"}) is not None


def test_three_seat_start_kyoku_rejected():
    enc = X.MikiriEncoder(0, "B")
    with pytest.raises(ValueError):
        enc.apply(_start(scores=(35000, 35000, 35000), tehais=[_hand13(), ["?"] * 13, ["?"] * 13]))
    with pytest.raises(RuntimeError):  # and the failure poisoned it
        enc.apply(_start())


def test_viewer_removing_a_tile_it_does_not_hold_is_an_error():
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    with pytest.raises(ValueError):
        enc.apply({"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": False})
    # opponents' hidden hands stay lenient
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    enc.apply({"type": "tsumo", "actor": 1, "pai": "?"})
    enc.apply({"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": True})


def test_held_is_a_tuple_on_frame_and_encoder():
    enc = X.MikiriEncoder(0, "B")
    enc.apply(_start())
    fr = enc.apply({"type": "tsumo", "actor": 0, "pai": "C"})
    assert isinstance(fr.held, tuple) and isinstance(enc.held, tuple) and fr.held == enc.held
