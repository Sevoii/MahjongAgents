# SPDX-License-Identifier: MIT
"""Loader for the Mikiri oracle fixtures recorded from the upstream engine (see README.md, "Reference fixtures")."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

# <repo>/data/miai_oracle (gitignored); MIAI_ORACLE_DIR overrides
OracleDir = Path(os.environ.get("MIAI_ORACLE_DIR", Path(__file__).resolve().parents[4] / "data" / "miai_oracle"))


@dataclass
class OracleStream:
    name: str
    seat: int
    bot: str
    events: List[dict]            # mjai events exactly as fed to the session / projector (E)
    session: List[dict]           # per event: {"acted", "frames_consumed", "chosen_action", "reply"} (E)
    frame_event: np.ndarray       # [F] int32  index of the event that produced each frame
    frame_reset: np.ndarray       # [F] bool   the ring was reset between the previous frame and this one
    cells: np.ndarray             # [F, keys, slots] int16
    masks: np.ndarray             # [F, actions] uint8 legal mask (last action = NOOP: "no decision")
    held: np.ndarray              # [F, 14] int8 viewer's distinct physical tile ids (hand37), -1 padded
    logits: np.ndarray            # [F, actions] float32 actor logits from model.advance on a per-stream ring
    actions: List[List[list]]     # per frame: [[policy_id, mjai_event], ...] for every legal id
    event_reset: np.ndarray       # [E] bool   event is start_game / start_kyoku (ring reset)
    meta: dict

    @property
    def n_frames(self) -> int:
        return len(self.frame_event)

    def held_tiles(self, f: int) -> List[int]:
        return [int(x) for x in self.held[f] if x >= 0]


def load_stream(path) -> OracleStream:
    """Load one stream from ``<stem>.npz`` (or ``<stem>`` / ``<stem>.json``); the JSON sidecar sits beside it."""
    p = Path(path)
    stem = p.with_suffix("") if p.suffix in (".npz", ".json") else p
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    z = np.load(stem.with_suffix(".npz"))
    return OracleStream(
        name=stem.name, seat=meta["seat"], bot=meta["bot"], events=meta["events"], session=meta["session"],
        frame_event=z["frame_event"], frame_reset=z["frame_reset"].astype(bool), cells=z["cells"], masks=z["masks"],
        held=z["held"], logits=z["logits"], actions=meta["actions"], event_reset=z["event_reset"].astype(bool),
        meta=meta)


def list_streams(root: Optional[Path] = None, handmade: bool = False) -> List[Path]:
    root = Path(root) if root else OracleDir
    if handmade:
        root = root / "handmade"
    return sorted(p for p in root.glob("*.npz") if p.stem != "dp_cases")   # dp_cases.npz is the DP fixture, not a stream
