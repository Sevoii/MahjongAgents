# SPDX-License-Identifier: MIT
"""Build a pretraining index restricted to seats at or above a Tenhou dan code, for data.seat = "index".

Copies the main index (same shards, splits and exclusions), keeps only games with at least one such seat and adds a
`seat_mask` column (bit i = seat i qualifies). Dan codes: 16 7-dan, 17 8-dan, 18 9-dan, 19 10-dan, 20 Tenhou-i.

Usage:
    .venv/Scripts/python.exe scripts/build_dan_index.py --min-dan 19 --out data/index_10d
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjtrain_model_s.data.index import load_index, save_index, shards_root  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=str(ROOT / "data" / "index" / "games.npz"))
    ap.add_argument("--min-dan", type=int, required=True)
    ap.add_argument("--out", required=True, help="output index dir")
    args = ap.parse_args(argv)
    ix = load_index(args.index)
    root = shards_root(ix, args.index)
    mask = np.zeros(len(ix["keep"]), np.uint8)
    for sid, name in enumerate(ix["shards"]):
        rows = np.flatnonzero(ix["shard"] == sid)
        with np.load(root / str(name)) as z:
            dan = z["g_dan"][ix["local"][rows]]
        ok = (dan >= args.min_dan) & (dan != 255)
        mask[rows] = (ok * (1 << np.arange(4))).sum(1).astype(np.uint8)
    keep = ix["keep"] & (mask > 0)
    sel = {k: v[keep] for k, v in ix.items() if k not in ("shards", "shards_dir")}
    sel["seat_mask"] = mask[keep]
    sel.update(shards=ix["shards"], shards_dir=np.array(str(root.resolve())))
    seats = np.unpackbits(sel["seat_mask"][:, None], axis=1)[:, 4:].sum(1)
    stats = {"source_index": str(Path(args.index).resolve()), "min_dan": args.min_dan, "parsed_games": int(keep.sum()),
             "seats": int(seats.sum()), "seats_per_split": {s: int(seats[sel["split"] == c].sum()) for s, c in
                                                            (("train", 0), ("val", 1), ("test", 2))},
             "exclusion_reasons": {}}
    save_index(Path(args.out), sel, stats)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
