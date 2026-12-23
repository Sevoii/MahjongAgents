# SPDX-License-Identifier: GPL-3.0-or-later
"""Reader for the files written by java/EncodeViews.java (format: docs/encoding-format.md).

    shard = Shard("data/encoded/tenhou/shard-00000")
    view = shard.view("2020012702gm-0029-0000-5debfa3f", 0)      # or shard.view_at(i)
    view.meta["seat"], view.meta["chosen"], ...                    # per-decision int32 columns, each [D]
    d = view.decision(5)                                           # dict Tensor name -> ndarray, HostBatch shapes, row 0
    view.crc32(5)                                                  # recomputed crc of the canonical full encoding

BF16 regions are returned as raw uint16 (`bf16_to_f32` converts).  Nothing is rescaled: the values are exactly the
bits Epsilon's Tokenizer wrote into the HostBatch (scalar fields are already divided by their field scale).
"""
import json
import zlib
from pathlib import Path

import numpy as np

DTYPES = {"U8": np.uint8, "BF16": np.uint16, "FP32": np.float32, "I32": np.int32}


def bf16_to_f32(a):
    """uint16 bfloat16 bit patterns -> float32 (exact)."""
    return (np.asarray(a, dtype=np.uint32) << 16).view(np.float32)


class Shard:
    def __init__(self, prefix):
        self.prefix = str(prefix)
        with open(self.prefix + ".json", encoding="utf-8") as f:
            idx = json.load(f)
        self.header, self.index, self.games, self.stats = idx["header"], idx["views"], idx["games"], idx["stats"]
        self.tensors = self.header["tensors"]
        self.fixed = self.header["fixed_tokens"]
        bin_path = Path(self.prefix + ".bin")
        # a shard whose games all failed has a 0-byte .bin (np.memmap cannot map an empty file)
        self.data = (np.memmap(bin_path, dtype=np.uint8, mode="r") if bin_path.stat().st_size
                     else np.zeros(0, dtype=np.uint8))
        self._by_key = {(v["game"], v["seat"]): i for i, v in enumerate(self.index)}

    def __len__(self):
        return len(self.index)

    def view(self, game, seat):
        return self.view_at(self._by_key[(game, seat)])

    def view_at(self, i):
        info = self.index[i]
        return View(self, info, self.data[info["offset"]: info["offset"] + info["length"]])


class View:
    def __init__(self, shard, info, buf, raw=False):
        # raw=True: `buf` is already the uncompressed block (epsilon-service replies); `info` is then unused
        self.shard, self.info = shard, info
        h = shard.header
        if not raw:
            buf = zlib.decompress(bytes(buf))
            assert len(buf) == info["raw_length"], (len(buf), info["raw_length"])
        self.block = buf               # the uncompressed block (epsilon_rs.GraphInputs reads it)
        D, T, A, E = (int(x) for x in np.frombuffer(buf[:16], dtype="<i4"))
        self.D, self.sumT, self.sumA, self.sumE = D, T, A, E
        pos = 16

        def take(dtype, count):
            nonlocal pos
            dt = np.dtype(dtype).newbyteorder("<")
            arr = np.frombuffer(buf, dtype=dt, count=count, offset=pos)
            pos += count * dt.itemsize
            return arr

        cols = h["meta_columns"]
        meta = take(np.int32, D * len(cols)).reshape(D, len(cols))
        self.meta = {c: meta[:, k] for k, c in enumerate(cols)}
        self.arrays = {}
        n = {"ROW": D, "SEAT": 4 * D, "TILE": 34 * D, "TOKEN": shard.fixed * D, "EVENT": E, "TRANSITION": T, "ACTION": A}
        for t in shard.tensors:
            cnt = n[t["axis"]]
            a = take(DTYPES[t["dtype"]], cnt * t["width"]).reshape(cnt, t["width"])
            self.arrays[t["name"]] = a  # RELATION: the fixed (round/seat/tile) tokens only, [D*fixed, w]
            if t["name"] == "RELATION":
                self.ev_rel = take(np.uint8, E * t["width"]).reshape(E, t["width"])
        self.action_code = take(np.int32, A)
        self.prior_shanten = take(np.float32, A)
        self.prior_ukeire = take(np.float32, A)
        assert pos == len(buf), (pos, len(buf))
        self.trans_off = np.concatenate([[0], np.cumsum(self.meta["n_trans"])]).astype(np.int64)
        self.act_off = np.concatenate([[0], np.cumsum(self.meta["n_act"])]).astype(np.int64)

    def events(self, d):
        """Event tokens of decision d: (category u8 [n,w], scalar u16 [n,w], relation u8 [n,w])."""
        s, n = int(self.meta["event_start"][d]), int(self.meta["n_event"][d])
        return self.arrays["EVENT_CATEGORY"][s:s + n], self.arrays["EVENT_SCALAR"][s:s + n], self.ev_rel[s:s + n]

    def legal_codes(self, d):
        """Action.toIndex() of the legal actions in network output-column order."""
        return self.action_code[self.act_off[d]:self.act_off[d + 1]]

    def decision(self, d):
        """All HostBatch regions of decision d as a 1-row batch: name -> ndarray [count(axis), width]."""
        fx = self.shard.fixed
        out = {}
        a = self.arrays
        t0, t1, a0, a1 = self.trans_off[d], self.trans_off[d + 1], self.act_off[d], self.act_off[d + 1]
        cat, scal, rel = self.events(d)
        for t in self.shard.tensors:
            name, ax = t["name"], t["axis"]
            if name == "EVENT_CATEGORY": out[name] = cat
            elif name == "EVENT_SCALAR": out[name] = scal
            elif name == "RELATION": out[name] = np.concatenate([a[name][d * fx:(d + 1) * fx], rel])
            elif ax == "ROW": out[name] = a[name][d:d + 1]
            elif ax == "SEAT": out[name] = a[name][4 * d:4 * d + 4]
            elif ax == "TILE": out[name] = a[name][34 * d:34 * d + 34]
            elif ax == "TRANSITION": out[name] = a[name][t0:t1]
            elif ax == "ACTION": out[name] = a[name][a0:a1]
            else: raise KeyError(name)
        return out

    def crc32(self, d):
        """crc32 of the whole per-decision record (compare meta['crc32']): every Tensor region in enum order (exact
        HostBatch bytes, RELATION = fixed ++ event part), then the meta columns except event_start and crc32 (int32 LE,
        column order), then action codes (int32), prior_shanten, prior_ukeire (float32)."""
        crc = 0
        for arr in self.decision(d).values():
            crc = zlib.crc32(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(), crc)
        cols = [c for c in self.meta if c not in ("event_start", "crc32")]
        crc = zlib.crc32(np.array([self.meta[c][d] for c in cols], dtype="<i4").tobytes(), crc)
        a0, a1 = self.act_off[d], self.act_off[d + 1]
        crc = zlib.crc32(self.action_code[a0:a1].astype("<i4").tobytes(), crc)
        crc = zlib.crc32(self.prior_shanten[a0:a1].astype("<f4").tobytes(), crc)
        return zlib.crc32(self.prior_ukeire[a0:a1].astype("<f4").tobytes(), crc)

    def check(self, every=1):
        """Recompute the crc of every `every`-th decision and compare with what Java wrote; returns #checked."""
        want = self.meta["crc32"].astype(np.uint32)
        n = 0
        for d in range(0, self.D, every):
            if self.crc32(d) != int(want[d]):
                raise AssertionError(f"crc mismatch {self.info['game']} seat {self.info['seat']} decision {d}")
            n += 1
        return n
