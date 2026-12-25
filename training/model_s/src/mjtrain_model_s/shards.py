"""Minimal reader for shards written by bot/preprocess.py (schema documented there).

A shard is a compressed .npz, so arrays cannot be memory-mapped; instead each
shard is loaded lazily (on first access, one array at a time via np.load) and
kept while iterating it. A shard of 20k games is ~110 MB compressed and roughly
0.5 GB once decompressed.

Example:
    from mjtrain_model_s.shards import ShardDataset, Shard

    ds = ShardDataset("data/shards", split="train",
                      game_filter=lambda m: (m["dan"] >= 16).all(axis=1))  # all 4 players >= 7-dan
    for game in ds:                 # one dict per game
        ev = game["events"]         # dict of per-event arrays (type, actor, target, pai,
                                    #   consumed[N,4], flags), all hidden info included
        dec = game["decisions"]     # dict: player, event_row (game-local), action,
                                    #   mask (u64 bitset), kan_select, kyoku, at_turn
        ky, oc = game["kyoku"], game["outcome"]   # event_row is game-local too
        meta = game["meta"]         # log_id, names, dan, rate, final_scores, ...
        break

    # Multi-worker loading (e.g. torch IterableDataset): give each worker a
    # disjoint subset of shards.
    ds_w = ds.subset(worker_id, num_workers)

    # Exact mjai events of one game:
    from mjtrain_model_s.shards import decode_game
    sh = Shard("data/shards/shard_01000001.npz")
    events = decode_game(sh, 0)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

EV_COLS = {"ev_type": "type", "ev_actor": "actor", "ev_target": "target", "ev_pai": "pai",
           "ev_consumed": "consumed", "ev_flags": "flags"}
KY_COLS = ["bakaze", "kyoku", "honba", "kyotaku", "oya", "dora_marker", "scores", "tehais",
           "event_row"]
OC_COLS = ["kind", "actor", "target", "deltas", "ura_markers", "event_row"]
DEC_COLS = ["player", "event_row", "action", "mask", "kan_select", "kyoku", "at_turn"]
META_COLS = ["db_id", "log_id", "names", "kyoku_first", "aka_flag", "final_scores",
             "rank_by_player", "dan", "rate", "go_type", "lobby", "is_val"]


class Shard:
    """Lazily-loaded shard; behaves like a read-only mapping of array name -> ndarray."""

    def __init__(self, path):
        self.path = Path(path)
        self._npz = None
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, key: str) -> np.ndarray:
        arr = self._cache.get(key)
        if arr is None:
            if self._npz is None:
                self._npz = np.load(self.path)
            arr = self._cache[key] = self._npz[key]
        return arr

    def keys(self):
        if self._npz is None:
            self._npz = np.load(self.path)
        return list(self._npz.files)

    def close(self):
        if self._npz is not None:
            self._npz.close()
        self._npz = None
        self._cache.clear()

    @property
    def n_games(self) -> int:
        return len(self["g_db_id"])

    def meta(self, g: int) -> dict:
        m = {c: self[f"g_{c}"][g] for c in META_COLS}
        m["log_id"] = m["log_id"].decode()
        m["names"] = [n.decode("utf-8") for n in m["names"]]
        return m

    def game(self, g: int) -> dict:
        off = self["g_ev_off"]
        e0, e1 = int(off[g]), int(off[g + 1])
        k0, k1 = int(self["g_ky_off"][g]), int(self["g_ky_off"][g + 1])
        o0, o1 = int(self["g_oc_off"][g]), int(self["g_oc_off"][g + 1])
        d0, d1 = int(self["g_dec_off"][g]), int(self["g_dec_off"][g + 1])
        ev = {name: self[k][e0:e1] for k, name in EV_COLS.items()}
        ky = {c: self[f"ky_{c}"][k0:k1] for c in KY_COLS}
        oc = {c: self[f"oc_{c}"][o0:o1] for c in OC_COLS}
        dec = {c: self[f"dec_{c}"][d0:d1] for c in DEC_COLS}
        # make event rows game-local
        for t in (ky, oc, dec):
            t["event_row"] = t["event_row"].astype(np.int64) - e0
        return {"events": ev, "kyoku": ky, "outcome": oc, "decisions": dec, "meta": self.meta(g)}

    def __len__(self):
        return self.n_games

    def __iter__(self):
        for g in range(self.n_games):
            yield self.game(g)


class ShardDataset:
    """Iterate games over a directory (or list) of shards.

    split: None | "train" | "val" (uses the precomputed g_is_val flag).
    game_filter: optional fn(meta_dict) -> bool, evaluated on meta columns
        vectorised per shard: it receives a dict of per-shard arrays
        (e.g. m["dan"] is [G,4]) and must return a bool mask of length G,
        (e.g. lambda m: m["rate"].min(axis=1) > 2000).
    shuffle: shuffle shard order and game order within each shard.
    """

    def __init__(self, shards, split: str | None = None,
                 game_filter: Callable[[dict], np.ndarray] | None = None,
                 shuffle: bool = False, seed: int = 0):
        if isinstance(shards, (str, Path)):
            shards = sorted(Path(shards).glob("shard_*.npz"))
            shards = [p for p in shards if not p.name.endswith(".tmp.npz")]
        self.paths = [Path(p) for p in shards]
        self.split, self.game_filter, self.shuffle, self.seed = split, game_filter, shuffle, seed
        self.epoch = 0

    def subset(self, i: int, n: int) -> "ShardDataset":
        return ShardDataset(self.paths[i::n], self.split, self.game_filter, self.shuffle, self.seed)

    def _selected(self, sh: Shard) -> np.ndarray:
        keep = np.ones(sh.n_games, bool)
        if self.split is not None:
            from .data.index import log_id_mod
            mod = log_id_mod(sh["g_log_id"])
            keep &= {"train": mod > 1, "val": mod == 0, "test": mod == 1}[self.split]
        if self.game_filter is not None:
            m = {c: sh[f"g_{c}"] for c in META_COLS}
            keep &= np.broadcast_to(np.asarray(self.game_filter(m), bool), keep.shape)
        return np.flatnonzero(keep)

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        for p in paths:
            sh = Shard(p)
            idx = self._selected(sh)
            if self.shuffle:
                idx = idx.copy()
                rng.shuffle(idx)
            for g in idx:
                yield sh.game(int(g))
            sh.close()


if __name__ == "__main__":
    import sys

    ds = ShardDataset(sys.argv[1] if len(sys.argv) > 1 else "data/shards_sample")
    n = nd = ne = 0
    for game in ds:
        n += 1
        ne += len(game["events"]["type"])
        nd += len(game["decisions"]["action"])
    print(f"{len(ds.paths)} shards, {n} games, {ne} events, {nd} decisions")


# ---- mjai reconstruction (pure Python, no libriichi) -------------------------------------------------------------------
TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
TILE_ID = {t: i for i, t in enumerate(TILES)}
NONE = 255

EV_TYPES = [
    "start_game", "start_kyoku", "tsumo", "dahai", "chi", "pon", "daiminkan",
    "kakan", "ankan", "dora", "reach", "reach_accepted", "hora", "ryukyoku",
    "end_kyoku", "end_game",
]
EV_ID = {t: i for i, t in enumerate(EV_TYPES)}
(T_START_GAME, T_START_KYOKU, T_TSUMO, T_DAHAI, T_CHI, T_PON, T_DAIMINKAN,
 T_KAKAN, T_ANKAN, T_DORA, T_REACH, T_REACH_ACC, T_HORA, T_RYUKYOKU,
 T_END_KYOKU, T_END_GAME) = range(16)
BAKAZE = ["E", "S", "W", "N"]
BAKAZE_ID = {b: i for i, b in enumerate(BAKAZE)}



def decode_game(sh, g: int) -> list:
    """Reconstruct the exact mjai event list (as produced by mjlog2json) of game g.

    `sh` is any mapping with the shard arrays (dict, NpzFile, or Shard.arrays).
    """
    e0, e1 = int(sh["g_ev_off"][g]), int(sh["g_ev_off"][g + 1])
    k0, o0 = int(sh["g_ky_off"][g]), int(sh["g_oc_off"][g])
    et = sh["ev_type"][e0:e1].tolist(); ea = sh["ev_actor"][e0:e1].tolist()
    eg = sh["ev_target"][e0:e1].tolist(); ep = sh["ev_pai"][e0:e1].tolist()
    ec = sh["ev_consumed"][e0:e1].tolist(); ef = sh["ev_flags"][e0:e1].tolist()
    ky_scores, ky_tehais = sh["ky_scores"], sh["ky_tehais"]
    oc_deltas, oc_ura = sh["oc_deltas"], sh["oc_ura_markers"]
    ki, oi = k0, o0
    out = []
    for t, a, tg, p, c, f in zip(et, ea, eg, ep, ec, ef):
        name = EV_TYPES[t]
        if t == T_START_GAME:
            e = {"type": name,
                 "names": [n.decode("utf-8") for n in sh["g_names"][g]],
                 "kyoku_first": int(sh["g_kyoku_first"][g]),
                 "aka_flag": bool(sh["g_aka_flag"][g])}
        elif t == T_START_KYOKU:
            e = {"type": name,
                 "bakaze": BAKAZE[sh["ky_bakaze"][ki]],
                 "dora_marker": TILES[sh["ky_dora_marker"][ki]],
                 "kyoku": int(sh["ky_kyoku"][ki]), "honba": int(sh["ky_honba"][ki]),
                 "kyotaku": int(sh["ky_kyotaku"][ki]), "oya": int(sh["ky_oya"][ki]),
                 "scores": ky_scores[ki].tolist(),
                 "tehais": [[TILES[x] for x in h] for h in ky_tehais[ki].tolist()]}
            ki += 1
        elif t in (T_TSUMO,):
            e = {"type": name, "actor": a, "pai": TILES[p]}
        elif t == T_DAHAI:
            e = {"type": name, "actor": a, "pai": TILES[p], "tsumogiri": bool(f & 1)}
        elif t in (T_CHI, T_PON, T_DAIMINKAN):
            e = {"type": name, "actor": a, "target": tg, "pai": TILES[p],
                 "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_KAKAN:
            e = {"type": name, "actor": a, "pai": TILES[p],
                 "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_ANKAN:
            e = {"type": name, "actor": a, "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_DORA:
            e = {"type": name, "dora_marker": TILES[p]}
        elif t in (T_REACH, T_REACH_ACC):
            e = {"type": name, "actor": a}
        elif t == T_HORA:
            e = {"type": name, "actor": a, "target": tg, "deltas": oc_deltas[oi].tolist(),
                 "ura_markers": [TILES[x] for x in oc_ura[oi].tolist() if x != NONE]}
            oi += 1
        elif t == T_RYUKYOKU:
            e = {"type": name, "deltas": oc_deltas[oi].tolist()}
            oi += 1
        else:  # end_kyoku / end_game
            e = {"type": name}
        out.append(e)
    return out


# ----------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------
