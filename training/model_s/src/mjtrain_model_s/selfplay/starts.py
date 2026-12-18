# SPDX-License-Identifier: MIT
"""Start states of self-play games: full games, or a mid-game start from a human round context.

A *round context* is what a round start looks like to the policy: ``(scores[4], bakaze, kyoku, oya, honba, kyotaku)``.
The contexts come from the human shards (``extract_round_contexts`` -> a small ``.npz``, no pickle). The *wall* of a
mid-game start is not the human one (the shards do not have walls): it is the engine's own per-round wall of the game
seed, ``round_wall(seed, bakaze, oya + 1, honba)`` (a pure function of those four numbers, i.e. the same deal the engine
itself would produce for that round), so the later rounds of the game keep following the usual per-round walls of the
same seed. The engine's kyoku number is always ``oya + 1`` (seat 0 is the first dealer), which every human round satisfies.

Hanchan only. The Houou shards are all hanchan (``go_type & 0x08``: the Tenhou "south" bit); ``extract_round_contexts``
checks that bit and skips anything else (an East-only game is never used), then takes every round of the remaining games.
Some hanchan end early (bust, or the dealer at the end of the East round) and so contribute only East rounds; that is a
property of the games, not of the filter. Rounds in South/West/North wind are kept as they are.

Weighting. A context has weight ``1``, times ``oversample_all_last`` when it is an *all-last* round (``bakaze`` South and
``kyoku`` 4, or any later round: West / North wind), times ``oversample_close`` when it is *close*: from South 1 on, and the gap between 1st and 2nd or between 3rd and 4th
place is below ``close_gap`` points (default 4000; the pairs that decide the top and bottom of the placement points; East
rounds are excluded because everybody is near 25000 there). On the 9.8k hanchan games of the shard sample (104,845
rounds): 9.8% of the rounds are all-last, 23% are close at 4000 (36% at 8000, 13% at 2000); "any adjacent pair below 8000"
would be 96% and say nothing. A context is drawn with probability proportional to its weight.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

CTX_KEYS = ("scores", "bakaze", "kyoku", "oya", "honba", "kyotaku")
HANCHAN_BIT = 0x08  # Tenhou <GO type=...>: set = south (hanchan), clear = east-only


def split_of(log_id: bytes) -> str:
    """Train / val / test split of a game (the rule of ``data.index.build_index``: md5(log_id) % 100)."""
    m = int.from_bytes(hashlib.md5(bytes(log_id), usedforsecurity=False).digest(), "big") % 100
    return "val" if m == 0 else "test" if m == 1 else "train"


@dataclass
class StartSpec:
    """How one game starts. ``kind`` is ``"full"`` or ``"round"`` (then `ctx` holds the round context)."""
    kind: str
    seed: int
    ctx: Optional[dict] = None
    layout: Optional[dict] = None  # fixed deal (haipai / live / rinshan / dora_ind / ura_ind) instead of the engine's wall; tests

    def to_json(self) -> dict:
        d = {"kind": self.kind, "seed": int(self.seed)}
        if self.layout is not None:
            d["custom_layout"] = True
        if self.ctx is not None:
            d["ctx"] = {k: (np.asarray(v).tolist() if k == "scores" else int(v)) for k, v in self.ctx.items()}
        return d


class RoundContexts:
    """Arrays of round contexts. ``scores`` int32 [N, 4], the others uint8 [N] (``kyoku`` 1-4 = ``oya + 1``)."""

    def __init__(self, scores, bakaze, kyoku, oya, honba, kyotaku):
        self.scores = np.asarray(scores, np.int32).reshape(-1, 4)
        n = len(self.scores)
        self.bakaze, self.kyoku, self.oya, self.honba, self.kyotaku = (
            np.asarray(x, np.uint8).reshape(n) for x in (bakaze, kyoku, oya, honba, kyotaku))
        if n and not np.array_equal(self.kyoku.astype(int), self.oya.astype(int) + 1):
            raise ValueError("a round context needs kyoku == oya + 1 (the engine's numbering)")

    def __len__(self):
        return len(self.scores)

    @classmethod
    def from_list(cls, items: Iterable[dict]) -> "RoundContexts":
        """From dicts ``{scores, bakaze, oya, honba, kyotaku[, kyoku]}`` (kyoku defaults to oya + 1)."""
        items = list(items)
        return cls(np.array([i["scores"] for i in items]).reshape(-1, 4), [i["bakaze"] for i in items],
                   [i.get("kyoku", i["oya"] + 1) for i in items], [i["oya"] for i in items],
                   [i.get("honba", 0) for i in items], [i.get("kyotaku", 0) for i in items])

    @classmethod
    def load(cls, path) -> "RoundContexts":
        with np.load(path, allow_pickle=False) as z:
            return cls(*(z[k] for k in CTX_KEYS))

    def save(self, path) -> None:
        np.savez_compressed(path, **{k: getattr(self, k) for k in CTX_KEYS})

    @property
    def all_last(self) -> np.ndarray:
        """South 4 or later (West / North wind): the last round of a hanchan or sudden death."""
        return (self.bakaze > 1) | ((self.bakaze == 1) & (self.kyoku >= 4))

    def close(self, close_gap: int = 4000) -> np.ndarray:
        """South 1 or later, and 1st-2nd or 3rd-4th place closer than `close_gap` points."""
        s = np.sort(self.scores, axis=1)[:, ::-1]
        return (self.bakaze >= 1) & (((s[:, 0] - s[:, 1]) < close_gap) | ((s[:, 2] - s[:, 3]) < close_gap))

    def row(self, i: int) -> dict:
        return {"scores": self.scores[i].copy(), "bakaze": int(self.bakaze[i]), "kyoku": int(self.kyoku[i]),
                "oya": int(self.oya[i]), "honba": int(self.honba[i]), "kyotaku": int(self.kyotaku[i])}


def extract_round_contexts(shards_dir, out_path=None, split: str = "train", max_games: Optional[int] = None,
                           max_shards: Optional[int] = None) -> RoundContexts:
    """Round contexts of every round of the hanchan games of `split` in the shard directory (or list of shard files).

    Reads only the ``g_*`` / ``ky_*`` tables. Games without the hanchan bit in ``g_go_type`` are skipped (counted in
    ``extract_round_contexts.skipped``). Saves to `out_path` (``.npz``) when given.
    """
    paths = ([Path(p) for p in shards_dir] if not isinstance(shards_dir, (str, Path))
             else sorted(Path(shards_dir).glob("shard_*.npz")))
    paths = [p for p in paths if not p.name.endswith(".tmp.npz")][:max_shards]
    parts = {k: [] for k in CTX_KEYS}
    games = skipped = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            go, log_ids, off = z["g_go_type"], z["g_log_id"], z["g_ky_off"]
            keep = np.array([split_of(x) == split for x in log_ids])
            hanchan = (go.astype(np.int64) & HANCHAN_BIT) != 0
            skipped += int((keep & ~hanchan).sum())
            keep &= hanchan
            if max_games is not None:
                keep &= np.cumsum(keep) + games <= max_games
            if not keep.any():
                continue
            rows = np.concatenate([np.arange(off[g], off[g + 1]) for g in np.flatnonzero(keep)])
            games += int(keep.sum())
            for k, src in (("scores", "ky_scores"), ("bakaze", "ky_bakaze"), ("kyoku", "ky_kyoku"), ("oya", "ky_oya"),
                           ("honba", "ky_honba"), ("kyotaku", "ky_kyotaku")):
                parts[k].append(z[src][rows])
        if max_games is not None and games >= max_games:
            break
    if not parts["scores"]:
        raise ValueError(f"no {split} hanchan games in {shards_dir}")
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    ok = cat["kyoku"].astype(int) == cat["oya"].astype(int) + 1  # always true for Tenhou (seat 0 = first dealer)
    ctx = RoundContexts(*(cat[k][ok] for k in CTX_KEYS))
    extract_round_contexts.skipped = {"east_only_games": skipped, "bad_kyoku_rows": int((~ok).sum()), "games": games}
    if out_path is not None:
        ctx.save(out_path)
    return ctx


extract_round_contexts.skipped = {}


class StartSampler:
    """``sampler(rng, seed) -> StartSpec``: a full game with probability `p_full`, else a mid-game start.

    `round_states`: a ``RoundContexts``, a path to its ``.npz``, a list of dicts (``RoundContexts.from_list``) or None
    (full games only; then ``p_full`` must be 1). Weights: see the module docstring.
    """

    def __init__(self, p_full: float = 0.5, round_states: Union[RoundContexts, str, Path, Sequence[dict], None] = None,
                 oversample_all_last: float = 3.0, oversample_close: float = 2.0, close_gap: int = 4000):
        if not 0 <= p_full <= 1:
            raise ValueError("p_full must be in [0, 1]")
        if isinstance(round_states, (str, Path)):
            round_states = RoundContexts.load(round_states)
        elif round_states is not None and not isinstance(round_states, RoundContexts):
            round_states = RoundContexts.from_list(round_states)
        if round_states is None or len(round_states) == 0:
            if p_full < 1:
                raise ValueError("p_full < 1 needs round_states")
            round_states = None
        self.p_full, self.ctx = float(p_full), round_states
        self.params = dict(oversample_all_last=oversample_all_last, oversample_close=oversample_close,
                           close_gap=close_gap)
        if self.ctx is not None:
            w = np.ones(len(self.ctx))
            w = np.where(self.ctx.all_last, w * oversample_all_last, w)
            w = np.where(self.ctx.close(close_gap), w * oversample_close, w)
            self.weights = w / w.sum()
            self._cdf = np.cumsum(self.weights)

    def __call__(self, rng: np.random.Generator, seed: int) -> StartSpec:
        if self.ctx is None or rng.random() < self.p_full:
            return StartSpec("full", int(seed))
        i = min(int(np.searchsorted(self._cdf, rng.random(), side="right")), len(self.ctx) - 1)
        return StartSpec("round", int(seed), self.ctx.row(i))


def start_game(env, slot: int, spec: StartSpec, initial: bool = False) -> None:
    """Start `spec` in `slot` of a ``VecEnv`` (call right after a step / before a poll). `initial`: the slot's first game,
    whose seed was already given in the env's seed schedule, so a full game needs no call."""
    if spec.kind == "full":
        if not initial:
            env.reset_game(slot, spec.seed)
        return
    from riichienv import WallLayout, round_wall
    c = spec.ctx
    layout = spec.layout
    if layout is None:
        layout = WallLayout.from_permutation(round_wall(spec.seed, int(c["bakaze"]), int(c["oya"]) + 1, int(c["honba"])))
    env.start_game_from_round(slot, layout, [int(x) for x in c["scores"]], int(c["bakaze"]), int(c["oya"]),
                              int(c["honba"]), int(c["kyotaku"]), seed=spec.seed)


def main(argv=None) -> None:
    """``python -m mjtrain_model_s.selfplay.starts SHARDS_DIR OUT.npz [--split train] [--max-games N]``: round contexts."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mjtrain_model_s.selfplay.starts", description=main.__doc__)
    ap.add_argument("shards_dir")
    ap.add_argument("out")
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    a = ap.parse_args(argv)
    ctx = extract_round_contexts(a.shards_dir, a.out, a.split, a.max_games, a.max_shards)
    s = StartSampler(0.0, ctx)
    print(f"{len(ctx)} round contexts -> {a.out}  {extract_round_contexts.skipped}")
    print(f"all-last {ctx.all_last.mean():.3f}, close {ctx.close().mean():.3f}; sampling weights: "
          f"all-last mass {s.weights[ctx.all_last].sum():.3f}, close mass {s.weights[ctx.close()].sum():.3f}")


if __name__ == "__main__":
    main()
