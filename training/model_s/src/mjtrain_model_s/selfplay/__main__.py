# SPDX-License-Identifier: MIT
"""CLI: collect self-play games.

    python -m mjtrain_model_s.selfplay --learner runs/x/best --opponents agent:epsilon_prism,snapshot=ours:runs/y/best \
        --mix learner=0.6,snapshot=0.2,epsilon_prism=0.2 --slots 256 --games 2000 --out data/selfplay/it0 \
        --device cuda --kv-cache --p-full 0.5 --round-contexts data/round_contexts_train.npz

Opponents are ``random``, ``ours:<ckpt>`` (a sampled round-format ``ModelAgent``), ``agent:<name>`` (any agent
installed in the ``mjagents`` registry, e.g. ``agent:epsilon_prism``; loaded by name, so this MIT code never imports it)
or ``alias=<one of those>``; the names in ``--mix`` are the learner's name (``learner``) and those aliases (an
``agent:<name>`` opponent is called ``<name>``).
Writes ``<out>/records_NNNNNN.npz|json`` (``--chunk-games`` games each) and ``<out>/summary.json``.
Day-safe defaults: 4 VecEnv threads, 4 torch threads, below-normal priority (``--no-low-priority`` to disable).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def parse_mix(text: str) -> dict:
    out = {}
    for part in text.split(","):
        name, _, w = part.partition("=")
        out[name.strip()] = float(w)
    return out


def build_opponents(specs, args, device):
    from mjtrain_model_s.checkpoint import ModelAgent
    opponents, n_ours = {}, 0
    for i, spec in enumerate(s for s in specs.split(",") if s):
        head, eq, tail = spec.partition("=")
        alias, rest = (head, tail) if eq and ":" not in head else (None, spec)  # "alias=spec" (aliases have no colon)
        if alias is None:
            if rest.startswith("ours:"):
                n_ours += 1
                alias = "ours" if n_ours == 1 else f"ours{n_ours}"
            else:
                alias = rest
        if rest.startswith("ours:"):
            opponents[alias] = ModelAgent(rest[len("ours:"):], device=device, greedy=False, temperature=args.opponent_temperature,
                                          batch_size=args.batch_size, amp=None if args.amp == "none" else args.amp,
                                          seed=args.seed + 100 + i, name=alias, kv_cache=args.kv_cache)
        elif rest.startswith("agent:"):
            import inspect

            from mjagents.registry import factory
            make = factory(rest[len("agent:"):])
            kw = {"device": device} if "device" in inspect.signature(make).parameters else {}
            name = alias if alias != rest else rest[len("agent:"):]
            opponents[name] = make(**kw)
            opponents[name].name = name
        elif rest == "random":
            from mjagents.baseline import RandomAgent as PollRandomAgent
            opponents[alias] = PollRandomAgent(args.seed + 100 + i, name=alias)
        else:
            raise SystemExit(f"unknown opponent {rest!r} (random, ours:<ckpt>, agent:<name>, alias=<spec>)")
    return opponents


def compile_spec(text: str):
    return json.loads(text) if text.startswith("{") else text


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m mjtrain_model_s.selfplay", description=__doc__.split("\n\n")[0])
    ap.add_argument("--learner", required=True, help="round-format checkpoint (run dir, export dir or model.safetensors)")
    ap.add_argument("--opponents", default="", help="comma list: random | ours:<ckpt> | agent:<name> | alias=<spec>")
    ap.add_argument("--mix", default=None, help="per-seat weights, e.g. learner=0.6,epsilon_prism=0.4 (default: learner only)")
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--lanes", type=int, default=1,
                    help="split the slots into this many pools taking turns on the GPU (needs --kv-cache; ~256 slots each)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--kv-cache", action="store_true", help="KV cache for dense checkpoints (eager)")
    ap.add_argument("--compile", nargs="?", const=True, default=False, type=compile_spec, metavar="SPEC",
                    help="torch.compile the learner: no value, a backend name, or JSON keywords such as "
                         "'{\"dynamic\": true}' (compile once for all batch shapes)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="fp16",
                    help="autocast of the learner and ours: opponents (fp16: ~8x smaller log-prob mismatch than bf16, "
                         "same speed; see docs/selfplay.md)")
    ap.add_argument("--temperature", type=float, default=1.0, help="learner sampling temperature")
    ap.add_argument("--opponent-temperature", type=float, default=1.0, help="temperature of `ours:` opponents")
    ap.add_argument("--p-full", type=float, default=None, help="share of full games (default 0.5 with --round-contexts, else 1)")
    ap.add_argument("--round-contexts", type=Path, default=None, help="npz from python -m mjtrain_model_s.selfplay.starts")
    ap.add_argument("--oversample-all-last", type=float, default=3.0)
    ap.add_argument("--oversample-close", type=float, default=2.0)
    ap.add_argument("--close-gap", type=int, default=4000)
    ap.add_argument("--version", type=int, default=0, help="policy version stamped on the learner's rows")
    ap.add_argument("--seed", type=int, default=None, help="default: a new one every run (it is in summary.json)")
    ap.add_argument("--chunk-games", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4, help="VecEnv threads")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--no-low-priority", action="store_true")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    if a.games is None and a.max_seconds is None:
        ap.error("give --games and / or --max-seconds")
    if a.out.is_dir() and next(a.out.glob("records_*"), None):
        ap.error(f"{a.out} already has records: give an empty --out")
    if a.seed is None:
        a.seed = int.from_bytes(os.urandom(4), "little") >> 1

    from mjagents.match import default_env_factory
    from mjtrain_model_s.train.pretrain import apply_system_limits
    apply_system_limits({"low_priority": not a.no_low_priority, "torch_threads": a.torch_threads})
    from .learner import LearnerAgent
    from .records import save_records
    from .runner import MixtureSeatSampler, SelfPlayRunner
    from .starts import StartSampler

    learner = LearnerAgent(a.learner, device=a.device, temperature=a.temperature, version=a.version, seed=a.seed,
                           batch_size=a.batch_size, amp=None if a.amp == "none" else a.amp, kv_cache=a.kv_cache, compile=a.compile)
    opponents = build_opponents(a.opponents, a, a.device)
    mix = parse_mix(a.mix) if a.mix else {"learner": 1.0}
    unknown = set(mix) - {"learner"} - set(opponents)
    if unknown:
        ap.error(f"--mix names {sorted(unknown)} are not opponents ({list(opponents)})")
    p_full = a.p_full if a.p_full is not None else (0.5 if a.round_contexts else 1.0)
    starts = StartSampler(p_full, a.round_contexts, a.oversample_all_last, a.oversample_close, a.close_gap)
    runner = SelfPlayRunner(default_env_factory(threads=a.threads), learner, opponents,
                            seat_sampler=MixtureSeatSampler(mix), start_sampler=starts, slots=a.slots, seed=a.seed,
                            progress=a.progress, lanes=a.lanes)
    a.out.mkdir(parents=True, exist_ok=True)
    chunk, n_chunks, t0 = [], 0, time.time()
    try:
        for rec in runner.iter_games(a.games, a.max_seconds):
            chunk.append(rec)
            if len(chunk) >= a.chunk_games:
                save_records(a.out / f"records_{n_chunks:06d}", chunk)
                n_chunks, chunk = n_chunks + 1, []
    finally:                                 # also the games finished before an error or Ctrl+C
        if chunk:
            save_records(a.out / f"records_{n_chunks:06d}", chunk)
            n_chunks += 1
    summary = runner.summary()
    summary.update(chunks=n_chunks, args={k: str(v) for k, v in vars(a).items()}, wall_seconds=time.time() - t0,
                   learner_stats={k: float(sum(x.stats[k] for x in (learner, *learner._lanes.values())))
                                  for k in learner.stats})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['games']} games in {summary['seconds']:.0f}s: {summary['games_per_s']:.2f} games/s, "
          f"{summary['decisions_per_s']:.0f} decisions/s, {summary['learner_rows_per_s']:.0f} learner rows/s; "
          f"learner avg rank {summary['learner_avg_rank']:.3f}; wrote {n_chunks} record file(s) to {a.out}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
