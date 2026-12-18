# SPDX-License-Identifier: MIT
"""Where the time goes in a self-play loop (learner in all four seats).

Runs ``SelfPlayRunner`` for ``--warmup`` polls, then times ``--polls`` polls by stage:

  env_poll / env_step   Rust VecEnv
  runner                record building and bookkeeping (everything outside the env and the agent)
  observe               live tokenizer: feeding the poll's events (``LiveFeed.observe``)
  agent_other           the rest of ``act``: masks, forced rows, head legality, uniforms, cache bookkeeping, results
  tokens                host side of a forward's inputs: round starts, KV bookkeeping, packed plan, the Rust export into the
                        pinned buffer (fast path) / ``tokens()`` per decision + samples (reference path) (``t_tokens``)
  collate               host-to-device copy of the staged batch (fast path) / ``collate_*`` + copies (reference path)
  forward               the model forward (cached or uncached), CUDA-synchronised
  pick                  sampling + behaviour log-probs (includes the device-to-host copies)

The forward and pick timers synchronise the GPU, which removes any overlap between host work and kernels; there is
little to remove (picking reads the results back at once). With ``--trace N`` a ``torch.profiler`` window of N polls
follows and prints the top CPU / CUDA ops, the kernel count per forward and the GPU busy share.

  python scripts/profile_selfplay.py runs/round_base_1ep/best_00091000 --kv-cache --slots 256 --out runs/analysis/x.json
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mjagents_model_s.agent as MA  # noqa: E402
from mjagents.match import default_env_factory  # noqa: E402
from mjtrain_model_s.selfplay.learner import LearnerAgent  # noqa: E402
from mjtrain_model_s.selfplay.runner import SelfPlayRunner  # noqa: E402
from mjtrain_model_s.train.pretrain import apply_system_limits  # noqa: E402


class _Stop(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--kv-cache", action="store_true")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--warmup", type=int, default=150, help="polls before timing starts")
    ap.add_argument("--polls", type=int, default=600, help="timed polls")
    ap.add_argument("--trace", type=int, default=0, help="polls in a torch.profiler window after the timed ones")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", action="store_true", help="per-row reference agent path (fast=False)")
    ap.add_argument("--graphs", default="auto", help="auto | cuda | static | none (fast path forward, see ModelAgent)")
    ap.add_argument("--graph-rows", type=int, default=8, help="query tokens per attention row of the static forward")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    apply_system_limits({"low_priority": True, "torch_threads": a.torch_threads})

    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    T = defaultdict(float)
    C = defaultdict(int)
    state = {"timing": False, "n": 0, "prof": None}

    def timed(key, fn, do_sync=False):
        def wrap(*args, **kw):
            if do_sync:
                sync()
            t = time.perf_counter()
            r = fn(*args, **kw)
            if do_sync:
                sync()
            T[key] += time.perf_counter() - t
            C[key] += 1
            return r
        return wrap

    learner = LearnerAgent(a.checkpoint, device="cuda", batch_size=a.batch_size, amp=None if a.amp == "none" else a.amp,
                           kv_cache=a.kv_cache, seed=a.seed, fast=not a.reference,
                           graphs=None if a.graphs == "none" else a.graphs, graph_rows=a.graph_rows)
    # collate + H2D: the module-level collate and the .to(device) of its tensors
    orig_collate = MA.collate_pretrain

    def collate_h2d(*args, _fn=None, **kw):
        t = time.perf_counter()
        b = (_fn or orig_collate)(*args, **kw)
        b = {k: v.to(dev) for k, v in b.items()}  # the caller's .to(device) is then a no-op
        sync()
        T["collate"] += time.perf_counter() - t
        C["collate"] += 1
        return b

    MA.collate_pretrain = collate_h2d
    orig_packed = MA.collate_packed
    MA.collate_packed = lambda *args, **kw: collate_h2d(*args, _fn=orig_packed, **kw)

    from mjagents_model_s.model import stage as ST
    st_upload = ST.HostStage.upload

    def upload(self):  # the staged fast path's one host-to-device copy
        sync()
        t = time.perf_counter()
        r = st_upload(self)
        sync()
        T["collate"] += time.perf_counter() - t
        C["collate"] += 1
        return r

    ST.HostStage.upload = upload
    MA.LiveFeed.observe = timed("observe", MA.LiveFeed.observe)

    def count_tokens(fn, cached):
        def wrap(batch, *args, **kw):
            if state["timing"]:
                if cached:  # packed: the tokens of the per-token ops are the real ones; attention pads queries and keys per group
                    plan = args[1]
                    C["tok_real"] += plan.N
                    C["tok_padded"] += plan.N
                    C["q_slots"] += plan.q_slots
                    C["kv_width"] += plan.kv_read  # key positions read (new tokens included), padded per group
                    C["kv_real"] += plan.kv_needed
                    C["groups"] += len(plan.groups)
                else:
                    B, S = batch["kind"].shape
                    C["tok_real"] += int((batch["dec_pos"] + 1).sum())  # prefix up to the decision
                    C["tok_padded"] += B * S
            return fn(batch, *args, **kw)
        return wrap

    import mjagents_model_s.graph_runner as GR
    if learner.graphs:  # forward + pick are one replay: time the execution (the staging copy is timed as "collate")
        GR.GraphRunner._execute = timed("forward", GR.GraphRunner._execute, True)
    else:
        learner.infer_model.decide_packed = count_tokens(timed("forward", learner.infer_model.decide_packed, True), True)
    learner._fwd = count_tokens(timed("forward", learner._fwd, True), False)
    learner._pick_round = timed("pick", learner._pick_round, True)
    act = timed("act", learner.act)
    learner.act = act

    base_factory = default_env_factory(threads=a.threads)

    def factory(n, seeds):
        env = base_factory(n, seeds)

        class Env:
            def __getattr__(self, k):
                return getattr(env, k)

            def poll(self, **kw):
                if state["timing"]:
                    T["wall"] += time.perf_counter() - state["t_last"]
                state["n"] += 1
                if state["n"] == a.warmup + 1:
                    T.clear(), C.clear()
                    if learner._runner is not None:
                        learner._runner.stats.update({k: 0 for k in learner._runner.stats if k != "captures"})
                    learner.stats.update({k: 0 if isinstance(v, int) else 0.0 for k, v in learner.stats.items()})
                    state["timing"] = True
                if state["n"] == a.warmup + a.polls + 1:
                    state["timing"] = False
                    state["report"] = snapshot()
                    if not a.trace:
                        raise _Stop
                    sync()
                    state["prof"] = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                    state["prof"].__enter__()
                    state["prof_fwd0"] = learner.stats["forward_batches"]
                    state["prof_t0"] = time.perf_counter()
                if state["n"] == a.warmup + a.polls + a.trace + 1:
                    sync()
                    state["prof_wall"] = time.perf_counter() - state["prof_t0"]
                    state["prof_fwd"] = learner.stats["forward_batches"] - state["prof_fwd0"]
                    state["prof"].__exit__(None, None, None)
                    raise _Stop
                t = time.perf_counter()
                p = env.poll(**kw)
                T["env_poll"] += time.perf_counter() - t
                state["t_last"] = time.perf_counter()
                return p

            def step(self, actions):
                t = time.perf_counter()
                r = env.step(actions)
                T["env_step"] += time.perf_counter() - t
                return r
        return Env()

    def snapshot():
        s = learner.stats
        wall = T["wall"]
        stages = {
            "env_poll": T["env_poll"], "env_step": T["env_step"],
            "tokens": s["t_tokens"], "collate": T["collate"], "forward": T["forward"], "pick": T["pick"],
        }
        stages["observe"] = T["observe"]
        stages["agent_other"] = T["act"] - T["observe"] - s["t_tokens"] - T["collate"] - T["forward"] - T["pick"]
        stages["runner"] = wall - T["env_poll"] - T["env_step"] - T["act"]
        rows = s["model_rows"]
        return {
            "checkpoint": a.checkpoint, "kv_cache": a.kv_cache, "slots": a.slots, "batch_size": a.batch_size,
            "amp": a.amp, "polls": a.polls, "wall_s": wall, "decisions": s["decisions"], "model_rows": rows,
            "forced": s["forced"], "forward_batches": s["forward_batches"],
            "rows_per_s": rows / wall, "decisions_per_s": s["decisions"] / wall,
            "rows_per_forward": rows / max(1, s["forward_batches"]),
            "ms_per_poll": {k: 1e3 * v / a.polls for k, v in stages.items()} | {"total": 1e3 * wall / a.polls},
            "share": {k: v / wall for k, v in stages.items()},
            "us_per_row": {k: 1e6 * v / max(1, rows) for k, v in stages.items()},
            "ms_per_forward": 1e3 * T["forward"] / max(1, C["forward"]),
            "gpu_mem_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            "gpu_mem_reserved_gb": torch.cuda.memory_reserved() / 2 ** 30,
            # per-token ops run on tok_padded tokens (= real when packed); q_slots / kv_padded: padded query slots and key
            # positions of the attention calls (packed only); kv_real: positions each row needs (past + new tokens)
            "graphs": a.graphs, "graph_stats": dict(learner._runner.stats) if learner._runner else None,
            "tokens_per_row": {"real": C["tok_real"] / max(1, rows), "padded": C["tok_padded"] / max(1, rows),
                               "q_slots": C["q_slots"] / max(1, rows),
                               "kv_real": C["kv_real"] / max(1, rows), "kv_padded": C["kv_width"] / max(1, rows),
                               "attn_groups_per_forward": C["groups"] / max(1, C["forward"])},
        }

    runner = SelfPlayRunner(factory, learner, slots=a.slots, seed=a.seed)
    try:
        for _ in runner.iter_games(n_games=10 ** 9):
            pass
    except _Stop:
        pass
    rep = state["report"]
    if a.trace:
        prof = state["prof"]
        ka = prof.key_averages()
        cuda_us = sum(e.self_device_time_total for e in ka if e.device_type == torch.autograd.DeviceType.CUDA)
        n_kernels = sum(e.count for e in ka if e.device_type == torch.autograd.DeviceType.CUDA)
        rep["trace"] = {
            "polls": a.trace, "wall_s": state["prof_wall"], "forwards": state["prof_fwd"],
            "gpu_busy_share": cuda_us / 1e6 / state["prof_wall"],
            "kernels_per_forward": n_kernels / max(1, state["prof_fwd"]),
            "gpu_us_per_forward": cuda_us / max(1, state["prof_fwd"]),
        }
        print(ka.table(sort_by="self_cpu_time_total", row_limit=25))
        print(ka.table(sort_by="self_device_time_total", row_limit=20))
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
