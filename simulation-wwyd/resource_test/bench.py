"""Resource test: throughput, CPU use, peak memory and GPU share of the simulation on one Slurm allocation.

Runs the same simulation call as worker.py (same agent, same arguments) on one problem from problems.json, once per
`--slots` value, and writes nothing to the results directory. Started by resource_test/bench.sbatch:

    python resource_test/bench.py gpu --slots 256 1024 512 --n-sims 2500 --budget-min 34 --out bench.json
    python resource_test/bench.py cpu --slots 256 --n-sims 500 --budget-min 25 --out bench.json
"""
import argparse
import json
import math
import os
import re
import resource
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import worker  # noqa: E402  (make_agent, problem_seed: exactly what the real workers use)


def rss_bytes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


class RssSampler(threading.Thread):
    """Peak resident memory of this process (all threads, the in-process Rust service included), sampled every 0.5 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.peak = threading.Event(), 0
        self.start()

    def run(self):
        while not self.stop.wait(0.5):
            self.peak = max(self.peak, rss_bytes())

    def take_peak(self):
        p, self.peak = max(self.peak, rss_bytes()), 0
        return p


class ProgressTap:
    """Passes stdout through and keeps mjsim's progress lines (done simulations, seconds) for a steady-state rate."""
    PAT = re.compile(r"\[mjsim\] (\d+)/(\d+) simulations, (\d+) s")

    def __init__(self, stream):
        self.stream, self.points = stream, []

    def write(self, s):
        for m in self.PAT.finditer(s):
            self.points.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()


def steady_rate(points, n_jobs):
    """Simulations per second between 10% and 85% done (no warm-up, no tail where slots run out of work)."""
    mid = [(d, t) for d, n, t in points if 0.10 * n_jobs <= d <= 0.85 * n_jobs]
    if len(mid) < 2 or mid[-1][1] <= mid[0][1]:
        return None
    return (mid[-1][0] - mid[0][0]) / (mid[-1][1] - mid[0][1])


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def gb(x):
    return round(x / 2 ** 30, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cpu", "gpu"])
    ap.add_argument("--slots", type=int, nargs="+", required=True, help="slot counts to compare, run in this order")
    ap.add_argument("--n-sims", type=int, required=True, help="simulations per discard (config.json n_sims = real)")
    ap.add_argument("--problem", type=int, default=1, help="index in problems.json (the same one for every phase)")
    ap.add_argument("--budget-min", type=float, required=True, help="skip phases that would not finish in this time")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t_job = time.time()
    cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    mem_req = os.environ.get("SLURM_MEM_PER_NODE")    # MB
    import torch
    if a.kind == "cpu":
        torch.set_num_threads(cores)                    # as worker.py does
    agent = worker.make_agent(a.kind)                   # gpu: device="cuda", batch_size=1024, as worker.py
    cuda = a.kind == "gpu"
    # count network calls (one per engine step that has decisions) and the rows they carry: the GPU batch size
    calls = {"n": 0, "rows": 0}
    decide = agent.agent.decide_native

    def counted(native, n_req):
        calls["n"] += 1
        calls["rows"] += n_req
        return decide(native, n_req)

    agent.agent.decide_native = counted
    info = {"kind": a.kind, "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "cores": cores,
            "mem_requested_gb": round(int(mem_req) / 1024, 1) if mem_req else None, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda}
    if cuda:
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=torch.cuda.get_device_name(0), gpu_mem_gb=gb(props.total_memory))
    print("[bench]", json.dumps(info), flush=True)

    from mjsim import run_discard_simulation
    problems = json.load(open(ROOT / "problems.json", encoding="utf-8"))
    p = problems[a.problem]
    tap = ProgressTap(sys.stdout)
    sampler = RssSampler()

    def run(n_sims, slots):
        return run_discard_simulation(hand=p["hand"], draw=p["draw"], discards=p["discards"], seat=p["seat"],
                                      round=p["round"], dora_indicators=p["dora_indicator"], n_sims=n_sims,
                                      model=agent, seed=worker.problem_seed(p), common_walls=True, slots=slots,
                                      threads=cores, progress=True)

    # warm-up: loads everything and (GPU) captures the CUDA graphs for the small row buckets
    t0 = time.time()
    run(32, min(a.slots))
    print(f"[bench] warm-up {time.time() - t0:.0f} s, RSS {gb(rss_bytes())} GB", flush=True)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    sampler.take_peak()

    phases, longest = [], 0.0
    for slots in a.slots:
        elapsed = (time.time() - t_job) / 60
        if phases and elapsed + 1.3 * longest / 60 > a.budget_min:
            print(f"[bench] skipping slots={slots}: {elapsed:.0f} min used, a phase takes ~{longest / 60:.0f} min",
                  flush=True)
            continue
        timing0, stats0, calls0 = dict(agent.agent.timing), dict(agent.stats), dict(calls)
        tap.points.clear()
        c0, t0 = cpu_seconds(), time.time()
        sys.stdout = tap
        try:
            r = run(a.n_sims, slots)
        finally:
            sys.stdout = tap.stream
        wall, cpu = time.time() - t0, cpu_seconds() - c0
        longest = max(longest, wall)
        n_jobs = len(p["discards"]) * a.n_sims
        share = lambda k, src, base: round(100 * (src.get(k, 0.0) - base.get(k, 0.0)) / wall, 1)   # noqa: E731
        ph = {"slots": slots, "rounds": n_jobs, "seconds": round(wall, 1), "rounds_per_s": round(n_jobs / wall, 1),
              "steady_rounds_per_s": (lambda x: round(x, 1) if x else None)(steady_rate(tap.points, n_jobs)),
              "cpu_util_pct": round(100 * cpu / wall / cores, 1), "peak_rss_gb": gb(sampler.take_peak()),
              "rerolls": r.rerolls,
              # where the time went, % of wall: Rust encoding of the decisions, host batch staging, network forward
              # (on the GPU: launches plus the one wait per step for the result), event bookkeeping. The rest is
              # mjsim's Python loop and the engine's poll / step.
              "pct_encode": share("service", agent.agent.timing, timing0),
              "pct_stage": share("collate", agent.agent.timing, timing0),
              "pct_network": share("forward", agent.agent.timing, timing0),
              "pct_events": share("t_events", agent.stats, stats0)}
        ph["pct_other"] = round(100 - ph["pct_encode"] - ph["pct_stage"] - ph["pct_network"] - ph["pct_events"], 1)
        n_calls, rows = calls["n"] - calls0["n"], calls["rows"] - calls0["rows"]
        ph.update(network_calls=n_calls, network_rows=rows,
                  rows_per_call=round(rows / n_calls, 1) if n_calls else None,
                  calls_per_s=round(n_calls / wall, 1))
        if cuda:
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            ph.update(gpu_peak_reserved_gb=gb(torch.cuda.max_memory_reserved()),
                      gpu_in_use_gb=gb(total - free))      # whole device/MIG slice, CUDA context included
            torch.cuda.reset_peak_memory_stats()
        phases.append(ph)
        print("[bench] phase", json.dumps(ph), flush=True)

    sampler.stop.set()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    out = {"info": info, "phases": phases, "peak_rss_gb": gb(peak),
           "suggested_mem": f"{max(1, math.ceil(1.5 * peak / 2 ** 30))}G (peak RSS x 1.5, rounded up)",
           "minutes": round((time.time() - t_job) / 60, 1)}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[bench] summary", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
