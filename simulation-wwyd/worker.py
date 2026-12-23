"""Cluster worker: takes problems one at a time, simulates all of a problem's discards with Epsilon Prism and writes
<results_dir>/problems/<source>.json as soon as that problem is done. Any number of workers can run at once and be
restarted at any time: finished problems are skipped, a problem is claimed by an atomic mkdir, and a claim whose worker
died (no heartbeat for `stale_claim_minutes`) is taken over.

    python worker.py gpu [--minutes N]   # started by run_worker.sbatch (cpu also works, about 20x slower)
    python worker.py selftest            # a few seconds on the login node: checks the install
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

from report import load_todo, summarize

HERE = Path(__file__).resolve().parent


def load_config():
    cfg = json.load(open(os.environ.get("WWYD_CONFIG", HERE / "config.json"), encoding="utf-8"))
    cfg["results_dir"] = Path(cfg["results_dir"].format(netid=cfg["netid"]))
    return cfg


def problems_dir(cfg) -> Path:
    """Batch 0 (the first n_sims walls of every problem) goes to problems/, batch b > 0 (new walls) to problems-b<b>/."""
    b = int(cfg.get("batch", 0))
    return cfg["results_dir"] / ("problems" if b == 0 else f"problems-b{b}")


def problem_seed(p, batch=0):
    key = f"wwyd:{p['source']}" if batch == 0 else f"wwyd:{p['source']}:{batch}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def claim(claims: Path, name: str, stale_s: float) -> bool:
    d = claims / name
    try:
        os.mkdir(d)
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - d.stat().st_mtime < stale_s:
            return False
        os.rename(d, claims / f"{name}.stale.{os.getpid()}.{socket.gethostname()}")   # only one worker wins this
    except OSError:
        return False
    try:
        os.mkdir(d)
        return True
    except FileExistsError:
        return False


class Heartbeat:
    """Touches the claim every minute while its problem runs, so other workers know it is alive."""

    def __init__(self, path: Path):
        self.path, self.stop = path, threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop.wait(60):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def close(self):
        self.stop.set()
        self.t.join()


def write_json(path: Path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)   # atomic: a reader never sees half a file


def make_agent(kind, threads=1):
    """Epsilon Prism. On a GPU always compiled: the fused fp16 network as CUDA graphs, with its own kernels compiled at
    start-up (``check_compiled`` stops the worker otherwise). CPU workers run the same fused network in plain fp32."""
    os.environ.setdefault("EPSILON_WEIGHTS", str(HERE / "weights" / "epsilon-prism-v760"))
    from mjagents import load_agent

    if kind == "gpu":
        import torch
        if not torch.cuda.is_available():
            sys.exit("worker gpu: torch sees no GPU (torch %s, CUDA build %s). See README, 'GPU jobs fail'."
                     % (torch.__version__, torch.version.cuda))
        agent = load_agent("epsilon_prism", device="cuda", batch_size=1024, graphs=True, amp="fp16",
                           encode_threads=threads)
        print(check_compiled(agent), flush=True)
        return agent
    return load_agent("epsilon_prism", device="cpu")


def check_compiled(agent):
    """Exit unless the agent's network runs in compiled mode; returns a line for the log."""
    net = agent.agent.graphs
    fused = getattr(net, "fused", None)
    missing = [k for k in ("bias_kernel", "attend_kernel", "pack_kernel") if getattr(fused, k, None) is None]
    if net is None or not net.cuda or missing or agent.native is None:
        sys.exit(f"worker gpu: Epsilon Prism is not in compiled mode (CUDA graphs: {bool(net and net.cuda)}, missing "
                 f"kernels: {missing}, native: {agent.native is not None}). Rebuild the wheels and rerun setup.sh.")
    return f"Epsilon Prism compiled: CUDA graphs, own kernels, {str(fused.dtype).replace('torch.', '')}"


def bits(row):
    return "".join("1" if x else "0" for x in row)


def simulate(agent, p, n_sims, slots, threads, seed):
    from wwydsim import simulate as run

    before = dict(getattr(agent, "stats", {}) or {})
    r = run(p["hand"], p["draw"], p["discards"], p["seat"], p["round"], p["dora_indicator"], n_sims, agent,
            seed=seed, slots=slots, threads=threads)
    stats = r.agent_stats or {}
    raw = {
        "tiles": p["discards"],
        # per discard, per wall; wall j is the same for every discard. Only walls with status 0 for every discard
        # count (status: 0 played through, 1 ended before our turn, 2 abortive draw, 3 not played: wall dropped)
        "status": ["".join(str(int(x)) for x in row) for row in r.status],
        "deltas": r.deltas.tolist(),
        "won": [bits(row) for row in r.won],
        "dealt_in": [bits(row) for row in r.dealt_in],
        "draw": [bits(row) for row in r.exhaustive],
    }
    meta = {"seconds": round(r.seconds, 1),
            # the agent's counters are cumulative: this problem's share. move_mismatch is expected (our forced
            # discard differs from Epsilon's own pick), so it is not recorded; fallback / errors should stay 0
            "agent_problems": {k: stats.get(k, 0) - before.get(k, 0) for k in ("fallback", "errors")}}
    return raw, meta


def selftest():
    import riichienv
    from riichienv import GameRule

    assert hasattr(GameRule.default_tenhou(), "stable_wall"), \
        "this riichienv is the PyPI one, not the fork: rerun setup.sh"
    cfg = load_config()
    p = json.load(open(HERE / "problems.json", encoding="utf-8"))[0]
    raw, meta = simulate(make_agent("cpu"), p, 8, 16, 1, 1)
    s = summarize(p, raw)
    for d in s["data"]:
        print(f"  {d['tile']}: mean {d['mean']:+.0f}, win {100 * d['win']:.0f}% ({d['num_sims']} sims)")
    print(f"selftest ok ({meta['seconds']} s): riichienv {riichienv.__file__}; results go to {problems_dir(cfg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cpu", "gpu", "selftest"])
    ap.add_argument("--minutes", type=float, default=None, help="job time limit; stop taking problems before it ends")
    ap.add_argument("--max-problems", type=int, default=None, help="stop after this many problems (testing)")
    a = ap.parse_args()
    if a.kind == "selftest":
        return selftest()

    t_start = time.time()
    cfg = load_config()
    batch = int(cfg.get("batch", 0))
    out_dir = problems_dir(cfg)
    claims, err_dir = cfg["results_dir"] / f"claims{batch or ''}", cfg["results_dir"] / "errors"
    for d in (out_dir, claims, err_dir):
        d.mkdir(parents=True, exist_ok=True)
    problems = load_todo(json.load(open(HERE / "problems.json", encoding="utf-8")))
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    import torch
    torch.set_num_threads(threads)
    agent = make_agent(a.kind, threads)
    slots = cfg["slots_gpu"] if a.kind == "gpu" else cfg["slots_cpu"]
    tag = f"{a.kind} {os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', '-'))}" \
          f"_{os.environ.get('SLURM_ARRAY_TASK_ID', '-')} {socket.gethostname()}"
    print(f"[{tag}] {len(problems)} problems x {cfg['n_sims']} walls per discard, batch {batch}, threads={threads}",
          flush=True)

    stale_s = 60 * cfg["stale_claim_minutes"]
    deadline = t_start + 60 * a.minutes if a.minutes else None
    slowest, n_done = 0.0, 0
    for p in problems:
        if a.max_problems is not None and n_done >= a.max_problems:
            break
        name = p["source"]
        if (out_dir / f"{name}.json").exists():
            continue
        if deadline and time.time() + 1.5 * slowest + 120 > deadline:
            print(f"[{tag}] stopping: not enough time left for another problem", flush=True)
            break
        if not claim(claims, name, stale_s):
            continue
        hb = Heartbeat(claims / name)
        try:
            if (out_dir / f"{name}.json").exists():   # finished between the check and the claim
                continue
            t0 = time.time()
            seed = problem_seed(p, batch)
            raw, meta = simulate(agent, p, cfg["n_sims"], slots, threads, seed)
            result = summarize(p, raw)
            result.update(meta, worker=a.kind, host=socket.gethostname(), seed=seed, batch=batch,
                          finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"), raw=raw)
            write_json(out_dir / f"{name}.json", result)
            dt = time.time() - t0
            slowest = max(slowest, dt)
            n_done += 1
            rounds = len(p["discards"]) * cfg["n_sims"]
            print(f"[{tag}] {name}: {rounds} rounds in {dt:.0f} s ({rounds / dt:.1f}/s), "
                  f"{result['n_kept']} walls kept", flush=True)
        except Exception:
            msg = traceback.format_exc()
            print(f"[{tag}] {name} FAILED\n{msg}", flush=True)
            (err_dir / f"{name}.{os.getpid()}.txt").write_text(msg, encoding="utf-8")
        finally:
            hb.close()
            try:
                os.rmdir(claims / name)
            except OSError:
                pass
    print(f"[{tag}] done: {n_done} problems this job, {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
