"""Cluster worker: takes problems one at a time, simulates all of a problem's discards with Epsilon Prism and writes
<results_dir>/problems/<source>.json as soon as that problem is done. Any number of workers (CPU and GPU jobs mixed)
can run at once and be restarted at any time: finished problems are skipped, a problem is claimed by an atomic mkdir,
and a claim whose worker died (no heartbeat for `stale_claim_minutes`) is taken over.

    python worker.py cpu|gpu [--minutes N]   # started by run_worker.sbatch
    python worker.py selftest                # a few seconds on the login node: checks the install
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

from report import summarize

HERE = Path(__file__).resolve().parent


def load_config():
    cfg = json.load(open(os.environ.get("WWYD_CONFIG", HERE / "config.json"), encoding="utf-8"))
    cfg["results_dir"] = Path(cfg["results_dir"].format(netid=cfg["netid"]))
    return cfg


def problem_seed(p):
    return int.from_bytes(hashlib.sha256(f"wwyd:{p['source']}".encode()).digest()[:8], "little")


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


def make_agent(kind):
    os.environ.setdefault("EPSILON_WEIGHTS", str(HERE / "weights" / "epsilon-prism-v760"))
    from mjagents import load_agent

    if kind == "gpu":
        import torch
        if not torch.cuda.is_available():
            sys.exit("worker gpu: torch sees no GPU (torch %s, CUDA build %s). See README, 'GPU jobs fail'."
                     % (torch.__version__, torch.version.cuda))
        return load_agent("epsilon_prism", device="cuda", batch_size=1024)
    return load_agent("epsilon_prism", device="cpu")


def simulate(agent, p, n_sims, slots, threads, seed):
    from mjsim import run_discard_simulation

    before = dict(getattr(agent, "stats", {}) or {})
    r = run_discard_simulation(hand=p["hand"], draw=p["draw"], discards=p["discards"], seat=p["seat"],
                               round=p["round"], dora_indicators=p["dora_indicator"], n_sims=n_sims, model=agent,
                               seed=seed, common_walls=True, slots=slots, threads=threads)
    stats = r.agent_stats or {}
    raw = {
        "tiles": p["discards"],
        # per discard, per simulation; simulation j of every discard used the same wall
        "deltas": r.deltas.tolist(),
        "won": ["".join("1" if x else "0" for x in row) for row in r.won],
        "dealt_in": ["".join("1" if x else "0" for x in row) for row in r.dealt_in],
        "draw": ["".join("1" if x else "0" for x in row) for row in r.exhaustive],
    }
    meta = {"rerolls": r.rerolls, "seconds": round(r.seconds, 1),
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
    raw, meta = simulate(make_agent("cpu"), p, 8, 16, 2, 1)
    s = summarize(p, raw)
    for d in s["data"]:
        print(f"  {d['tile']}: mean {d['mean']:+.0f}, win {100 * d['win']:.0f}% ({d['num_sims']} sims)")
    print(f"selftest ok ({meta['seconds']} s): riichienv {riichienv.__file__}; results go to {cfg['results_dir']}")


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
    res = cfg["results_dir"]
    out_dir, claims, err_dir = res / "problems", res / "claims", res / "errors"
    for d in (out_dir, claims, err_dir):
        d.mkdir(parents=True, exist_ok=True)
    problems = json.load(open(HERE / "problems.json", encoding="utf-8"))
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    if a.kind == "cpu":
        import torch
        torch.set_num_threads(threads)
    agent = make_agent(a.kind)
    slots = cfg["slots_gpu"] if a.kind == "gpu" else cfg["slots_cpu"]
    tag = f"{a.kind} {os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', '-'))}" \
          f"_{os.environ.get('SLURM_ARRAY_TASK_ID', '-')} {socket.gethostname()}"
    print(f"[{tag}] {len(problems)} problems x {cfg['n_sims']} sims per discard, threads={threads}", flush=True)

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
            raw, meta = simulate(agent, p, cfg["n_sims"], slots, threads, problem_seed(p))
            result = summarize(p, raw)
            result.update(meta, worker=a.kind, host=socket.gethostname(), seed=problem_seed(p),
                          finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"), raw=raw)
            write_json(out_dir / f"{name}.json", result)
            dt = time.time() - t0
            slowest = max(slowest, dt)
            n_done += 1
            rounds = len(p["discards"]) * cfg["n_sims"]
            print(f"[{tag}] {name}: {rounds} rounds in {dt:.0f} s ({rounds / dt:.1f}/s)", flush=True)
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
