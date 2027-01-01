# SPDX-License-Identifier: MIT
"""The wwyd batch: skipping, resuming, the output file and the numbers in it."""
import json

import numpy as np
import pytest

from mjsim import wwyd
from mjsim.rounds import StartConditions, simulate_rounds

HAND = "2m 2m 3m 3p 3p 6p 7p 8p 6s 7s 7s 8s 8s".split()


def problem(source, discards=("2m", "8s")):
    return {"source": source, "hand": HAND, "draw": "8s", "seat": 2, "round": "E1", "dora_indicator": "7p",
            "answers": ["2m"], "discards": list(discards), "epsilon_ev": {"2m": {"ev": 0.5, "n": 32}}}


def entry(source, sims):
    return {"source": source, "seat": "W", "round": "E", "turn": "7", "indicator": "7p", "hand": HAND, "draw": "8s",
            "answer": "2m", "comment": ["é"],
            "epsilon_prism": {"data": [{"tile": t, "num_sims": sims} for t in ("8s", "2m")], "paired": []}}


@pytest.fixture
def files(tmp_path):
    src, probs = tmp_path / "in.json", tmp_path / "problems.json"
    rows = [entry("a", 5), entry("done", 39), entry("b", 5), entry("c", 5)]
    src.write_bytes(("[\r\n" + ",\r\n".join("  " + json.dumps(e, ensure_ascii=False) for e in rows) + "\r\n]").encode())
    probs.write_text(json.dumps([problem("a"), problem("done"), problem("b", ("2m", "8s", "3m")), problem("c")]))
    return src, probs, tmp_path / "out"


def run(files, *extra):
    src, probs, out = files
    wwyd.main([str(src), "--problems", str(probs), "--out", str(out), "-n", "40", "--bot", "random", "--key", "epsilon_prism", "--slots", "16",
               "--threads", "2", *extra])


def test_run_resume_and_merge(files, capsys, monkeypatch):
    src, _, out = files
    before = src.read_bytes()
    merges = []
    real = wwyd.write_merged
    monkeypatch.setattr(wwyd, "write_merged", lambda *x: merges.append(real(*x)) or merges[-1])
    run(files, "--only", "a")
    assert "1 to do (2 discards, 80 rounds)" in capsys.readouterr().out
    first = (out / "problems" / "a.json").read_bytes()
    merges.clear()
    run(files, "--batch", "1")
    assert "1 already in wwyd.json, 1 done in" in capsys.readouterr().out
    assert merges == [2, 3, 3]                                      # after every batch, then at the end
    assert (out / "problems" / "a.json").read_bytes() == first      # not played again
    assert src.read_bytes() == before
    old, new = before.split(b"\r\n"), (out / "wwyd.json").read_bytes().split(b"\r\n")
    assert len(old) == len(new) and [o == n for o, n in zip(old, new)] == [True, False, True, False, False, True]
    got = {e["source"]: e for e in json.loads((out / "wwyd.json").read_text(encoding="utf-8"))}
    b = got["b"]["epsilon_prism"]
    assert got["b"]["comment"] == ["é"] and len(b["data"]) == 3 and len(b["paired"]) == 3
    assert [d["mean"] for d in b["data"]] == sorted((d["mean"] for d in b["data"]), reverse=True)
    raw = np.load(out / "raw" / "b.npz")
    kept = (raw["reached"] & (~raw["drawn"] | raw["exhaustive"])).all(axis=0)
    i = {t: k for k, t in enumerate(raw["tiles"])}
    for d in b["data"]:
        assert d["num_sims"] == kept.sum() and d["mean"] == pytest.approx(raw["deltas"][i[d["tile"]]][kept].mean())
    for t in b["paired"]:
        gap = raw["deltas"][i[t["tiles"][0]]][kept] - raw["deltas"][i[t["tiles"][1]]][kept]
        assert t["mean_diff"] == pytest.approx(gap.mean()) and t["mean_diff"] >= 0
    with pytest.raises(SystemExit):
        run(files, "--seed", "1")      # other settings must not be mixed into the same folder


def test_edited_discards_are_played_again(files, capsys):
    src, probs, out = files
    run(files, "--only", "a")
    assert json.loads((out / "run.json").read_text())["agent"]["class"].startswith("mjagents")
    probs.write_text(json.dumps([problem("a", ("2m", "8s", "3m"))]))
    capsys.readouterr()
    run(files, "--only", "a")
    assert "1 to do (3 discards" in capsys.readouterr().out
    assert {d["tile"] for d in json.loads((out / "problems" / "a.json").read_text())["data"]} == {"2m", "8s", "3m"}


def test_run_from_before_versions_were_recorded_resumes(files):
    out = files[2]
    run(files, "--only", "a")
    old = json.loads((out / "run.json").read_text())
    (out / "run.json").write_text(json.dumps({k: old[k] for k in ("sims", "seed", "bot", "bot_args")}))
    run(files, "--only", "a", "b")
    assert (out / "problems" / "b.json").exists()


def test_refuses_wrong_position_and_overwriting(files, tmp_path):
    src, probs, out = files
    with pytest.raises(SystemExit):
        wwyd.main([str(tmp_path / "wwyd.json"), "--out", str(tmp_path)])
    bad = problem("a")
    bad["draw"] = "7s"
    probs.write_text(json.dumps([bad]))
    with pytest.raises(ValueError):
        run(files, "--only", "a")


def test_shared_queue_matches_single_runs():
    """Rounds of several conditions sharing slots give what each condition gives alone."""
    from mjagents import load_agent
    from mjsim.rounds import simulate_many

    jobs = [(s, 3) for s in wwyd.starts(problem("x"))] + [(StartConditions("S2"), 4)]
    many = dict(simulate_many(jobs, load_agent("first"), 30, slots=13, threads=2))
    assert sorted(many) == [0, 1, 2]
    for i, (s, seed) in enumerate(jobs):
        alone = simulate_rounds(s, load_agent("first"), 30, seed=seed, slots=8, threads=2)
        assert (alone.deltas == many[i].deltas).all() and (alone.exhaustive == many[i].exhaustive).all()


def test_shipped_problems_are_playable():
    for p in wwyd.load_json(wwyd.PROBLEMS):
        assert len(wwyd.starts(p)) == len(p["discards"]) >= 2


def test_epsilon_versions_have_blocks_of_their_own():
    assert wwyd.default_key("epsilon_prism", {"version": "v760"}) == "epsilon_prism"
    assert wwyd.default_key("epsilon_prism", {}) == "epsilon_prism_v4.0"
    assert wwyd.default_key("pxr", {}) == "pxr"
