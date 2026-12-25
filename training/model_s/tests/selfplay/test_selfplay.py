# SPDX-License-Identifier: MIT
"""Self-play runner, records, start states, behaviour log-probs and the mismatch check (CPU, tiny model)."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

pytest.importorskip("riichienv_ext")
torch = pytest.importorskip("torch")
torch.set_num_threads(4)

import riichienv_ext as X  # noqa: E402

from mjagents import RandomAgent as PollRandomAgent, default_env_factory  # noqa: E402
from mjtrain_model_s.selfplay import (HEADS, MixtureSeatSampler, RoundContexts, SelfPlayRunner, StartSampler,  # noqa: E402
                               align_omniscient, decompose, extract_round_contexts, head_logprobs, load_records,
                               save_records, tokenize_record)
from mjtrain_model_s.selfplay.check import logprob_mismatch  # noqa: E402
from mjtrain_model_s.selfplay.learner import LearnerAgent  # noqa: E402
from mjagents_model_s.agent import ModelAgent  # noqa: E402
from mjagents_model_s.model import actions as A  # noqa: E402

from selfplay_ctx import CTX  # noqa: E402


class Spy:
    """env_factory that keeps the env, records every poll's done flags and (optionally) the engine's game logs."""

    def __init__(self, threads=2, record_logs=False):
        self.threads, self.record_logs = threads, record_logs
        self.env = None
        self.done_polls = []
        self.logs = {}

    def __call__(self, n, seeds):
        env = default_env_factory(threads=self.threads, record_logs=self.record_logs)(n, seeds)
        spy = self

        class Proxy:
            def __getattr__(self, name):
                return getattr(env, name)

            def poll(self, *a, **k):
                p = env.poll(*a, **k)
                if p["done"].any():
                    spy.done_polls.append(int(p["done"].sum()))
                if spy.record_logs:
                    for gid, seed, gz in env.pop_finished_logs():
                        spy.logs[seed] = [json.loads(x) for x in gzip.decompress(gz).decode().splitlines()]
                return p

        self.env = Proxy()
        return self.env


def make_learner(export, **kw):
    kw.setdefault("amp", None)
    kw.setdefault("device", "cpu")
    return LearnerAgent(export, **kw)


@pytest.fixture(scope="module")
def played(round_export):
    """Mixed table games (learner + random), half of them mid-game starts, engine logs kept."""
    spy = Spy(record_logs=True)
    learner = make_learner(round_export, seed=3, batch_size=32, kv_cache=True)
    runner = SelfPlayRunner(spy, learner, {"random": PollRandomAgent(5)}, slots=4, seed=11,
                            mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX))
    recs = runner.run(n_games=10)
    return runner, learner, spy, recs


# ------------------------------------------------------------------------------------------------------ runner
def test_runner_finishes_games_refills_and_desynchronises(played):
    runner, learner, spy, recs = played
    assert len(recs) == 10 and runner.stats["games"] == 10
    assert sorted(r.meta["game_id"] for r in recs) == list(range(10))  # 10 games through 4 slots: refill worked
    assert len(spy.done_polls) >= 4 and max(spy.done_polls) < 4  # the slots did not all finish on the same poll
    for r in recs:
        assert sorted(r.meta["final_ranks"]) == [1, 2, 3, 4]
        assert sum(r.meta["final_scores"]) == 100000
    st = runner.summary()
    assert st["agent_decisions"]["learner"] == st["learner_rows"] and st["decisions"] > 0
    assert sum(st["agent_decisions"].values()) == st["decisions"]


def test_seat_assignments_follow_the_sampler(played):
    runner, _, _, recs = played
    for r in recs:
        job = runner._job(r.meta["game_id"])  # deterministic per job id
        assert r.meta["seat_names"] == job.seat_names
        assert r.meta["learner_seats"] == [s for s, n in enumerate(job.seat_names) if n == "learner"]
        assert r.meta["learner_seats"]
        assert r.meta["seed"] == job.seed
    # the rows of every seat are answered by that seat's agent: learner rows carry a version, random rows do not
    for r in recs:
        ls = r.learner_seats
        is_l = np.isin(r.dec["player"], ls)
        assert (r.beh["version"][is_l] >= 0).all() and (r.beh["version"][~is_l] == -1).all()


def test_mixture_sampler_draws_all_seats_and_rejects_learnerless_tables():
    s = MixtureSeatSampler({"learner": 0.6, "snap": 0.2, "mortal": 0.2})
    rng = np.random.default_rng(0)
    draws = [s(rng) for _ in range(4000)]
    assert all("learner" in d and len(d) == 4 for d in draws)
    assert {d.index("learner") for d in draws} == {0, 1, 2, 3}
    assert {n for d in draws for n in d} == {"learner", "snap", "mortal"}
    share = np.mean([n == "learner" for d in draws for n in d])
    assert abs(share - 0.6 / (1 - 0.4 ** 4)) < 0.02  # conditional on at least one learner seat: 61.6%, not 70%
    with pytest.raises(ValueError):
        MixtureSeatSampler({"learner": 0.0, "snap": 1.0})


def test_summary_reports_the_realised_learner_share(played):
    runner = played[0]
    st = runner.summary()
    seats = st["seat_names"]
    assert abs(st["learner_seat_share"] - seats["learner"] / sum(seats.values())) < 1e-12
    assert 0.4 < st["learner_seat_share"] < 0.95


def test_midgame_starts_begin_at_the_requested_round(played):
    _, _, _, recs = played
    mid = [r for r in recs if r.meta["start"]["kind"] == "round"]
    full = [r for r in recs if r.meta["start"]["kind"] == "full"]
    assert mid and full
    for r in mid:
        c = r.meta["start"]["ctx"]
        k = r.ky
        assert int(k["bakaze"][0]) == c["bakaze"] and int(k["oya"][0]) == c["oya"] and int(k["kyoku"][0]) == c["oya"] + 1
        assert int(k["honba"][0]) == c["honba"] and int(k["kyotaku"][0]) == c["kyotaku"]
        assert list(k["scores"][0]) == c["scores"]
        from riichienv import WallLayout, round_wall
        lay = WallLayout.from_permutation(round_wall(r.meta["seed"], c["bakaze"], c["oya"] + 1, c["honba"]))
        for seat in range(4):
            want = sorted(X.tile136_to_37(t) for t in lay.haipai[(seat - c["oya"]) % 4])  # haipai[0] is the dealer's
            assert sorted(int(t) for t in k["tehais"][0, seat]) == want
        assert list(r.round_table()["scores"][0]) == c["scores"]
    for r in full:
        assert int(r.ky["bakaze"][0]) == 0 and int(r.ky["oya"][0]) == 0 and list(r.ky["scores"][0]) == [25000] * 4


def test_record_event_tables_equal_the_engine_logs(played):
    _, _, spy, recs = played
    for r in recs:
        t = X.encode_events(spy.logs[r.meta["seed"]], None)
        for k in ("type", "actor", "target", "pai", "flags", "consumed"):
            assert np.array_equal(r.ev[k], t["ev_" + k]), k
        for k in ("event_row", "bakaze", "kyoku", "honba", "kyotaku", "oya", "dora_marker", "scores", "tehais"):
            assert np.array_equal(r.ky[k], t["ky_" + k]), k
        for k in ("event_row", "kind", "actor", "target", "deltas", "ura_markers"):
            assert np.array_equal(r.oc[k], t["oc_" + k]), k


def test_exactly_once_answers_and_legality_are_enforced(round_export):
    class Greedy(PollRandomAgent):  # also answers rows it does not own
        def act(self, poll):
            return np.zeros(int(poll["n_decisions"]), np.int16)

    class Illegal(PollRandomAgent):
        def act(self, poll):
            out = super().act(poll)
            sel = out >= 0
            bad = ~((poll["mask"] >> np.uint64(45)) & np.uint64(1)).astype(bool) & sel
            out[bad] = 45
            return out

    learner = make_learner(round_export)
    for opp in (Greedy(1), Illegal(1)):
        runner = SelfPlayRunner(default_env_factory(threads=1), learner, {"x": opp}, slots=2, seed=1,
                                mixture={"learner": 0.5, "x": 0.5})
        with pytest.raises(RuntimeError):
            runner.run(n_games=4)


def test_run_needs_a_budget(round_export):
    runner = SelfPlayRunner(default_env_factory(threads=1), make_learner(round_export), slots=2)
    with pytest.raises(ValueError):
        runner.run()
    recs = runner.run(max_seconds=0.01)  # in-flight games finish
    assert len(recs) >= 2


def test_validate_rejects_negative_decision_rows(played):
    rec = played[3][0]
    bad = type(rec)(rec.ev, rec.ky, rec.oc, {**rec.dec, "event_row": rec.dec["event_row"] - 10**6}, rec.beh, rec.meta)
    with pytest.raises(ValueError):
        bad.validate()


def test_set_weights_stamps_the_version(round_export):
    learner = make_learner(round_export, version=3, seed=1)
    runner = SelfPlayRunner(default_env_factory(threads=1), learner, slots=2, seed=2)
    r1 = runner.run(n_games=2)
    assert {int(v) for r in r1 for v in r.beh["version"]} == {3}
    learner.set_weights({"_orig_mod." + k: v for k, v in learner.model.state_dict().items()}, 4)
    r2 = runner.run(n_games=2)
    assert {int(v) for r in r2 for v in r.beh["version"]} == {4}
    assert {r.meta["game_id"] for r in r1}.isdisjoint({r.meta["game_id"] for r in r2})


# ----------------------------------------------------------------------------------------------------- records
def test_records_round_trip(played, tmp_path):
    _, _, _, recs = played
    path = save_records(tmp_path / "batch0", recs)
    with np.load(path, allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)
    back = load_records(tmp_path / "batch0")
    assert len(back) == len(recs)
    for a, b in zip(recs, back):
        assert a.meta == b.meta
        for name in ("ev", "ky", "oc", "dec", "beh"):
            ta, tb = getattr(a, name), getattr(b, name)
            assert ta.keys() == tb.keys()
            for k in ta:
                assert ta[k].dtype == tb[k].dtype and np.array_equal(ta[k], tb[k], equal_nan=True), (name, k)


def test_tokenize_record_matches_the_recorded_decisions(played):
    _, _, _, recs = played
    n = 0
    for r in recs:
        for seat in r.learner_seats:
            o = tokenize_record(r, seat, "player")
            rows = r.rows(seat)
            assert len(o["dec_target"]) == len(rows)
            assert np.array_equal(o["dec_target"].astype(int), r.dec["action"][rows].astype(int))
            assert np.array_equal(o["beh_logp"], r.beh["logp"][rows])
            n += len(rows)
        # opponents' rows are tokenizable too (their decisions are in the table)
        for seat in set(range(4)) - set(r.learner_seats):
            tokenize_record(r, seat, "player")
    assert n > 100
    with pytest.raises(ValueError):
        tokenize_record(recs[0], None, "player")


def test_omniscient_view_and_ev_count_alignment(played):
    _, _, _, recs = played
    n = 0
    for r in recs:
        omni = tokenize_record(r, view="omniscient")
        assert "dec_pos" not in omni or len(omni["dec_pos"]) == 0
        for seat in r.learner_seats:
            o = tokenize_record(r, seat, "player")
            t = align_omniscient(o, omni)  # raises when a decision does not align to a token of its round
            assert len(t) == len(o["dec_pos"])
            assert (omni["ev_count"][t] <= o["ev_count"][o["dec_pos"]]).all()
            nxt = np.minimum(t + 1, len(omni["ev_count"]) - 1)
            ok = (omni["ev_count"][nxt] > o["ev_count"][o["dec_pos"]]) | (nxt == t)
            ok |= omni["round_offsets"][np.searchsorted(omni["round_offsets"], nxt, side="right") - 1] != \
                omni["round_offsets"][np.searchsorted(omni["round_offsets"], t, side="right") - 1]
            assert ok.all()  # the next omniscient token of the round is strictly later
            n += len(t)
    assert n > 100


# --------------------------------------------------------------------------------------- behaviour log-probs
def test_behaviour_logprobs_are_valid(played):
    _, _, _, recs = played
    seen_copy = False
    for r in recs:
        b = r.beh
        learner_rows = b["version"] >= 0
        assert learner_rows.any()
        lp, used = b["logp_heads"][learner_rows], b["used"][learner_rows]
        assert np.isfinite(lp).all() and (lp <= 1e-6).all()
        assert (lp[~used] == 0).all()
        assert np.allclose(b["logp"][learner_rows], lp.sum(1), atol=1e-6)
        assert (b["entropy"][learner_rows] >= -1e-6).all()
        forced = b["forced"][learner_rows]
        assert (b["logp"][learner_rows][forced] == 0).all() and (b["entropy"][learner_rows][forced] == 0).all()
        assert not used[forced].any()
        assert np.isnan(b["logp"][~learner_rows]).all()
        seen_copy |= bool(used[:, 2].any())
    assert seen_copy  # the red-copy head was sampled somewhere
    # a row that is not forced carries at least one used head
    assert any((r.beh["used"][r.beh["version"] >= 0][~r.beh["forced"][r.beh["version"] >= 0]].any(1)).all() for r in recs)


def test_head_logprobs_against_a_manual_computation():
    rng = np.random.default_rng(0)
    n = 6
    # rows: discard-only turn, turn with riichi (discard chosen), turn with riichi (riichi chosen), response (pon),
    # kan-select, discard of a 5 with red + normal both legal (red chosen)
    discard_bits = lambda *tiles: sum(1 << t for t in tiles)  # noqa: E731
    masks = np.array([discard_bits(0, 1, 2), discard_bits(0, 1) | 1 << 37, discard_bits(0, 1) | 1 << 37,
                      1 << 45 | 1 << 41 | 1 << 38, discard_bits(3, 9), discard_bits(4, 7) | 1 << 34], np.int64)
    ks = np.array([0, 0, 0, 0, 1, 0], bool)
    acts = np.array([1, 0, 37, 41, 9, 34])
    out = {"turn_action": torch.randn(n, 5), "discard": torch.randn(n, 34), "response": torch.randn(n, 7),
           "kan_select": torch.randn(n, 34), "discard_copy": torch.randn(n, 4)}
    leg = A.head_legal(masks, ks)
    from mjagents_model_s.model.model import expand_bits, _mask_logits
    out["turn_action"] = _mask_logits(out["turn_action"], expand_bits(torch.from_numpy(leg["turn"]), 5))
    out["discard"] = _mask_logits(out["discard"], expand_bits(torch.from_numpy(leg["disc"]), 34))
    out["response"] = _mask_logits(out["response"], expand_bits(torch.from_numpy(leg["resp"]), 7))
    out["kan_select"] = _mask_logits(out["kan_select"], expand_bits(torch.from_numpy(masks), 34) & torch.from_numpy(ks)[:, None])
    choice, used = decompose(acts, masks, ks)
    assert used.tolist() == [[0, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1],
                             [0, 1, 1, 0, 0]]
    lp, u, ent = head_logprobs(out, masks, ks, acts, 1.0)
    ls = lambda k: torch.log_softmax(out[k], -1)  # noqa: E731
    assert torch.allclose(lp[0, 1], ls("discard")[0, 1]) and torch.allclose(lp[1, 1], ls("discard")[1, 0])
    assert torch.allclose(lp[1, 0], ls("turn_action")[1, 0])  # "discard" of the turn head, then the discard head
    assert torch.allclose(lp[2, 0], ls("turn_action")[2, 1])  # riichi
    assert torch.allclose(lp[3, 3], ls("response")[3, 4])     # pon
    assert torch.allclose(lp[4, 4], ls("kan_select")[4, 9])
    assert torch.allclose(lp[5, 1], ls("discard")[5, 4])       # 5m red chosen: discard head picks type 4 ...
    assert torch.allclose(lp[5, 2], torch.nn.functional.logsigmoid(out["discard_copy"][5, 0]))  # ... and the red bit
    assert (lp <= 0).all() and (ent >= 0).all()
    # joint entropy at the riichi row: H(turn) + P(discard) H(discard)
    pt, pd = ls("turn_action")[1].exp(), ls("discard")[1].exp()
    h = lambda p: -(p[p > 0] * p[p > 0].log()).sum()  # noqa: E731
    assert torch.allclose(ent[1], h(pt) + pt[0] * h(pd), atol=1e-6)
    # temperature: log-probs of softmax(logits / T)
    lp2, _, _ = head_logprobs(out, masks, ks, acts, 2.0)
    assert torch.allclose(lp2[0, 1], torch.log_softmax(out["discard"][0] / 2.0, -1)[1])
    with pytest.raises(ValueError):  # a discard on a response row is not an action of any head there
        decompose(np.array([5]), np.array([1 << 45 | 1 << 41]), np.array([False]))


# ---------------------------------------------------------------------------------------- mismatch check
@pytest.mark.parametrize("kv", [False, True])
def test_logprob_mismatch_is_zero_in_fp32(round_export, kv):
    learner = make_learner(round_export, seed=4, batch_size=16, kv_cache=kv)
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=21,
                            mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX))
    recs = runner.run(n_games=6)
    res = logprob_mismatch(learner.model, recs, device="cpu", amp=None)
    assert res["n_rows"] > 200 and res["n_skipped"] == 0
    assert res["max_abs_joint"] < 1e-4 and res["max_abs_entropy"] < 1e-4
    for h in HEADS:
        assert res["heads"][h]["max_abs"] < 1e-4
    # a perturbed model is detected
    with torch.no_grad():
        for prm in learner.model.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    assert logprob_mismatch(learner.model, recs, device="cpu", amp=None)["max_abs_joint"] > 1e-3


# ---------------------------------------------------------------------------------------------------- starts
def test_start_sampler_weights_and_modes():
    ctx = RoundContexts.from_list(CTX + [dict(scores=[25000] * 4, bakaze=0, oya=0)])
    assert ctx.all_last.tolist() == [False, True, True, False]
    assert ctx.close(4000).tolist() == [False, False, True, False]  # S1+ and 1st/2nd or 3rd/4th within 4000
    s = StartSampler(1.0)
    assert s(np.random.default_rng(0), 5).kind == "full"
    with pytest.raises(ValueError):
        StartSampler(0.5)
    s = StartSampler(0.0, ctx, oversample_all_last=10.0, oversample_close=1.0)
    key = lambda c: (c["bakaze"], c["oya"])  # noqa: E731
    rows = [key(ctx.row(j)) for j in range(4)]
    n = np.bincount([rows.index(key(s(np.random.default_rng(i), 1).ctx)) for i in range(400)], minlength=4)
    assert n[3] < n[1] and n[3] < n[2]  # the early round is rarer than the (10x) all-last ones
    half = StartSampler(0.5, ctx)
    kinds = [half(np.random.default_rng(i), 1).kind for i in range(400)]
    assert 0.35 < kinds.count("full") / 400 < 0.65


def test_extract_round_contexts_hanchan_only(tmp_path):
    def shard(name, go, bakaze_per_game):
        rows = []
        off = [0]
        for bz in bakaze_per_game:
            for k in range(len(bz)):
                rows.append((bz[k], k % 4 + 1))
            off.append(len(rows))
        n = len(rows)
        ids = np.array([f"log{name}{i}".encode() for i in range(len(bakaze_per_game))])
        np.savez(tmp_path / f"shard_{name}.npz", g_go_type=np.array(go, np.int32), g_log_id=ids,
                 g_ky_off=np.array(off, np.int64), ky_scores=np.full((n, 4), 25000, np.int32),
                 ky_bakaze=np.array([r[0] for r in rows], np.uint8), ky_kyoku=np.array([r[1] for r in rows], np.uint8),
                 ky_oya=np.array([r[1] - 1 for r in rows], np.uint8), ky_honba=np.zeros(n, np.uint8),
                 ky_kyotaku=np.zeros(n, np.uint8))

    from mjtrain_model_s.selfplay.starts import split_of
    shard("a", [169] * 60 + [161] * 40, [[0, 0, 0, 1, 1]] * 100)  # 161 = 0xA1: east-only (no 0x08 bit)
    ctx = extract_round_contexts(tmp_path, tmp_path / "ctx.npz", split="train")
    n_train = sum(split_of(f"loga{i}".encode()) == "train" for i in range(60))
    assert len(ctx) == 5 * n_train and extract_round_contexts.skipped["east_only_games"] > 0
    assert RoundContexts.load(tmp_path / "ctx.npz").scores.shape == (len(ctx), 4)
    with np.load(tmp_path / "ctx.npz", allow_pickle=False) as z:
        assert set(z.files) == {"scores", "bakaze", "kyoku", "oya", "honba", "kyotaku"}


# ------------------------------------------------------------------------- random tables (no model: fast, many games)
class RandomLearner(PollRandomAgent):
    """Stand-in learner: uniform random answers, zero behaviour log-probs (the runner only needs the protocol)."""
    needs_omniscient = True

    def act(self, poll):
        out = super().act(poll)
        n = len(out)
        self.behaviour = {"logp_heads": np.zeros((n, 5), np.float32), "used": np.zeros((n, 5), bool),
                          "logp": np.zeros(n, np.float32), "entropy": np.zeros(n, np.float32),
                          "forced": np.zeros(n, bool), "version": np.zeros(n, np.int32)}
        return out


def test_random_tables_cover_kan_select_and_preempted_windows():
    runner = SelfPlayRunner(default_env_factory(threads=2), RandomLearner(7), slots=16, seed=5,
                            start_sampler=StartSampler(0.5, CTX))
    recs = runner.run(n_games=48)
    assert len(recs) == 48
    n_ks = sum(int(r.dec["kan_select"].sum()) for r in recs)
    assert n_ks > 0 and runner.stats["preempted"] > 0
    for r in recs:
        omni = tokenize_record(r, view="omniscient")
        for seat in range(4):
            o = tokenize_record(r, seat, "player")  # asserts decisions == recorded rows
            if len(o["dec_pos"]):
                align_omniscient(o, omni)


# ------------------------------------------------------------------------------------------ sanchahou (forced deal)
def _layout(hands, first_draw):
    used = [False] * 136

    def alloc(t):
        for i in range(t * 4, t * 4 + 4):
            if not used[i]:
                used[i] = True
                return i
        raise AssertionError(t)

    haipai = [[alloc(t) for t in h] for h in hands]
    first = alloc(first_draw)
    rest = [i for i in range(136) if not used[i]]
    return {"haipai": haipai, "live": [first] + rest[:69], "rinshan": rest[69:73], "dora_ind": rest[73:78],
            "ura_ind": rest[78:83]}


class ScriptLearner(RandomLearner):
    """Rons whenever it can, discards East (27) whenever it can, else random."""

    def act(self, poll):
        out = super().act(poll)
        for i, m in enumerate(poll["mask"].tolist()):
            if out[i] >= 0 and m >> 43 & 1:
                out[i] = 43
            elif out[i] >= 0 and m >> 27 & 1 and not m >> 45 & 1 and not poll["kan_select"][i]:
                out[i] = 27
        return out


def test_sanchahou_rons_are_executed_actions_with_consistent_targets():
    """Three seats ron the dealer's East at once: the engine aborts the round. The table labels the rows pass (45, shard
    convention), the tokenizer yields dec_target 43, which is the executed action beh_action."""
    hands = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
             [31, 31, 31, 0, 1, 2, 9, 10, 11, 18, 19, 20, 27],
             [32, 32, 32, 3, 4, 5, 12, 13, 14, 21, 22, 23, 27],
             [33, 33, 33, 6, 7, 8, 15, 16, 17, 24, 25, 26, 27]]
    layout = _layout(hands, 27)
    ctx = dict(scores=[25000] * 4, bakaze=0, kyoku=1, oya=0, honba=0, kyotaku=0)

    from mjtrain_model_s.selfplay import StartSpec
    runner = SelfPlayRunner(default_env_factory(threads=1), ScriptLearner(3), slots=1, seed=1,
                            start_sampler=lambda rng, seed: StartSpec("round", seed, ctx, layout))
    rec = runner.run(n_games=1)[0]
    assert rec.meta["n_aborted"] == 3 and rec.meta["start"]["custom_layout"]
    first = rec.dec["event_row"] == rec.dec["event_row"][rec.dec["player"] == 1][0]
    rows = np.flatnonzero(first & (rec.dec["player"] > 0))
    assert list(rec.dec["action"][rows]) == [45, 45, 45] and list(rec.beh["action"][rows]) == [43, 43, 43]
    for seat in (1, 2, 3):
        o = tokenize_record(rec, seat, "player")  # asserts dec_target == beh_action for every row of the seat
        assert 43 in o["dec_target"].tolist()
        assert (o["dec_target"].astype(int) == rec.beh["action"][rec.rows(seat)]).all()
    assert (tokenize_record(rec, 1, "player")["kind"] == X.KINDS["ACT_AGARI"]).any()  # our pass became the ron token
    # the corrupted pairing the review feared cannot happen: for every row of every seat the target is the executed action
    for seat in range(4):
        o = tokenize_record(rec, seat, "player")
        assert (o["dec_target"].astype(int) == o["beh_action"]).all()


# ---------------------------------------------------------------------------- weights swapped with games in flight
def test_set_weights_inside_iter_games_keeps_games_intact(round_export):
    import copy
    learner = make_learner(round_export, seed=8, batch_size=16, kv_cache=True)
    old_model = copy.deepcopy(learner.model)
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=6, seed=31,
                            mixture={"learner": 0.6, "random": 0.4}, start_sampler=StartSampler(0.5, CTX))
    recs, swapped = [], False
    for rec in runner.iter_games(n_games=10):
        recs.append(rec)
        if not swapped:  # other games are in flight (6 slots, 10 games): they will cross the swap
            torch.manual_seed(1)
            sd = {k: v + 0.05 * torch.randn_like(v) if v.is_floating_point() else v
                  for k, v in learner.model.state_dict().items()}
            learner.set_weights(sd, 1)
            swapped = True
    assert len(recs) == 10
    versions = [set(int(v) for v in r.beh["version"] if v >= 0) for r in recs]
    assert any(v == {0, 1} for v in versions)  # games that played on across the swap
    for r in recs:
        for seat in r.learner_seats:
            tokenize_record(r, seat, "player")  # token history intact: decisions == recorded rows
    new = logprob_mismatch(learner.model, recs, only_version=1)   # KV-cached decisions after the swap, new weights
    old = logprob_mismatch(old_model, recs, only_version=0)
    assert new["n_rows"] > 100 and old["n_rows"] > 50
    assert new["max_abs_joint"] < 1e-4 and old["max_abs_joint"] < 1e-4
    # the weights really differ: the old model does not explain the new rows
    assert logprob_mismatch(old_model, recs, only_version=1)["max_abs_joint"] > 1e-3


# ------------------------------------------------------------------------------------- pools of slots taking turns
def test_lanes_play_the_same_games(round_export):
    """A game depends on its job only, not on the pool it is played in (near-zero temperature: the samples of the learner
    do not depend on the order of its draws)."""
    def run(lanes):
        learner = make_learner(round_export, seed=5, temperature=1e-5, batch_size=32, kv_cache=True)
        snap = ModelAgent(round_export, device="cpu", amp=None, batch_size=32, kv_cache=True)
        runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"snapshot": snap}, slots=5, seed=17,
                                mixture={"learner": 0.5, "snapshot": 0.5}, start_sampler=StartSampler(0.0, CTX), lanes=lanes)
        recs = runner.run(n_games=9)
        return runner.summary(), sorted(recs, key=lambda r: r.meta["game_id"])

    (s1, one), (s3, three) = run(1), run(3)
    assert len(one) == len(three) == 9
    for a, b in zip(one, three, strict=True):
        assert a.meta == b.meta
        for tab in ("ev", "ky", "oc", "dec"):
            x, y = getattr(a, tab), getattr(b, tab)
            assert all(np.array_equal(x[k], y[k]) for k in x), tab
        assert np.array_equal(a.beh["version"], b.beh["version"])
    for k in ("decisions", "learner_rows", "learner_forced_rows", "agent_decisions", "seat_names", "learner_rank_counts"):
        assert s1[k] == s3[k], k


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                                         reason="needs CUDA"))])
def test_set_weights_while_another_lane_is_submitted(round_export, device):
    """Decisions already submitted when the weights change are computed with, and stamped as, the old weights."""
    import copy
    learner = make_learner(round_export, seed=8, batch_size=16, kv_cache=True, device=device)
    old_model = copy.deepcopy(learner.model)
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, slots=6, seed=31,
                            start_sampler=StartSampler(0.5, CTX), lanes=2)
    recs, crossed = [], False
    for rec in runner.iter_games(n_games=9):
        recs.append(rec)
        if not crossed and any(a._begun is not None and a._begun[2] is not None for a in (learner, learner.lane(1))):
            crossed = True
            torch.manual_seed(1)
            learner.set_weights({k: v + 0.05 * torch.randn_like(v) if v.is_floating_point() else v
                                 for k, v in learner.model.state_dict().items()}, 1)
            assert learner.lane(1).version == 1
    assert crossed and len(recs) == 9
    new = logprob_mismatch(learner.model.cpu(), recs, only_version=1)
    old = logprob_mismatch(old_model.cpu(), recs, only_version=0)
    assert new["n_rows"] > 100 and old["n_rows"] > 50
    assert new["max_abs_joint"] < 1e-3 and old["max_abs_joint"] < 1e-3


def test_lanes_need_agents_that_can_play_in_them(round_export):
    learner = make_learner(round_export, kv_cache=True)
    with pytest.raises(ValueError, match="cannot play in lanes"):
        SelfPlayRunner(default_env_factory(threads=1), learner, {"random": PollRandomAgent(5)}, slots=4, lanes=2)


# ------------------------------------------------------------------------------------------------------------ bf16
def test_learner_samples_and_scores_the_same_fp32_logits_under_bf16(round_export):
    learner = make_learner(round_export, seed=2, amp="bf16", batch_size=16)
    seen, dtypes = [], set()
    orig = learner._pick_actions

    def spy(out, batch):
        acts = orig(out, batch)
        rows = batch["dec_row"]
        rows = rows.numpy() if isinstance(rows, torch.Tensor) else rows
        dtypes.update(out[k].dtype for k in ("turn_action", "discard", "response", "kan_select", "discard_copy"))  # what the sampler / scorer is given
        seen.append((learner._beh["logp_heads"][rows].copy(), out, batch, acts))
        return acts

    learner._pick_actions = spy
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=3,
                            mixture={"learner": 0.5, "random": 0.5})
    recs = runner.run(n_games=3)
    assert dtypes == {torch.float32}
    # behaviour log-probs are those of the logits that were sampled from
    recorded, out, batch, acts = seen[0]
    lp, used, ent = head_logprobs(out, batch["dec_mask"].numpy(), batch["dec_kan_select"].numpy(), acts, 1.0)
    assert np.array_equal(recorded, lp.numpy())
    res = logprob_mismatch(learner.model, recs, amp="bf16")
    assert res["n_rows"] > 50 and res["max_abs_joint"] < 0.1  # bf16 vs bf16 forward: small, not zero


# ---------------------------------------------------------------------- mixed opponents (learner + snapshot + random)
def test_mismatch_with_snapshot_and_random_opponents(round_export):
    from mjtrain_model_s.checkpoint import ModelAgent
    learner = make_learner(round_export, seed=4, batch_size=16, kv_cache=True)
    snap = ModelAgent(round_export, device="cpu", amp=None, greedy=False, temperature=1.0, seed=9, batch_size=16,
                      kv_cache=True, name="snapshot")
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"snapshot": snap, "random": PollRandomAgent(6)},
                            slots=8, seed=41, mixture={"learner": 0.5, "snapshot": 0.3, "random": 0.2},
                            start_sampler=StartSampler(0.5, CTX))
    recs = runner.run(n_games=16)
    names = {n for r in recs for n in r.meta["seat_names"]}
    assert names == {"learner", "snapshot", "random"}
    res = logprob_mismatch(learner.model, recs)
    assert res["n_rows"] > 400 and res["max_abs_joint"] < 1e-4
    for r in recs:
        for seat in range(4):
            tokenize_record(r, seat, "player")


# ---------------------------------------------------------------------------------------- vectorised recorder
def _same_records(a, b):
    assert a.meta == b.meta
    for tab in ("ev", "ky", "oc", "dec", "beh"):
        x, y = getattr(a, tab), getattr(b, tab)
        assert x.keys() == y.keys()
        for k in x:
            assert x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"), (tab, k)


def test_vectorised_recorder_equals_game_builder(round_export):
    """``SlotLog`` (per-poll numpy) and ``GameBuilder`` (per-row Python) produce identical records: random tables with
    kan-select rows, preempted windows, mid-game starts, and a learner whose rows carry behaviour log-probs."""
    def run(vector):
        learner = make_learner(round_export, seed=5, batch_size=32, kv_cache=True)
        runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=8, seed=13,
                                mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX),
                                vector_records=vector)
        return runner, runner.run(n_games=16)

    (r0, ref), (r1, vec) = run(False), run(True)
    assert len(ref) == len(vec) == 16 and r0.stats["preempted"] > 0
    for a, b in zip(sorted(ref, key=lambda r: r.meta["game_id"]), sorted(vec, key=lambda r: r.meta["game_id"]), strict=True):
        _same_records(a, b)
    assert r0.stats["preempted"] == r1.stats["preempted"] and r0.stats["aborted"] == r1.stats["aborted"]


def test_vectorised_recorder_matches_on_random_tables_with_sanchahou_and_kan_select():
    def run(vector):
        runner = SelfPlayRunner(default_env_factory(threads=2), RandomLearner(7), slots=16, seed=5,
                                start_sampler=StartSampler(0.5, CTX), vector_records=vector)
        return runner.run(n_games=40)

    ref, vec = run(False), run(True)
    assert sum(int(r.dec["kan_select"].sum()) for r in vec) > 0
    for a, b in zip(sorted(ref, key=lambda r: r.meta["game_id"]), sorted(vec, key=lambda r: r.meta["game_id"]), strict=True):
        _same_records(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("amp", ["bf16", "fp16"])
@pytest.mark.parametrize("graphs", ["cuda", None])
def test_logprob_mismatch_in_half_precision_on_gpu_is_rounding_noise(round_export, graphs, amp):
    """CUDA-graph (or variable-shape) bf16 / fp16 sampling vs a teacher-forced forward in the same dtype: cached
    incremental attention and the full forward differ only by rounding."""
    learner = make_learner(round_export, seed=4, batch_size=16, kv_cache=True, device="cuda", amp=amp, graphs=graphs)
    assert learner._shadow is not None
    assert {m.weight.dtype for m in learner._shadow.modules() if isinstance(m, torch.nn.Linear)} == {learner.amp_dtype}
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=21,
                            mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX))
    recs = runner.run(n_games=6)
    res = logprob_mismatch(learner.model, recs, device="cuda", amp=amp)
    print(amp, "gpu mismatch", graphs, res["n_rows"], res["max_abs_joint"], res["mean_abs_joint"] if "mean_abs_joint" in res else "")
    assert res["n_rows"] > 200 and res["n_skipped"] == 0
    assert res["max_abs_joint"] < 0.02


def test_fast_path_pick_is_scored_from_the_logits_it_sampled_under_bf16(round_export):
    """kv_cache=True runs the fast path (variable-shape forward here): the device pick's behaviour log-probs equal the
    teacher scorer ``head_logprobs`` applied to the same fp32 head outputs and the actions it returned."""
    from mjagents_model_s import pick as P
    learner = make_learner(round_export, seed=2, amp="bf16", batch_size=16, kv_cache=True, graphs=None)
    seen, dtypes = [], set()
    orig = learner._pick_round

    def spy(out, batch):
        res = orig(out, batch)
        dtypes.update(out[k].dtype for k in ("turn_action", "discard", "response", "kan_select", "discard_copy"))
        seen.append(({k: v.clone() for k, v in out.items()}, {k: v.clone() for k, v in batch.items() if k.startswith("dec_")}, res.cpu().numpy()))
        return res

    learner._pick_round = spy
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=3,
                            mixture={"learner": 0.5, "random": 0.5})
    runner.run(n_games=2)
    assert dtypes == {torch.float32} and len(seen) > 5
    for out, batch, res in seen[:5]:
        act, lp_heads, used, ent = P.unpack(res, True)
        lp, used2, ent2 = head_logprobs(out, batch["dec_mask"].cpu().numpy(), batch["dec_kan_select"].cpu().numpy(),
                                        act, 1.0)
        assert np.allclose(lp_heads, lp.numpy(), atol=1e-5) and np.array_equal(used, used2.numpy() if hasattr(used2, "numpy") else used2)
        assert np.allclose(ent, ent2.numpy() if hasattr(ent2, "numpy") else ent2, atol=1e-5)


def _record_polls(export, **kw):
    """Per-poll (actions, behaviour arrays) of a learner playing against a random agent."""
    learner = make_learner(export, seed=6, batch_size=16, kv_cache=True, **kw)
    log = []
    orig = learner.act

    def act(poll):
        out = orig(poll)
        b = learner.behaviour
        log.append((out.copy(), {k: np.array(b[k]) for k in ("logp_heads", "used", "entropy", "logp")}))
        return out

    learner.act = act
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=21,
                            mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX))
    return learner, runner.run(n_games=4), log


def _assert_same_polls(a, b, atol):
    assert len(a) == len(b) > 30
    for (x, bx), (y, by) in zip(a, b):
        assert np.array_equal(x, y)
        assert np.array_equal(bx["used"], by["used"])
        for k in ("logp_heads", "entropy", "logp"):
            assert np.allclose(bx[k], by[k], atol=atol), k


def test_static_shape_path_gives_the_variable_path_actions_and_behaviour_arrays(round_export):
    _, _, ref = _record_polls(round_export, graphs=None)
    learner, recs, sta = _record_polls(round_export, graphs="static", graph_rows=3)
    _assert_same_polls(ref, sta, 1e-5)
    assert learner._runner.stats["eager"] > 20
    res = logprob_mismatch(learner.model, recs, device="cpu", amp=None)  # teacher-forced fp32 score of the static path
    assert res["n_rows"] > 100 and res["max_abs_joint"] < 1e-4 and res["max_abs_entropy"] < 1e-4


def test_stage_growth_between_forwards_does_not_leave_stale_graphs(round_export):
    """A tiny staging buffer that has to grow mid-run (generation bump -> captured / cached entries dropped) changes
    nothing in what is chosen or recorded."""
    _, _, ref = _record_polls(round_export, graphs=None)
    from mjagents_model_s.model.stage import HostStage
    learner = make_learner(round_export, seed=6, batch_size=16, kv_cache=True, graphs="static")
    learner._stage = HostStage(learner.device, capacity=4096)
    log, orig = [], learner.act

    def act(poll):
        out = orig(poll)
        b = learner.behaviour
        log.append((out.copy(), {k: np.array(b[k]) for k in ("logp_heads", "used", "entropy", "logp")}))
        return out

    learner.act = act
    SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=21,
                   mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX)).run(n_games=4)
    assert learner._stage.generation > 0
    _assert_same_polls(ref, log, 1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graphs_match_static_and_survive_stage_growth(round_export):
    from mjagents_model_s.model.stage import HostStage
    _, _, sta = _record_polls(round_export, device="cuda", amp="bf16", graphs="static")
    for small in (False, True):
        learner = make_learner(round_export, seed=6, batch_size=16, kv_cache=True, device="cuda", amp="bf16", graphs="cuda")
        if small:
            learner._stage = HostStage(learner.device, capacity=4096)
        log, orig = [], learner.act

        def act(poll, orig=orig, log=log, learner=learner):
            out = orig(poll)
            b = learner.behaviour
            log.append((out.copy(), {k: np.array(b[k]) for k in ("logp_heads", "used", "entropy", "logp")}))
            return out

        learner.act = act
        SelfPlayRunner(default_env_factory(threads=2), learner, {"random": PollRandomAgent(5)}, slots=4, seed=21,
                       mixture={"learner": 0.5, "random": 0.5}, start_sampler=StartSampler(0.5, CTX)).run(n_games=4)
        assert learner._runner.stats["replays"] > 20
        if small:
            assert learner._stage.generation > 0
        _assert_same_polls(sta, log, 1e-3)


def test_non_finite_behaviour_log_probs_raise(round_export):
    """fp16 overflow guard: a poll whose behaviour log-probs are not finite is never recorded."""
    learner = make_learner(round_export, seed=2, batch_size=16)
    orig = learner._store_logp

    def poisoned(rows, logp_heads, used, entropy):
        orig(rows, logp_heads, used, entropy)
        learner._beh["entropy"][rows] = np.nan

    learner._store_logp = poisoned
    runner = SelfPlayRunner(default_env_factory(threads=2), learner, slots=2, seed=3)
    with pytest.raises(FloatingPointError):
        runner.run(n_games=1)


def test_exactly_answered_kans_record_their_tile():
    """An agent that answers a kan by legal-list index gets no kan-select row from the engine; the runner records one, so
    that the game tokenizes and matches the engine's own log."""
    kans = []

    class Kans(PollRandomAgent):
        def act(self, poll):
            out = super().act(poll)
            self.exact = np.full(len(out), -1, np.int32)
            for i in np.flatnonzero(~poll["kan_select"].astype(bool)):
                lo, hi = poll["leg_offsets"][i:i + 2]
                hit = np.flatnonzero(poll["leg_idx"][lo:hi] == 42)
                if len(hit) and out[i] >= 0:
                    out[i], self.exact[i] = 42, hit[-1]
                    kans.append(len(hit))
            return out

    class Learner(PollRandomAgent):
        needs_omniscient = True

        def act(self, poll):
            out, n = super().act(poll), int(poll["n_decisions"])
            z = np.zeros(n, np.float32)
            self.behaviour = {"logp_heads": np.zeros((n, 5), np.float32), "used": np.zeros((n, 5), bool), "logp": z,
                              "entropy": z, "forced": np.zeros(n, bool), "version": np.zeros(n, np.int32)}
            return out

    runner = SelfPlayRunner(default_env_factory(threads=2), Learner(7), {"kans": Kans(3)}, slots=16, seed=5,
                            mixture={"learner": 0.4, "kans": 0.6})
    recs = runner.run(n_games=32)
    assert len(kans) > 20
    for r in recs:
        for seat in range(4):
            tokenize_record(r, seat)          # raises if a kan has no tile choice
