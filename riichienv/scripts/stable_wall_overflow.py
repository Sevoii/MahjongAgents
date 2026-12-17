# SPDX-License-Identifier: Apache-2.0
"""How often does the stable wall have to overflow?

Plays single rounds with GameRule.stable_wall under a random and a greedy policy and counts
the rounds in which a seat drew more tiles than its own queue held ("overflow"), the number
of overflow draws, and the rounds that reached the end of the wall at all.

    python scripts/stable_wall_overflow.py [games]
"""

import random
import sys

from riichienv import ActionType, GameRule, RiichiEnv, SeedMode, convert

KANS = {"ankan", "kakan", "daiminkan"}
RULE = GameRule(seed_mode=SeedMode.PerRound, stable_wall=True)
PLAIN = GameRule(seed_mode=SeedMode.PerRound)


def random_policy(rng):
    def act(env, obs):
        return {pid: rng.choice(o.legal_actions()) for pid, o in obs.items()}

    return act


def greedy_policy(rng):
    """Wins when it can, calls whenever it can (kans first), otherwise discards at random."""
    order = [
        ActionType.TSUMO,
        ActionType.RON,
        ActionType.ANKAN,
        ActionType.KAKAN,
        ActionType.DAIMINKAN,
        ActionType.PON,
        ActionType.CHI,
    ]

    def act(env, obs):
        out = {}
        for pid, o in obs.items():
            legals = o.legal_actions()
            pick = next((a for t in order for a in legals if a.action_type == t), None)
            if pick is None:
                ds = [a for a in legals if a.action_type == ActionType.DISCARD] or legals
                pick = rng.choice(ds)
            out[pid] = pick
        return out

    return act


def measure(make_policy, games, seed0, rule=RULE):
    stats = dict(
        games=games,
        with_calls=0,
        exhaustive=0,
        overflow_rounds=0,
        overflow_draws=0,
        kans=0,
        overflow_exhaustive=0,
        draws=0,
        off_nominal=0,
    )
    for g in range(games):
        rng = random.Random(seed0 + g)
        env = RiichiEnv(game_mode=0, seed=0, rule=rule)
        obs = env.reset(seed=seed0 + g)
        layout, oya = env.get_wall_layout(), env.oya
        nominal = [[convert.tid_to_mjai(t) for t in layout.live[(s - oya) % 4 :: 4]] for s in range(4)]
        queue_len = [len(q) for q in nominal]
        seen = [[] for _ in range(4)]
        policy = make_policy(rng)
        while not env.done():
            obs = env.step(policy(env, obs))
        draws = [0] * 4
        after_kan = False
        kans = calls = 0
        exhaustive = False
        for e in env.mjai_log:
            t = e["type"]
            if t == "tsumo":
                if not after_kan:
                    draws[e["actor"]] += 1
                    seen[e["actor"]].append(e["pai"])
                after_kan = False
            elif t == "dahai":
                after_kan = False
            elif t in KANS:
                after_kan = True
                kans += 1
            if t in ("chi", "pon") or t in KANS:
                calls += 1
            if t == "ryukyoku" and e.get("reason") == "exhaustive_draw":
                exhaustive = True
        over = sum(max(0, draws[s] - queue_len[s]) for s in range(4))
        for s in range(4):
            stats["draws"] += len(seen[s])
            stats["off_nominal"] += sum(1 for i, t in enumerate(seen[s]) if i >= len(nominal[s]) or t != nominal[s][i])
        stats["with_calls"] += calls > 0
        stats["exhaustive"] += exhaustive
        stats["kans"] += kans
        stats["overflow_rounds"] += over > 0
        stats["overflow_draws"] += over
        stats["overflow_exhaustive"] += over > 0 and exhaustive
    return stats


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    # off_nominal: draws that differ from what the seat would draw if nobody called (by tile name,
    # so a few equal tiles are not seen).
    for name, mk in (("random", random_policy), ("greedy", greedy_policy)):
        print(name, "stable", measure(mk, n, 10_000))
        print(name, "plain ", measure(mk, n, 10_000, PLAIN))
