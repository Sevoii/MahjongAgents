# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the seeding and wall layout tests."""

import hashlib
import random

from riichienv import ActionType, GameRule, RiichiEnv, SeedMode

# Per-round seeding is opt-in; the tests that use it say so.
PER_ROUND = GameRule(seed_mode=SeedMode.PerRound)

def _by_mjai(actions):
    """Legal actions as (key, action) sorted by what they look like in the log, one per key."""
    from riichienv import convert as cvt

    def key(a):
        tile = cvt.tid_to_mjai(a.tile) if a.tile is not None else ""
        return (int(a.action_type), tile, tuple(sorted(cvt.tid_to_mjai(t) for t in a.consume_tiles)))

    return sorted({key(a): a for a in actions}.items(), key=lambda kv: kv[0])


def make_policy(salt):
    """A policy that depends only on the log so far and the legal actions it sees.

    Two envs in the same state therefore play the same way, however they got there.
    """

    def act(env, obs):
        actions = {}
        for pid, o in obs.items():
            # Tile identities may differ between equal states; order by what the log shows.
            legals = _by_mjai(o.legal_actions())
            rng = random.Random(f"{salt}/{len(env.mjai_log)}/{pid}")
            special = [a for _, a in legals if a.action_type not in (ActionType.DISCARD, ActionType.PASS)]
            if special and rng.random() < 0.6:
                actions[pid] = rng.choice(special)
            else:
                actions[pid] = rng.choice(legals)[1]
        return actions

    return act


def play(env, obs, policy, on_decision=None):
    while not env.done():
        if on_decision:
            on_decision(env, obs)
        obs = env.step(policy(env, obs))
    return env


def perm_digest(w):
    return hashlib.sha256(bytes(w)).hexdigest()


def game_log(seed, salt):
    """The mjai log of a whole game (east round) played from `seed` by the `salt` policy."""
    env = RiichiEnv(game_mode="4p-red-east", seed=0, rule=PER_ROUND)
    obs = env.reset(seed=seed)
    play(env, obs, make_policy(salt))
    return env.mjai_log
