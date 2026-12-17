# SPDX-License-Identifier: Apache-2.0
"""Games played by a small seeded policy, for tests that need many realistic rounds."""

import random

from riichienv import ActionType, RiichiEnv, calculate_shanten

# Chance to take an optional action when it is offered.
CALL_PROBABILITY = {
    ActionType.PON: 0.3,
    ActionType.CHI: 0.3,
    ActionType.DAIMINKAN: 0.2,
    ActionType.ANKAN: 0.3,
    ActionType.KAKAN: 0.3,
    ActionType.RIICHI: 0.9,
    ActionType.KYUSHU_KYUHAI: 0.3,
}


def shanten_after(hand, tile):
    rest = list(hand)
    rest.remove(tile)
    return calculate_shanten(rest)


def greedy_action(rng, o):
    """Win when possible, call sometimes, otherwise discard towards the fewest shanten."""
    legals = o.legal_actions()
    for a in legals:
        if a.action_type in (ActionType.TSUMO, ActionType.RON):
            return a
    for kind, p in CALL_PROBABILITY.items():
        options = [a for a in legals if a.action_type == kind]
        if options and rng.random() < p:
            return rng.choice(options)
    discards = [a for a in legals if a.action_type == ActionType.DISCARD]
    if discards:
        hand = list(o.hand)
        best = min(shanten_after(hand, a.tile) for a in discards)
        return rng.choice([a for a in discards if shanten_after(hand, a.tile) == best])
    passes = [a for a in legals if a.action_type == ActionType.PASS]
    return passes[0] if passes else rng.choice(legals)


def play_game(seed, game_mode="4p-red-east", policy=greedy_action, on_step=None, **env_kwargs):
    """Play a whole game; returns the finished env. `on_step(env, obs)` runs before each step."""
    env = RiichiEnv(game_mode=game_mode, seed=seed, **env_kwargs)
    obs = env.reset()
    rng = random.Random(seed)
    while not env.done():
        if on_step:
            on_step(env, obs)
        obs = env.step({pid: policy(rng, obs[pid]) for pid in sorted(obs)})
    return env
