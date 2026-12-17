# SPDX-License-Identifier: Apache-2.0
"""Hand-built rounds: a layout from named tiles and a policy that follows a script."""

from riichienv import ActionType, RiichiEnv, WallLayout
from riichienv import convert as cvt

HONORS = "ESWNPFC"
RED = {16, 52, 88}


def tile_type(name):
    if name in HONORS:
        return 27 + HONORS.index(name)
    return "mps".index(name[1]) * 9 + int(name[0]) - 1


class Deck:
    """Hands out distinct Tile136 ids by name ("3m", "E"); red fives only when asked ("0m")."""

    def __init__(self):
        self.used = set()

    def take(self, names):
        out = []
        for n in names.split() if isinstance(names, str) else names:
            if n[0] == "0":
                t = {"m": 16, "p": 52, "s": 88}[n[1]]
                assert t not in self.used
            else:
                base = tile_type(n) * 4
                t = next(i for i in range(base, base + 4) if i not in self.used and i not in RED)
            self.used.add(t)
            out.append(t)
        return out

    def rest(self):
        return [t for t in range(136) if t not in self.used]


def make_layout(hands, live_head="", rinshan_head="", dora_head=""):
    """A layout with the given hands (4 strings of 13 tiles, oya first), then the given
    first live draws, rinshan tiles and dora indicators; everything else in ascending order."""
    d = Deck()
    hs = [d.take(h) for h in hands]
    assert all(len(h) == 13 for h in hs)
    live = d.take(live_head)
    rin = d.take(rinshan_head)
    dora = d.take(dora_head)
    free = d.rest()
    live += [free.pop(0) for _ in range(70 - len(live))]
    rin += [free.pop(0) for _ in range(4 - len(rin))]
    dora += [free.pop(0) for _ in range(5 - len(dora))]
    ura = [free.pop(0) for _ in range(5)]
    assert not free
    return WallLayout(hs, live, rin, dora, ura)


def start(layout, rule=None):
    env = RiichiEnv(game_mode=0, seed=1, **({"rule": rule} if rule else {}))
    obs = env.start_round(layout, [25000] * 4, 0, 0)
    return env, obs


def scripted_policy(want):
    """`want(env, pid, legals)` returns an action to take or None to pass / use the default.

    The default is to win nothing, call nothing and discard the drawn tile."""

    def act(env, obs):
        actions = {}
        for pid, o in obs.items():
            legals = o.legal_actions()
            a = want(env, pid, legals)
            if a is None:
                discards = [x for x in legals if x.action_type == ActionType.DISCARD]
                if not discards:
                    continue  # pass a claim window
                drawn = env.drawn_tile
                a = next((x for x in discards if x.tile == drawn), discards[-1])
            actions[pid] = a
        return actions

    return act


def of_type(legals, kind):
    return [a for a in legals if a.action_type == kind]


def mjai(t):
    return cvt.tid_to_mjai(t)
