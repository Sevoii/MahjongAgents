# SPDX-License-Identifier: Apache-2.0
"""oracle_snapshot: the hidden state of the round, checked against what the round then does."""

import random

import pytest

from riichienv import ActionType, RiichiEnv
from riichienv import convert as cvt

from .play_helpers import greedy_action
from .wall_scenarios import make_layout, of_type, scripted_policy

KAN_TYPES = ("ankan", "kakan", "daiminkan")


def mjai(tiles):
    return [cvt.tid_to_mjai(t) for t in tiles]


def meld_key(m):
    return (int(m.meld_type), tuple(m.tiles), m.opened, m.from_who)


def check_consistent(env, snap):
    """The snapshot agrees with the env and with WP-A's wall views."""
    assert snap.hands == env.hands
    assert [[meld_key(m) for m in ms] for ms in snap.melds] == [[meld_key(m) for m in ms] for ms in env.melds]
    assert snap.discards == env.discards
    assert snap.dora_indicators == env.dora_indicators
    assert snap.scores == env.scores() and snap.honba == env.honba and snap.oya == env.oya
    assert snap.current_player == env.current_player and snap.drawn_tile == env.drawn_tile
    rem = env.get_remaining_wall()
    n = len(snap.live_wall)
    assert snap.live_wall == rem.live[:n]
    assert snap.rinshan == rem.rinshan
    assert snap.unrevealed_dora_indicators == rem.dora_ind
    assert snap.ura_indicators == rem.ura_ind
    kans = 4 - len(snap.rinshan)
    # The layout the round was dealt from says the same in its own terms.
    layout = env.get_wall_layout()
    shown = len(snap.dora_indicators)
    assert snap.dora_indicators == layout.dora_ind[:shown]
    assert snap.unrevealed_dora_indicators == layout.dora_ind[shown:]
    assert snap.ura_indicators == layout.ura_ind
    assert snap.rinshan == layout.rinshan[kans:]
    drawn = 70 - n - kans  # live tiles gone: drawn, or moved to the dead wall by a kan
    assert snap.live_wall == layout.live[drawn : drawn + n]
    # Every tile is in exactly one hidden place.
    hidden = [t for h in snap.hands for t in h] + snap.live_wall + snap.rinshan
    hidden += snap.dora_indicators + snap.unrevealed_dora_indicators + snap.ura_indicators
    assert len(hidden) == len(set(hidden))
    visible = {t for d in snap.discards for t in d} | {t for ms in snap.melds for m in ms for t in m.tiles}
    assert not visible & set(hidden)
    # Only the tiles a kan moved to the dead wall are missing.
    assert len(hidden) + len(visible) + kans == 136


def future(log, start):
    """What the rest of the round does to the wall: draws, rinshan draws, dora reveals, ura markers."""
    live, rinshan, dora, ura, after_kan = [], [], [], [], False
    for e in log[start:]:
        t = e["type"]
        if t == "tsumo":
            (rinshan if after_kan else live).append(e["pai"])
            after_kan = False
        elif t == "dahai":
            after_kan = False
        elif t in KAN_TYPES:
            after_kan = True
        elif t == "dora":
            dora.append(e["dora_marker"])
        elif t == "hora":
            ura.append((e["ura_markers"], len(dora)))
        elif t == "end_kyoku":
            break
    return live, rinshan, dora, ura


@pytest.mark.parametrize("seed", range(40))
def test_snapshots_predict_the_rest_of_the_round(seed):
    env = RiichiEnv(game_mode="4p-red-half", seed=seed)
    obs = env.reset()
    rng = random.Random(seed)
    taken = []
    while not env.done():
        if rng.random() < 0.08:
            snap = env.oracle_snapshot(seat=rng.randrange(4))
            check_consistent(env, snap)
            taken.append((len(env.mjai_log), snap))
        obs = env.step({pid: greedy_action(rng, obs[pid]) for pid in sorted(obs)})
    assert taken
    for start, snap in taken:
        live, rinshan, dora, ura = future(env.mjai_log, start)
        # Whatever is drawn comes out of the snapshot, in order.
        assert live == mjai(snap.live_wall[: len(live)])
        assert rinshan == mjai(snap.rinshan[: len(rinshan)])
        assert dora == mjai(snap.unrevealed_dora_indicators[: len(dora)])
        revealed = len(snap.dora_indicators)
        for markers, n_dora in ura:
            if markers:  # only a winner in riichi turns the ura indicators over
                assert markers == mjai(snap.ura_indicators[: revealed + n_dora])


def test_snapshot_at_the_start_of_a_round_is_the_layout():
    env = RiichiEnv(game_mode="4p-red-east", seed=3)
    env.reset()
    snap = env.oracle_snapshot()
    layout = env.get_wall_layout()
    assert snap.seat is None
    assert snap.live_wall == layout.live[1:]  # the dealer's first draw is in the hand already
    assert snap.rinshan == layout.rinshan
    assert snap.dora_indicators == layout.dora_ind[:1]
    assert snap.unrevealed_dora_indicators == layout.dora_ind[1:]
    assert snap.ura_indicators == layout.ura_ind
    for j in range(4):
        seat = (env.oya + j) % 4
        expect = sorted(layout.haipai[j] + ([layout.live[0]] if seat == env.oya else []))
        assert sorted(snap.hands[seat]) == expect
    assert snap.melds == [[], [], [], []] and snap.discards == [[], [], [], []]
    assert env.oracle_snapshot(seat=2).seat == 2


def test_the_seat_is_checked():
    env = RiichiEnv(game_mode="4p-red-east", seed=3)
    env.reset()
    with pytest.raises(ValueError):
        env.oracle_snapshot(seat=4)


def test_snapshot_does_not_change_the_game():
    a = RiichiEnv(game_mode="4p-red-east", seed=8)
    b = RiichiEnv(game_mode="4p-red-east", seed=8)
    oa, ob = a.reset(), b.reset()
    ra, rb = random.Random(1), random.Random(1)
    while not a.done():
        b.oracle_snapshot()
        oa = a.step({pid: greedy_action(ra, oa[pid]) for pid in sorted(oa)})
        ob = b.step({pid: greedy_action(rb, ob[pid]) for pid in sorted(ob)})
    assert a.mjai_log == b.mjai_log


def test_kans_move_the_dead_wall_in_the_snapshot():
    hands = [
        "1m 1m 1m 1m 2m 2m 2m 2m 3m 3m 3m 3m 4m",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
        "1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s",
    ]
    layout = make_layout(hands, live_head="4m", rinshan_head="4m 4m 9m E", dora_head="5s 6s 7s 8s 9s")
    env = RiichiEnv(game_mode=0, seed=1)
    obs = env.start_round(layout, [25000] * 4, 0, 0)

    def kan(env, pid, legals):
        kans = of_type(legals, ActionType.ANKAN)
        return kans[0] if pid == 0 and kans else None

    policy = scripted_policy(kan)
    seen = {}
    while not env.done():
        snap = env.oracle_snapshot()
        check_consistent(env, snap)
        seen.setdefault(4 - len(snap.rinshan), snap)
        obs = env.step(policy(env, obs))
    assert sorted(seen) == [0, 1, 2, 3, 4]
    for k, snap in seen.items():
        assert snap.rinshan == layout.rinshan[k:]
        assert snap.dora_indicators == layout.dora_ind[: 1 + k]
        # k kans shorten the live wall by k at the far end.
        assert snap.live_wall[0] == layout.live[1] and len(snap.live_wall) == 70 - 1 - k
