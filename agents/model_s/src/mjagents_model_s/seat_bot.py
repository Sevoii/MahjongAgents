# SPDX-License-Identifier: MIT
"""Model S as a seat bot: answers one seat's ``riichienv.Observation`` at a time (RiichiLab, mjai servers).

Per seat, the mjai events of ``obs.new_events()`` go into a ``riichienv_ext.Tokenizer(seat, format="round")``. The
decision is read at the last token of the stream (the same position ``LiveTokenizer`` uses in VecEnv play), the round
slice goes through ``ModelAgent._decide`` (greedy factored heads), and the chosen Mortal-46 action is pushed back into
the stream. Calls can lose to another seat's call / ron, so response answers are held until the next events show
whether they happened (VecEnv drops preempted calls the same way).
"""
import json

import numpy as np
import riichienv_ext as X
import torch
from mjagents.cuda import abandon, is_cuda_error
from riichienv import Action, ActionType, Observation

from .agent import ModelAgent
from .model import actions as A
from .paths import default_checkpoint

KAN, RON, PASS = 42, 43, 45
CALLS = {"chi", "pon", "daiminkan"}


def _is_sanchaho(ev):
    """Abortive draw by triple ron (RiichiEnv spells the reason "sanchaho", others "sanchahou")."""
    return ev["type"] == "ryukyoku" and str(ev.get("reason", "")).lower().startswith("sancha")


class _Seat:
    """Token stream of one seat plus a log of everything pushed into it (to replay for a tentative kan)."""

    def __init__(self, seat):
        self.seat = seat
        self.log = []    # ("ev", json) | ("act", (action, mask, kan_select)) | ("ron", opponent seat)
        self.held = []   # response answers not yet pushed: [(action, mask, kan_select)]
        self.tk = self._fresh()

    def _fresh(self):
        return X.Tokenizer(seat=self.seat, format="round")

    def push_event(self, ev):
        if _is_sanchaho(ev) and not self._push_opponent_rons():
            return
        self.tk.push_mjai(ev)
        self.log.append(("ev", ev))

    def push_action(self, action, mask, kan_select=False):
        self.tk.push_action(self.seat, int(action), int(mask), kan_select)
        self.log.append(("act", (int(action), int(mask), kan_select)))

    def _push_opponent_rons(self):
        """Prepare the tokenizer for a triple-ron draw; False if it cannot take the ``ryukyoku`` event at all.

        It ignores ``ryukyoku.reason`` and only knows a triple ron from the three ron choices. It cannot see the other
        hands, so tell it that every opponent but the discarder chose ron (our own ron is a held answer). It has no
        triple ron on anything but a discard (chankan): that event is dropped, which loses nothing (no points move and
        the round format has no round-end token).
        """
        last = next(x for kind, x in reversed(self.log) if kind == "ev" and x["type"] != "reach_accepted")
        if last["type"] != "dahai":
            return False
        for s in range(4):
            if s not in (self.seat, last["actor"]):
                self.tk.push_action(s, RON, None, False)
                self.log.append(("ron", s))
        return True

    def tentative(self, held):
        """A copy of the stream with `held` actions pushed (the stream itself is unchanged)."""
        t = self._fresh()
        for kind, x in self.log:
            if kind == "ev":
                t.push_mjai(x)
            elif kind == "ron":
                t.push_action(x, RON, None, False)
            else:
                t.push_action(self.seat, x[0], x[1], x[2])
        for a, m, ks in held:
            t.push_action(self.seat, a, m, ks)
        return t

    def resolve_held(self, events):
        """Push or drop the held response answers, given the events that followed them."""
        if not self.held:
            return
        action = self.held[0][0]
        keep = True
        if 38 <= action <= KAN or action == RON:
            first = next((e for e in events if e["type"] in CALLS | {"hora", "ryukyoku"}), None)
            if action == RON:
                # a triple ron aborts the round without hora events: our ron was still declared
                keep = first is not None and (_is_sanchaho(first) or (
                    first["type"] == "hora" and first.get("actor") == self.seat))
            else:
                keep = first is not None and first["type"] in CALLS and first.get("actor") == self.seat
        if keep:
            for a, m, ks in self.held:
                self.push_action(a, m, ks)
        self.held = []


class ModelSSeatBot:
    """Model S for one-seat-at-a-time servers (RiichiLab, mjai): ``act(seat, obs) -> riichienv.Action``."""

    name = "model_s"

    def __init__(self, checkpoint=None, device=None):
        checkpoint = default_checkpoint() if checkpoint is None else checkpoint
        self.checkpoint = str(checkpoint)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.agent = self._load(device)
        except Exception as e:
            self._to_cpu(e, None)
        if not self.agent.round:
            raise ValueError(f"{checkpoint} is not a round-format checkpoint")
        self.seats = {}

    # -- model ---------------------------------------------------------------------------------------------------
    def _load(self, device):
        return ModelAgent(self.checkpoint, device=device, greedy=True, kv_cache=False,
                          amp="fp16" if device.startswith("cuda") else None)

    def _to_cpu(self, error, agent):
        """Replace the network by one on the CPU if `error` is the GPU's (else raise it). The seats' streams are not on
        the GPU, so the game goes on where it was."""
        if not is_cuda_error(error):
            raise error
        abandon(self.name, error, agent)
        self.agent = self._load("cpu")

    def _decide(self, tk, mask, kan_select=False):
        """Mortal-46 action (or de-red kan tile type) for the decision at the end of `tk`'s stream."""
        if mask & (mask - 1) == 0:  # forced
            return mask.bit_length() - 1
        tok = tk.tokens()
        s = ModelAgent._round_sample(tok, len(tok["kind"]) - 1)
        m = np.array([mask], np.uint64)
        ks = np.array([kan_select])
        leg = A.head_legal(m.astype(np.int64), ks)
        s["dec_mask"] = m
        s["dec_kan_select"] = ks
        s["dec_turn_m"] = leg["turn"].astype(np.int8)
        s["dec_disc_m"] = leg["disc"].astype(np.int64)
        s["dec_resp_m"] = leg["resp"].astype(np.int8)
        try:
            return int(self.agent._decide([s])[0])
        except Exception as e:
            self._to_cpu(e, self.agent)
            return int(self.agent._decide([s])[0])

    # -- seat-bot protocol --------------------------------------------------------------------------------------
    def act(self, seat: int, obs: Observation) -> Action:
        self.observe(seat, obs.new_events())
        return self.choose(seat, obs)

    def observe(self, seat, new_events):
        """Feed one seat's new mjai events (JSON strings) into its stream."""
        events = [json.loads(e) for e in new_events]
        if not events:
            return
        if seat not in self.seats or any(e["type"] == "start_game" for e in events):
            self.seats[seat] = _Seat(seat)
        st = self.seats[seat]
        st.resolve_held(events)
        for e in events:
            st.push_event(e)

    def choose(self, seat, obs):
        st = self.seats[seat]
        actions = obs.legal_actions()
        mask = X.legal_mask(actions)
        if mask == 0:
            return actions[0] if actions else Action(ActionType.Pass)
        response = bool(mask >> PASS & 1)

        a = self._decide(st.tk, mask)
        pushed = [(a, mask, False)]
        kan_tile = None
        if a == KAN:
            kmask = X.kan_select_mask(actions)
            t = st.tentative(pushed) if response else st.tk
            if not response:
                st.push_action(a, mask)
            kan_tile = self._decide(t, kmask, kan_select=True)
            pushed.append((kan_tile, kmask, True))
            if not response:
                st.push_action(kan_tile, kmask, True)
        elif not response:
            st.push_action(a, mask)
        if response:
            st.held = pushed

        chosen = X.resolve_action(actions, a, kan_tile=kan_tile)
        if chosen is None:
            raise RuntimeError(f"model action {a} (kan tile {kan_tile}) matches no legal action")
        return chosen


def _player_view(e, seat):
    """Mask an omniscient mjai event the way the server does for `seat` (others' draws and starting hands)."""
    e = dict(e)
    if e["type"] == "tsumo" and e["actor"] != seat:
        e["pai"] = "?"
    elif e["type"] == "start_kyoku":
        e["tehais"] = [h if s == seat else ["?"] * len(h) for s, h in enumerate(e["tehais"])]
    return json.dumps(e)


def test_local(bot, game_mode=2, seed=42):
    """Local self-play game. RiichiEnv's local ``new_events()`` drops the acting seat's events, so each seat's stream
    is built from the omniscient ``env.mjai_log`` instead (a plain per-seat ``new_events()`` loop does not work for this bot)."""
    from riichienv import RiichiEnv
    env = RiichiEnv(game_mode=game_mode, seed=seed)
    seen = [0] * 4
    while not env.done():
        observations = env.get_observations()
        log = env.mjai_log
        for pid in range(4):
            bot.observe(pid, [_player_view(e, pid) for e in log[seen[pid]:]])
            seen[pid] = len(log)
        for pid in range(4):
            obs = observations.get(pid)
            if obs is not None and obs.legal_actions():
                env.step({pid: bot.choose(pid, obs)})
                break
    return env.scores(), env.ranks(), env


def test():
    bot = ModelSSeatBot()
    scores, ranks, env = test_local(bot)
    print(scores)
    print(ranks)


if __name__ == "__main__":
    test()
