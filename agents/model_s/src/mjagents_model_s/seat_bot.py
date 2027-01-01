# SPDX-License-Identifier: MIT
"""Model S as a seat bot: answers one seat's ``riichienv.Observation`` at a time (RiichiLab, mjai servers).

Per seat, the mjai events of ``obs.new_events()`` go into a ``riichienv_ext.Tokenizer(seat, format="round")``. The
decision is read at the last token of the stream (the same position ``LiveTokenizer`` uses in VecEnv play), the round
slice goes through ``ModelAgent._decide`` (the top move, or sampled with ``temperature=``), and the chosen Mortal-46
action is pushed back into the stream once the next events show that it was played: a call can lose to another seat's
call or ron (VecEnv drops preempted calls the same way), and a server that did not get our answer in time plays a move
of its own.
"""
import json

import numpy as np
import riichienv_ext as X
import torch
from mjagents.cuda import abandon, is_cuda_error
from mjagents.seat import play_local, round_events
from mjagents.stream import TILE_ID, name_kind
from riichienv import Action, ActionType, Observation

from .agent import ModelAgent
from .model import actions as A
from .paths import default_checkpoint

RIICHI, KAN, RON, KYUUSHU, PASS = 37, 42, 43, 44, 45
CALLS = {"chi", "pon", "daiminkan"}


def _is_sanchaho(ev):
    """Abortive draw by triple ron (RiichiEnv spells the reason "sanchaho", others "sanchahou")."""
    return ev["type"] == "ryukyoku" and str(ev.get("reason", "")).lower().startswith("sancha")


class _Seat:
    """Token stream of one seat plus a log of everything pushed into it (to replay for a tentative kan)."""

    def __init__(self, seat):
        self.seat = seat
        self.events = []   # every event it was sent, to start over from after an error
        self.log = []    # ("ev", json) | ("act", (action, mask, kan_select)) | ("ron", opponent seat)
        self.held = []   # answers not yet pushed: [(action, mask, kan_select)]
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

    def _own_turn_played(self, events):
        """Whether the held answer of our own turn is what the first event after it shows."""
        action = self.held[0][0]
        e = next((e for e in events if e["type"] not in ("reach_accepted", "dora")), None)
        if e is None or (e["type"] != "ryukyoku" and e.get("actor") != self.seat):
            return False
        t = e["type"]
        if action < RIICHI:
            return t == "dahai" and TILE_ID[e["pai"]] == action
        if action == KAN:
            tile = e["consumed"][0] if t == "ankan" else e["pai"] if t == "kakan" else None
            return tile is not None and name_kind(tile) == self.held[1][0]
        return t == {RIICHI: "reach", RON: "hora", KYUUSHU: "ryukyoku"}[action]

    def resolve_held(self, events):
        """Push or drop the held answers, given the events that followed them."""
        if not self.held:
            return
        action = self.held[0][0]
        keep = True
        if not self.held[0][1] >> PASS & 1:
            keep = self._own_turn_played(events)
        elif 38 <= action <= KAN or action == RON:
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
    """Model S for one-seat-at-a-time servers (RiichiLab, mjai): ``act(seat, obs) -> riichienv.Action``.

    temperature  None: the top move. A number > 0: sample from softmax(logits / temperature); 1 plays the policy as
                 trained, which is how a model that imitates human players has to play (round-m1-jade).
    seed         of the sampling; None: different in every run."""

    name = "model_s"

    def __init__(self, checkpoint=None, device=None, temperature=None, seed=None):
        checkpoint = default_checkpoint() if checkpoint is None else checkpoint
        self.checkpoint = str(checkpoint)
        self.temperature = None if temperature is None else float(temperature)
        self.gen = torch.Generator()  # the bot's, not the agent's: the draws go on after a switch to the CPU
        self.gen.seed() if seed is None else self.gen.manual_seed(int(seed))
        device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            self.agent = self._load(device)
        except Exception as e:
            self._to_cpu(e, None)
        if not self.agent.round:
            raise ValueError(f"{checkpoint} is not a round-format checkpoint")
        self.seats = {}

    # -- model ---------------------------------------------------------------------------------------------------
    def _load(self, device):
        return ModelAgent(self.checkpoint, device=device, greedy=self.temperature is None,
                          temperature=self.temperature, kv_cache=False,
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
        if self.temperature is not None:
            s["dec_u"] = torch.rand(1, 5, generator=self.gen).numpy()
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
        """Feed one seat's new mjai events (JSON strings or dicts) into its stream. If the stream does not take them, it
        starts over from the current round (it does the same with the next events if that fails too)."""
        events = [json.loads(e) if isinstance(e, str) else e for e in new_events]
        if not events:
            return
        if seat not in self.seats or any(e["type"] == "start_game" for e in events):
            self.seats[seat] = _Seat(seat)
        st = self.seats[seat]
        st.events += events
        try:
            if st.tk is None:
                raise ValueError("no stream")
            st.resolve_held(events)
            for e in events:
                st.push_event(e)
        except ValueError:
            new = self.seats[seat] = _Seat(seat)
            new.events = st.events
            try:
                for e in round_events(st.events):
                    new.push_event(e)
            except ValueError:
                new.tk = None
                raise

    def choose(self, seat, obs):
        st = self.seats[seat]
        actions = obs.legal_actions()
        mask = X.legal_mask(actions)
        if mask == 0:
            return actions[0] if actions else Action(ActionType.Pass)
        if st.tk is None:
            raise RuntimeError(f"seat {seat}: no stream for this round")
        a = self._decide(st.tk, mask)
        pushed = [(a, mask, False)]
        kan_tile = None
        if a == KAN:
            kmask = X.kan_select_mask(actions)
            kan_tile = self._decide(st.tentative(pushed), kmask, kan_select=True)
            pushed.append((kan_tile, kmask, True))
        st.held = pushed

        chosen = X.resolve_action(actions, a, kan_tile=kan_tile)
        if chosen is None:
            raise RuntimeError(f"model action {a} (kan tile {kan_tile}) matches no legal action")
        return chosen


def test_local(bot, game_mode=2, seed=42):
    """One local game, all four seats played by `bot`."""
    def answer(seat, obs, events):
        bot.observe(seat, events)
        return bot.choose(seat, obs)

    return play_local(answer, game_mode, seed)


def test():
    bot = ModelSSeatBot()
    scores, ranks, env = test_local(bot)
    print(scores)
    print(ranks)


if __name__ == "__main__":
    test()
