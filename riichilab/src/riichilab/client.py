# SPDX-License-Identifier: MIT
"""RiichiLab (riichi.dev) websocket client that plays any seat bot: ``bot.act(seat, Observation) -> Action``."""
from riichienv import Action, Observation, RiichiEnv
import websockets
import asyncio
import json
import signal
from tqdm import tqdm
from typing import Literal, get_args

Mode = Literal["ranked", "validate"]
URLS: dict[Mode, str] = {
    "ranked": "wss://game.riichi.dev/ws/ranked",
    "validate": "wss://game.riichi.dev/ws/validate",
}


class RiichiLabClient:
    def __init__(self, bot, token: str | None, *, mode: Mode):
        self.bot = bot
        if mode not in get_args(Mode):  # Literal is only checked by the IDE / type checker
            raise ValueError(f"mode must be one of {get_args(Mode)}, got {mode!r}")
        self.headers = {"Authorization": f"Bearer {token}"}
        self.mode: Mode = mode
        self.url = URLS[mode]
        self.in_game = False
        self.stopping = False

    def act(self, seat: int, obs: Observation) -> Action:
        return self.bot.act(seat, obs)

    @staticmethod
    def status(obs: Observation) -> str:
        """One-line game state for the progress bar, e.g. ``E2-1 | 31,200 (2nd)``."""
        wind = "ESWN"[obs.round_wind % 4]
        me = obs.scores[obs.player_id]
        place = 1 + sum(s > me for s in obs.scores)
        return f"{wind}{obs.kyoku_index + 1}-{obs.honba} | {me:,} ({place}{['st', 'nd', 'rd', 'th'][place - 1]})"

    def run_forever(self):
        """Play games back to back. The first Ctrl+C lets the current game finish and then stops; a second one (or a
        Ctrl+C while queueing) quits at once."""

        def on_sigint(signum, frame):
            if self.stopping or not self.in_game:
                raise KeyboardInterrupt
            self.stopping = True
            tqdm.write("Ctrl+C: stopping after this game (press again to quit now)")

        old = signal.signal(signal.SIGINT, on_sigint)
        games = 0
        try:
            while not self.stopping:
                asyncio.run(self.run(label=f"Game {games + 1} ({self.mode})"))
                games += 1
        except KeyboardInterrupt:
            tqdm.write("Quit mid-game" if self.in_game else "Quit")
        finally:
            signal.signal(signal.SIGINT, old)
            self.in_game = self.stopping = False
        print(f"Played {games} game{'s' * (games != 1)}")
        return games

    async def run(self, label="Game"):
        fmt = "{desc} | {n_fmt} actions | {elapsed}"
        with tqdm(desc=f"{label}: queueing", bar_format=fmt, dynamic_ncols=True) as pbar:
            async with websockets.connect(self.url, additional_headers=self.headers) as ws:
                seat, last = None, ""
                while True:
                    msg = json.loads(await ws.recv())
                    if "type" not in msg:
                        tqdm.write(str(msg))
                        continue

                    match msg["type"]:
                        case "start_game":
                            seat = msg.get("id", 0)
                            self.in_game = True
                            pbar.set_description_str(f"{label}: seat {seat}")
                        case "request_action":
                            obs = Observation.deserialize_from_base64(
                                msg["observation"]
                            )
                            last = self.status(obs)
                            stop = " | stopping after this game" if self.stopping else ""
                            pbar.set_description_str(f"{label}: seat {seat} | {last}{stop}", refresh=False)
                            pbar.update(1)

                            action = self.act(seat, obs)

                            try:
                                await ws.send(action.to_mjai())
                            except Exception as e:
                                tqdm.write(f"send failed: {e}")
                        case "end_game":
                            self.in_game = False
                            pbar.set_description_str(f"{label}: done, seat {seat} | {last}")
                            break

    def test_local(self, game_mode=2, seed=42):
        env = RiichiEnv(game_mode=game_mode, seed=seed)

        while not env.done():
            observations = env.get_observations()

            for pid in range(4):
                obs = observations[pid]
                actions = obs.legal_actions()

                if actions:
                    action = self.act(pid, obs)
                    env.step({pid: action})
                    break

        return env.scores(), env.ranks(), env
