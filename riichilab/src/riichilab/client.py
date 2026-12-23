# SPDX-License-Identifier: MIT
"""RiichiLab (riichi.dev) websocket client that plays any seat bot: ``bot.act(seat, Observation) -> Action``.

The server does not let a bot back into a game it dropped out of (https://riichi.dev/docs/protocol): it plays default moves
for the rest of that game, which still counts, and refuses the bot's next connection until the game is over. So
``run_forever`` reconnects for the next game, and an error of the bot costs one default move, never the connection.
"""
from riichienv import Action, ActionType, Observation, RiichiEnv
import websockets
import asyncio
import json
import signal
import time
import traceback
from tqdm import tqdm
from typing import Literal, get_args

Mode = Literal["ranked", "validate"]
URLS: dict[Mode, str] = {
    "ranked": "wss://game.riichi.dev/ws/ranked",
    "validate": "wss://game.riichi.dev/ws/validate",
}
MAX_RECONNECTS = 3                  # in a row, without a finished game in between
RECONNECT_DELAYS = (5, 30, 120)     # seconds before each of them
BUSY_DELAY, BUSY_LIMIT = 60, 90     # "already in a game": seconds between tries, and how many


class RiichiLabError(RuntimeError):
    """The client gave up: the server refused the bot, or stayed unreachable."""


class Rejected(Exception):
    """The server answered the connection with an error message."""


# asyncio's and the socket's errors are OSErrors (TimeoutError too)
CONNECTION_ERRORS = (OSError, EOFError, websockets.WebSocketException, Rejected)


def _describe(e: Exception) -> tuple[str, str]:
    """(kind, text) of a connection error; kind: "retry", "busy" (the bot is still in a game) or "fatal"."""
    text, fatal = f"{type(e).__name__}: {e}", False
    if isinstance(e, websockets.InvalidStatus):
        body = (e.response.body or b"").decode(errors="replace").strip()
        text = f"HTTP {e.response.status_code} {body[:300]}".strip()
        fatal = 400 <= e.response.status_code < 500 and e.response.status_code not in (408, 409, 425, 429)
    low = text.lower()
    if "already" in low:
        return "busy", text
    if fatal or "token" in low or "inactive" in low:
        return "fatal", text
    return "retry", text


def default_action(obs: Observation) -> Action:
    """What to play when the bot failed: win, else pass, else discard the drawn tile."""
    legal = obs.legal_actions()
    for t in (ActionType.Tsumo, ActionType.Ron, ActionType.Pass):
        for a in legal:
            if a.action_type == t:
                return a
    discards = [a for a in legal if a.action_type == ActionType.Discard]
    drawn = [a for a in discards if a.tile == obs.drawn_tile]
    return (drawn or discards or legal or [Action(ActionType.Pass)])[0]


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
        """The bot's move; the default one if the bot raises, so that the game goes on."""
        try:
            return self.bot.act(seat, obs)
        except Exception:
            tqdm.write(f"bot failed, playing a default move:\n{traceback.format_exc()}")
            return default_action(obs)

    @staticmethod
    def status(obs: Observation) -> str:
        """One-line game state for the progress bar, e.g. ``E2-1 | 31,200 (2nd)``."""
        wind = "ESWN"[obs.round_wind % 4]
        me = obs.scores[obs.player_id]
        place = 1 + sum(s > me for s in obs.scores)
        return f"{wind}{obs.kyoku_index + 1}-{obs.honba} | {me:,} ({place}{['st', 'nd', 'rd', 'th'][place - 1]})"

    def run_forever(self, max_games: int = 0) -> int:
        """Play games back to back (``max_games``: stop after that many). The first Ctrl+C lets the current game finish and
        then stops; a second one (or a Ctrl+C while queueing) quits at once.

        A lost connection is tried again up to ``MAX_RECONNECTS`` times in a row, then ``RiichiLabError`` is raised; so
        it is at once if the server refuses the token. Waiting for a dropped game to end does not count as a try."""

        def on_sigint(signum, frame):
            if self.stopping or not self.in_game:
                raise KeyboardInterrupt
            self.stopping = True
            tqdm.write("Ctrl+C: stopping after this game (press again to quit now)")

        old = signal.signal(signal.SIGINT, on_sigint)
        games = failures = busy = 0
        try:
            while not self.stopping and not (max_games and games >= max_games):
                try:
                    asyncio.run(self.run(label=f"Game {games + 1} ({self.mode})"))
                    games += 1
                    failures = busy = 0
                    continue
                except CONNECTION_ERRORS as e:
                    kind, text = _describe(e)
                    if self.in_game:
                        kind = "retry"
                        text += " (mid-game: the server plays default moves for the rest of it)"
                    self.in_game = False
                    if kind == "fatal":
                        raise RiichiLabError(f"RiichiLab refused the connection: {text}") from e
                    if self.stopping:
                        tqdm.write(f"Connection lost: {text}")
                        break
                    if kind == "busy":
                        busy += 1
                        if busy > BUSY_LIMIT:
                            raise RiichiLabError(f"the bot is still in another game: {text}") from e
                        tqdm.write(f"Bot still in a game ({text}), trying again in {BUSY_DELAY} s")
                        delay = BUSY_DELAY
                    else:
                        failures += 1
                        if failures > MAX_RECONNECTS:
                            raise RiichiLabError(f"gave up after {MAX_RECONNECTS} reconnects: {text}") from e
                        delay = RECONNECT_DELAYS[failures - 1]
                        tqdm.write(f"Connection lost: {text}\nReconnect {failures}/{MAX_RECONNECTS} in {delay} s")
                time.sleep(delay)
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
                        if "error" in msg and seat is None:
                            raise Rejected(msg["error"])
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

                            reply = json.loads(self.act(seat, obs).to_mjai())
                            if "request_id" in msg:     # a late answer must not be taken for one to the next request
                                reply["request_id"] = msg["request_id"]
                            await ws.send(json.dumps(reply))
                        case "action_ack" if msg.get("status") not in ("accepted", None):
                            tqdm.write(f"server: answer {msg['status']} ({msg})")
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
                    env.step({pid: self.bot.act(pid, obs)})
                    break

        return env.scores(), env.ranks(), env
