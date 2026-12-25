# SPDX-License-Identifier: MIT
"""RiichiLab (riichi.dev) websocket client that plays any seat bot: ``bot.act(seat, Observation) -> Action``.

The server does not let a bot back into a game it dropped out of (https://riichi.dev/docs/protocol): it plays default moves
for the rest of that game, which still counts, and refuses the bot's next connection until the game is over. So
``run_forever`` reconnects for the next game, and an error or an illegal answer of the bot costs one default move, never the
connection. The bot thinks in a thread of its own, so that a slow move does not leave the server's pings unanswered.
"""
from concurrent.futures import ThreadPoolExecutor
from mjagents.seat import default_action, play_local
from riichienv import Action, ActionType, Observation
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


class BadMessage(Exception):
    """The server sent something this client cannot read."""


# asyncio's and the socket's errors are OSErrors (TimeoutError too)
CONNECTION_ERRORS = (OSError, EOFError, websockets.WebSocketException, Rejected, BadMessage)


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


def _same_action(a: Action, b: Action) -> bool:
    if a.action_type != b.action_type:
        return False
    return a.action_type in (ActionType.Tsumo, ActionType.Ron, ActionType.Pass, ActionType.Riichi) or a.to_mjai() == b.to_mjai()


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
        self._thread = None      # one thread for all of the bot's moves: CUDA graphs and cuBLAS handles belong to a thread

    def act(self, seat: int, obs: Observation) -> Action:
        """The bot's move; the default one if the bot raises or answers something illegal, so that the game goes on."""
        try:
            a = self.bot.act(seat, obs)
            legal = obs.legal_actions()
            if legal and not any(_same_action(a, x) for x in legal):
                raise ValueError(f"illegal answer {a}; legal: {[x.to_mjai() for x in legal]}")
            a.to_mjai()
            return a
        except Exception:
            tqdm.write(f"bot failed, playing a default move:\n{traceback.format_exc()}")
            return default_action(obs)

    def _answer(self, seat: int, observation: str) -> tuple[str, dict]:
        """(status line, mjai reply) for a request's observation."""
        try:
            obs = Observation.deserialize_from_base64(observation)
            status = self.status(obs)
        except Exception as e:
            raise BadMessage(f"unreadable observation: {type(e).__name__}: {e}") from e
        return status, json.loads(self.act(seat, obs).to_mjai())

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
        self._thread = ThreadPoolExecutor(1, "bot")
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
            self._thread.shutdown(wait=False, cancel_futures=True)
            self.in_game = self.stopping = False
            print(f"Played {games} game{'s' * (games != 1)}")
        return games

    async def run(self, label="Game"):
        fmt = "{desc} | {n_fmt} actions | {elapsed}"
        with tqdm(desc=f"{label}: queueing", bar_format=fmt, dynamic_ncols=True) as pbar:
            async with websockets.connect(self.url, additional_headers=self.headers) as ws:
                seat, last = None, ""
                while True:
                    text = await ws.recv()
                    try:
                        msg = json.loads(text)
                    except ValueError as e:
                        raise BadMessage(f"not JSON: {text[:200]!r}") from e
                    if not isinstance(msg, dict):
                        raise BadMessage(f"not an object: {text[:200]!r}")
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
                            last, reply = await asyncio.get_running_loop().run_in_executor(
                                self._thread, self._answer, seat, msg.get("observation"))
                            stop = " | stopping after this game" if self.stopping else ""
                            pbar.set_description_str(f"{label}: seat {seat} | {last}{stop}", refresh=False)
                            pbar.update(1)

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
        return play_local(lambda seat, obs, _events: self.bot.act(seat, obs), game_mode, seed)
