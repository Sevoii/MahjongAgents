# SPDX-License-Identifier: MIT
"""The client against a local websocket server: lost connections, refusals and bot errors."""
import asyncio
import json
import threading

import pytest
import riichienv
import websockets
from riichienv import RiichiEnv

import riichilab.client as C
from riichilab import RiichiLabClient
from riichilab.baseline import TsumogiriBot


@pytest.fixture
def play(monkeypatch):
    """play(scripts, bot, games) -> (client result or error, messages received, connections, sleeps). Connection i gets
    ``scripts[i]`` (the last one repeats): "drop" (start a game, then cut), "game", "close", an HTTP status, or an error."""
    env = RiichiEnv(game_mode=2, seed=1)
    pid, obs = next((p, o) for p, o in env.get_observations().items() if o.legal_actions())
    request = {"type": "request_action", "request_id": 7, "observation": obs.serialize_to_base64()}

    def run(scripts, bot=None, games=1):
        got, seen, sleeps, box = [], [], [], {}
        monkeypatch.setattr(C.time, "sleep", sleeps.append)

        def script():
            return scripts[min(len(seen), len(scripts)) - 1]

        def http(connection, _request):
            seen.append(1)
            if isinstance(script(), int):
                return connection.respond(script(), "no")

        async def handler(ws):
            s = script()
            if s == "close":
                return
            if s not in ("drop", "game"):
                return await ws.send(json.dumps({"error": s}))
            await ws.send(json.dumps({"type": "start_game", "id": pid}))
            await ws.send(json.dumps(request))
            got.append(json.loads(await ws.recv()))
            if s == "drop":
                return ws.transport.abort()
            await ws.send(json.dumps({"type": "action_ack", "request_id": 7, "status": "accepted"}))
            await ws.send(json.dumps({"type": "end_game", "scores": [25000] * 4}))
            await ws.wait_closed()

        ready = threading.Event()

        async def serve():
            box["stop"], box["loop"] = asyncio.Event(), asyncio.get_running_loop()
            async with websockets.serve(handler, "127.0.0.1", 0, process_request=http) as server:
                box["port"] = server.sockets[0].getsockname()[1]
                ready.set()
                await box["stop"].wait()

        t = threading.Thread(target=lambda: asyncio.run(serve()))
        t.start()
        assert ready.wait(10)
        client = RiichiLabClient(bot or TsumogiriBot(), "test", mode="validate")
        client.url = f"ws://127.0.0.1:{box['port']}"
        try:
            result = client.run_forever(games)
        except C.RiichiLabError as e:
            result = e
        finally:
            box["loop"].call_soon_threadsafe(box["stop"].set)
            t.join(10)
        return result, got, len(seen), sleeps

    return run


def test_game_echoes_request_id(play):
    result, got, connections, sleeps = play(["game"], games=2)
    assert (result, connections, sleeps) == (2, 2, [])
    assert [m["request_id"] for m in got] == [7, 7] and got[0]["type"] == "dahai"


def test_reconnects_after_a_drop_and_a_server_error(play):
    result, _, connections, sleeps = play(["drop", 503, "close", "game"])
    assert (result, connections, sleeps) == (1, 4, [5, 30, 120])


def test_gives_up_after_three_reconnects(play):
    result, _, connections, _ = play([502])
    assert isinstance(result, C.RiichiLabError) and "3 reconnects" in str(result) and connections == 4


def test_a_finished_game_resets_the_count(play):
    result, _, connections, sleeps = play(["drop", "drop", "game", "drop", "drop", "game"], games=2)
    assert (result, connections, sleeps) == (2, 6, [5, 30, 5, 30])


@pytest.mark.parametrize("script", [401, "Token verification failed: Bot is inactive"])
def test_refused_token_is_not_retried(play, script):
    result, _, connections, _ = play([script])
    assert isinstance(result, C.RiichiLabError) and "refused" in str(result) and connections == 1


def test_waits_while_the_dropped_game_goes_on(play):
    result, _, connections, sleeps = play(["drop"] + ["Bot is already in a game"] * 5 + ["game"])
    assert (result, connections, sleeps) == (1, 7, [5] + [60] * 5)


def test_bot_error_plays_a_default_move(play):
    class Broken:
        def act(self, seat, obs):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    result, got, connections, _ = play(["game"], Broken())
    assert (result, connections) == (1, 1) and got[0]["type"] == "dahai"


@pytest.mark.parametrize("answer", [None, "illegal", "raise"])
def test_unusable_answers_become_the_default_move(play, answer):
    class Bot:
        threads = set()

        def act(self, seat, obs):
            self.threads.add(threading.get_ident())
            if answer == "raise":
                raise RuntimeError("no idea")
            return answer and riichienv.Action(riichienv.ActionType.Ron, tile=0)

    result, got, _, _ = play(["game"], bot=Bot(), games=2)
    assert result == 2 and [m["type"] for m in got] == ["dahai", "dahai"]
    assert len(Bot.threads) == 1 and threading.get_ident() not in Bot.threads     # one thread for all games
