# SPDX-License-Identifier: MIT
"""python -m riichilab BOT [--mode validate|ranked] [--local] [--bot-arg KEY=VALUE ...]

BOT is a seat bot registered under the ``mjagents.seat_bots`` entry point group (``--list``). The API token is read
from ``$<BOT>_TOKEN`` (e.g. ``MODEL_S_TOKEN``), else ``$RIICHILAB_TOKEN``; a ``.env`` file in the working directory is
read too (never committed).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mjagents.registry import SEAT_GROUP, available, load_seat_bot

from .client import URLS, RiichiLabClient


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m riichilab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bot", nargs="?")
    ap.add_argument("--list", action="store_true", help="list installed seat bots and exit")
    ap.add_argument("--mode", choices=sorted(URLS), default="validate")
    ap.add_argument("--local", action="store_true", help="play one local game against itself instead of connecting")
    ap.add_argument("--games", type=int, default=0, help="stop after this many games (0 = until Ctrl+C)")
    ap.add_argument("--bot-arg", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    if a.list or not a.bot:
        for k, v in sorted(available(SEAT_GROUP).items()):
            print(f"{k:20s} {v}")
        return
    cfg = {}
    for kv in a.bot_arg:
        k, _, v = kv.partition("=")
        try:
            v = json.loads(v)
        except ValueError:
            pass
        cfg[k] = v
    bot = load_seat_bot(a.bot, **cfg)
    if a.local:
        local = getattr(__import__(type(bot).__module__, fromlist=["test_local"]), "test_local", None)
        if local is not None:  # bots that need the omniscient log locally ship their own loop
            scores, ranks, _ = local(bot)
        else:
            scores, ranks, _ = RiichiLabClient(bot, None, mode=a.mode).test_local()
        print("scores", scores, "ranks", ranks)
        return
    _load_dotenv()
    token = os.environ.get(f"{a.bot.upper()}_TOKEN") or os.environ.get("RIICHILAB_TOKEN")
    if not token:
        ap.error(f"no token: set {a.bot.upper()}_TOKEN or RIICHILAB_TOKEN (environment or .env)")
    client = RiichiLabClient(bot, token, mode=a.mode)
    if a.games:
        import asyncio
        for g in range(a.games):
            asyncio.run(client.run(label=f"Game {g + 1} ({a.mode})"))
    else:
        client.run_forever()


if __name__ == "__main__":
    main()
