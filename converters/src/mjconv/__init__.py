# SPDX-License-Identifier: MIT
"""Log converters: Tenhou mjlog XML <-> tenhou.net/6 JSON <-> mjai."""
import json

from .cli import convert, parse_mjai, read_text

__all__ = ["convert", "convert_mjai_log", "parse_mjai", "read_text"]


def convert_mjai_log(events, east_only=False):
    """Convert a list of mjai event dicts to a tenhou.net/6 log dict (thin wrapper over ``mjlog2json``).

    ``east_only=True`` marks the game as east-only; otherwise the log's own ``start_game.kyoku_first`` decides.
    """
    import mjlog2json

    text = mjlog2json.convert_mjai_to_tenhou(json.dumps(events), east_only=True if east_only else None)
    return json.loads(text)
