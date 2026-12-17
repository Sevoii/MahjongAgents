# SPDX-License-Identifier: MIT
"""Log converters: Tenhou mjlog XML <-> tenhou.net/6 JSON <-> mjai."""
from .cli import convert, parse_mjai, read_text
from .mjai_to_tenhou import convert_mjai_log

__all__ = ["convert", "convert_mjai_log", "parse_mjai", "read_text"]
