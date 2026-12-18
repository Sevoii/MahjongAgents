# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract the decomposition sections (7-16) of Epsilon's hand-shape-v4.bin into epsilon_rs/data/decomposition-v4.bin.

The Rust port gets shanten from riichienv-core and only needs Epsilon's table for the winning-decomposition cursor
(pattern order, wait matrices, feature packets). Output format: u32 magic 'MJLD', u32 version 1, u32 section count 10,
the original sections 7..16 verbatim (u32 id, u32 width, u32 length, big-endian data), then u64 crc32 of everything
before it. Usage: python scripts/extract_decomposition_table.py
"""
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "vendor/epsilon-v760-src/epsilon-common/src/main/resources/calculate/hand-shape-v4.bin"
DST = ROOT / "epsilon_rs/data/decomposition-v4.bin"

data = SRC.read_bytes()
magic, version, sections = struct.unpack_from(">III", data, 0)
assert (magic, version, sections) == (0x4D4A4C54, 4, 16), (magic, version, sections)
assert struct.unpack_from(">Q", data, len(data) - 8)[0] == zlib.crc32(data[:-8]), "source checksum"
pos, out = 12, bytearray(struct.pack(">III", 0x4D4A4C44, 1, 10))
for expected in range(1, 17):
    sid, width, n = struct.unpack_from(">III", data, pos)
    assert sid == expected, (sid, expected)
    end = pos + 12 + width * n
    if sid >= 7:
        out += data[pos:end]
    pos = end
assert pos == len(data) - 8
out += struct.pack(">Q", zlib.crc32(bytes(out)))
DST.parent.mkdir(exist_ok=True)
DST.write_bytes(out)
print(f"wrote {DST} ({len(out)} bytes)")
