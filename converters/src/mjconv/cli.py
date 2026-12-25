# SPDX-License-Identifier: MIT
"""mjconv: convert mahjong logs between Tenhou mjlog XML, tenhou.net/6 JSON and mjai.

    mjconv xml2tenhou  game.mjlog            > game.json
    mjconv xml2mjai    game.xml.gz  -o game.mjai.json
    mjconv tenhou2mjai game.json
    mjconv mjai2tenhou game.mjai.jsonl      (JSON array or one event per line)
    mjconv xml2mjai    logs/*.mjlog -o out/  (several inputs, or a name that ends in /: -o is a directory)

Inputs may be plain, gzip or bz2 compressed (detected from the content); ``-`` reads stdin.
All directions run in Rust (``mjlog2json``) through one typed Tenhou model, with no JSON hop between steps. mjai has
no yaku / han / fu, so those fields are left empty in the mjai -> tenhou output.
"""
from __future__ import annotations

import argparse
import bz2
import glob
import gzip
import json
import os
import sys
from pathlib import Path

SUFFIX = {"tenhou": ".json", "mjai": ".mjai.json"}


def read_text(path: str) -> str:
    data = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    elif data[:3] == b"BZh":
        data = bz2.decompress(data)
    return data.decode("utf-8")


def parse_mjai(text: str) -> list:
    """Parse mjai events (JSON array or one per line) in Python; the Rust converters do this themselves."""
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def convert(kind: str, text: str, east_only: bool = False) -> str:
    import mjlog2json

    if kind == "mjai2tenhou":
        return mjlog2json.convert_mjai_to_tenhou(text, east_only=True if east_only else None)
    return {"xml2tenhou": mjlog2json.convert_xml_to_tenhou, "xml2mjai": mjlog2json.convert_xml_to_mjai,
            "tenhou2mjai": mjlog2json.convert_tenhou_to_mjai}[kind](text)


def _stem(p: Path) -> str:
    name = p.name
    for ext in (".gz", ".bz2", ".mjlog", ".xml", ".jsonl", ".json", ".mjai"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mjconv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("direction", choices=["xml2tenhou", "xml2mjai", "tenhou2mjai", "mjai2tenhou"])
    ap.add_argument("inputs", nargs="+", help="files, or - for stdin")
    ap.add_argument("-o", "--output", help="output file (one input) or directory (several inputs); default stdout")
    ap.add_argument("--east-only", action="store_true", help="mjai2tenhou: mark the game as east-only (tonpuu)")
    a = ap.parse_args(argv)
    target = a.direction.split("2")[1]
    if os.name == "nt":                      # no shell expands *.mjlog there
        a.inputs = [f for x in a.inputs
                    for f in (sorted(glob.glob(x)) if any(c in x for c in "*?[") and not Path(x).exists() else [x]) or [x]]
    many = len(a.inputs) > 1
    if many and not a.output:
        ap.error("several inputs need -o DIRECTORY")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dests = [None] * len(a.inputs)
    if a.output:
        base = Path(a.output)
        if many or a.output.endswith(("/", "\\")) or base.is_dir():
            base.mkdir(parents=True, exist_ok=True)
            dests = [base / ((_stem(Path(x)) if x != "-" else "stdin") + SUFFIX[target]) for x in a.inputs]
        else:
            dests = [base]
        full = [os.path.normcase(d.resolve()) for d in dests]
        for i, (inp, d) in enumerate(zip(a.inputs, full)):
            if d in full[:i]:
                ap.error(f"{a.inputs[full.index(d)]} and {inp} would both be written to {dests[i]}")
            if d in {os.path.normcase(Path(x).resolve()) for x in a.inputs if x != "-"}:
                ap.error(f"the output {dests[i]} is one of the inputs")
    failed = 0
    for inp, dest in zip(a.inputs, dests):
        try:
            out = convert(a.direction, read_text(inp), a.east_only)
            if dest is None:
                print(out)
            else:
                dest.write_text(out, encoding="utf-8")
        except BaseException as e:  # keep going over a batch (incl. pyo3 PanicException), report at the end
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            failed += 1
            print(f"{inp}: {type(e).__name__}: {e}", file=sys.stderr)
    if failed:
        print(f"{failed} of {len(a.inputs)} inputs failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
