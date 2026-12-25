# SPDX-License-Identifier: MIT
# Ported from pxr-mahjong 1.0.1 (src/pxr_mahjong/paths.py), Copyright (c) 2026 Shintaro Minami, MIT.
"""Paths of the registered weights.

The catalogue ``models.json`` (upstream's) registers the published weights; its "default" is the one an agent takes
when none is given. They live in ``agents/pxr/weights/`` (``PXR_MODELS`` overrides the folder) and are not in git
(CC BY-NC 4.0, see ``weights/README.md``). A registered file that is missing is fetched from its release "url" the
first time it is asked for by name, and every registered file is checked against the catalogue's size and md5.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
from functools import cache
from pathlib import Path

PKG = Path(__file__).resolve().parent
CATALOGUE = PKG / "models.json"
MODELS = Path(os.environ.get("PXR_MODELS") or PKG.parents[1] / "weights").expanduser().resolve()


def default_model() -> str:
    """The name of the weights an agent takes when none is given (the catalogue's "default")."""
    return json.loads(CATALOGUE.read_text())["default"]


def models() -> dict[str, dict]:
    """The registered models: {name: entry (path under MODELS, md5, size, url, ...)}."""
    return {e["name"]: e for e in json.loads(CATALOGUE.read_text())["models"]}


def _hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@cache
def _md5(path: Path, size: int, mtime: float) -> str:
    return _hash(path)


def download(url: str, path: Path, size: int, md5: str) -> None:
    """Fetch url into path through a ``.part`` file of this process, put in place only when its size and md5 are the given ones."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} to {path}", file=sys.stderr)
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    got = (part.stat().st_size, _hash(part))
    if got != (size, md5):
        raise ValueError(f"{url}: got size {got[0]}, md5 {got[1]}; the catalogue: size {size}, md5 {md5} (left in "
                         f"{part})")
    os.replace(part, path)


def model_path(name: str, verify: bool = True) -> Path:
    """The weights file of a registered model, its size and md5 checked if verify; a missing one is downloaded."""
    reg = models()
    if name not in reg:
        raise KeyError(f"no registered model {name!r} (registered: {sorted(reg)})")
    e = reg[name]
    path = MODELS / e["path"]
    if not verify:
        return path
    if not path.exists():
        download(e["url"], path, e["size"], e["md5"])
    st = path.stat()
    got = _md5(path, st.st_size, st.st_mtime)
    if st.st_size != e["size"] or got != e["md5"]:
        raise ValueError(f"{path}: not the registered {name!r} (md5 {got}, size {st.st_size}; the catalogue: "
                         f"md5 {e['md5']}, size {e['size']})")
    return path


def checkpoint(ref: str | Path, verify: bool = True) -> Path:
    """A checkpoint to open: a registered model's name (``model_path``) or a path."""
    if isinstance(ref, str) and "/" not in ref and "\\" not in ref and not ref.endswith((".pt", ".pth")):
        return model_path(ref, verify)
    return Path(ref).expanduser().resolve()
