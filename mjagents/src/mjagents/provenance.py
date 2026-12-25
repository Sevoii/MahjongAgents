# SPDX-License-Identifier: MIT
"""What exactly played: fingerprints that tell whether two runs may be pooled.

``describe(agent)`` covers the weights file (``agent.weights_path``), the options it was built with (``agent.options``, set by
``load_agent``) and the Python code of its package; ``engine()`` the compiled modules. Both are plain JSON values.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

NATIVE = (".pyd", ".so", ".dylib")
CODE = (".py", ".cu", ".cuh")


@functools.lru_cache(maxsize=256)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def file_sha256(path) -> str:
    s = os.stat(path)
    return _sha256(str(path), s.st_size, s.st_mtime_ns)


def _digest(files) -> str:
    h = hashlib.sha256()
    for name, path in sorted(files):
        h.update(f"{name}\0{file_sha256(path)}\n".encode())
    return h.hexdigest()


def package_sha256(module: str):
    """Hash of the source files of `module`'s top package (None if it has none on disk)."""
    spec = importlib.util.find_spec(module.partition(".")[0]) if module != "__main__" else None
    if spec is None or spec.origin is None:
        return None
    root = Path(spec.origin)
    if not spec.submodule_search_locations:
        return _digest([(root.name, root)])
    root = root.parent
    return _digest([(p.relative_to(root).as_posix(), p) for p in root.rglob("*") if p.suffix in CODE])


def describe(agent) -> dict:
    cls = type(agent)
    path = getattr(agent, "weights_path", None)
    weights = None
    if path is not None:
        path = Path(path)
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else []
        weights = {"file": path.name,
                   "sha256": file_sha256(path) if path.is_file() else _digest([(p.name, p) for p in files])}
    options = {k: v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)
               for k, v in (getattr(agent, "options", None) or {}).items()}
    return {"class": f"{cls.__module__}:{cls.__qualname__}", "options": options, "weights": weights,
            "code": package_sha256(cls.__module__)}


def engine() -> dict:
    """Hashes of the compiled modules of this repository that are loaded: ``{module: sha256}``."""
    ours = ("riichienv", "riichienv_ext", "miai_rs", "epsilon_rs", "pxr_rs")
    return {n: file_sha256(m.__file__) for n, m in sorted(sys.modules.items())
            if n.partition(".")[0] in ours and str(getattr(m, "__file__", None) or "").endswith(NATIVE)}
