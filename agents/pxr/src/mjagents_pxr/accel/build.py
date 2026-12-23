"""The CUDA kernels' build: compiled with nvcc on the first use, into a cache directory outside the source tree.

    why = available()                                         # None, or why the kernels cannot be used here
    lib = library(CUDA / "blocks.cu")                         # a ctypes.CDLL, built once per sources, nvcc, flags, GPU
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import torch

CUDA = Path(__file__).resolve().parent / "cuda"              # the kernels' sources (package data)


def nvcc() -> str | None:
    """The CUDA compiler: $PXR_NVCC, the PATH's, or the newest under /usr/local/cuda*."""
    found = sorted(map(str, Path("/usr/local").glob("cuda*/bin/nvcc")), reverse=True)
    return os.environ.get("PXR_NVCC") or shutil.which("nvcc") or next(iter(found), None)


def available() -> str | None:
    """Why the kernels cannot be used here, or None: they need a CUDA GPU of compute capability 8.0 or more (mma.sync
    on f16, bf16 and s8) and nvcc."""
    if not torch.cuda.is_available():
        return "no CUDA GPU"
    a, b = torch.cuda.get_device_capability()
    if (a, b) < (8, 0):
        return f"the GPU's compute capability is {a}.{b}, below 8.0"
    if nvcc() is None:
        return "no nvcc (put it on the PATH or set PXR_NVCC)"
    return None


def cache_dir() -> Path:
    """Where the built kernels are kept: $PXR_CACHE, else $XDG_CACHE_HOME/pxr-mahjong/cuda, else
    ~/.cache/pxr-mahjong/cuda."""
    if os.environ.get("PXR_CACHE"):
        return Path(os.environ["PXR_CACHE"]).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser() / "pxr-mahjong" / "cuda"


def exports(src: Path) -> list[str]:
    """The entry points of a kernel source: its `pxr_*` functions defined at the start of a line (`int pxr_x(`, also
    after `extern "C"`)."""
    return sorted(set(re.findall(r'^(?:extern "C" )?int (pxr_\w+)\(', src.read_text(), re.M)))


@functools.cache
def library(src: Path, also: tuple[Path, ...] = ()) -> ctypes.CDLL:
    """The compiled kernels of src (also: the sources it includes), built again when a source, the compiler, its options
    or the GPU's kind is another."""
    cc = nvcc()
    if cc is None:
        raise RuntimeError("no nvcc for the CUDA kernels: set PXR_NVCC")
    a, b = torch.cuda.get_device_capability()
    flags = ["-O3", "-std=c++17", "--use_fast_math", f"-arch=sm_{a}{b}", "-shared"]
    if os.name == "nt":
        # Windows (port's change): a DLL exports only what it is told to; nvcc needs MSVC's cl.exe (vcvars64.bat)
        flags += [f"-Xlinker=/EXPORT:{n}" for n in exports(src)]
    else:
        flags += ["-Xcompiler", "-fPIC"]
    version = subprocess.run([cc, "--version"], check=True, capture_output=True).stdout
    key = hashlib.sha256(
        b"\0".join([" ".join(flags).encode(), version, *(f.read_bytes() for f in (src, *also))])
    ).hexdigest()[:16]
    so = cache_dir() / f"{src.stem}_{key}{'.dll' if os.name == 'nt' else '.so'}"
    if not so.exists():
        # in place only when it is whole: another process may look for it
        part = so.with_suffix(f".{os.getpid()}{so.suffix}")
        so.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([cc, *flags, str(src), "-o", str(part)], check=True)
        os.replace(part, so)
    return ctypes.CDLL(str(so))
