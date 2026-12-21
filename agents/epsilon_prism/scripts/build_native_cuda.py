#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the C-ABI CUDA inference library (libprism_native.so / prism_native.dll) and packed weights."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EPSILON_REPO = "https://github.com/KoutaChan/Epsilon.git"
EPSILON_COMMIT = "107d297de7495ccc34b1bea1c05ca1691a89c0bc"


def detect_cuda_arch() -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0].strip()
    return out.replace(".", "")


def _rmtree_writable(path: Path) -> None:
    def _on_error(func, target, _exc_info):
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        func(target)

    shutil.rmtree(path, onerror=_on_error)


def clone_pinned(dest: Path, url: str, commit: str) -> None:
    if (dest / ".git").is_dir():
        cur = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True)
        if cur.returncode == 0 and cur.stdout.strip() == commit:
            print(f"[build_native_cuda] Reusing pinned checkout {dest} @ {commit[:12]}")
            return
        _rmtree_writable(dest)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "init", "-q", str(dest)])
    subprocess.check_call(["git", "-C", str(dest), "remote", "add", "origin", url])
    subprocess.check_call(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit])
    subprocess.check_call(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Epsilon-Prism CUDA shared library and WeightPack.")
    ap.add_argument("--epsilon-dir", type=Path, default=ROOT / "vendor" / "epsilon-cuda-src")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "vendor" / "epsilon-prism-v760")
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    ap.add_argument("--build-dir", type=Path, default=ROOT / "native" / "build")
    ap.add_argument("--arch", default=None, help="CUDA arch digits (e.g. 86, 89, 120); auto-detected if omitted")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 4, 16))
    ap.add_argument("--skip-pack", action="store_true")
    a = ap.parse_args()

    arch = (a.arch or detect_cuda_arch()).replace(".", "")
    print(f"[build_native_cuda] Target CUDA arch: sm_{arch}")
    clone_pinned(a.epsilon_dir, EPSILON_REPO, EPSILON_COMMIT)

    cmake_args = [
        "cmake",
        "-S", str(ROOT / "native"),
        "-B", str(a.build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        f"-DPRISM_EPSILON_DIR={a.epsilon_dir}",
    ]
    # On Windows, keep CMake's default VS generator so PowerShell/CMD builds work without vcvars64.bat.
    if platform.system() != "Windows" and shutil.which("ninja"):
        cmake_args += ["-G", "Ninja"]
    subprocess.check_call(cmake_args)
    subprocess.check_call([
        "cmake", "--build", str(a.build_dir), "--config", "Release", "--parallel", str(a.jobs),
    ])

    lib_name = "prism_native.dll" if platform.system() == "Windows" else "libprism_native.so"
    hits = list(a.build_dir.rglob(lib_name))
    if not hits:
        raise RuntimeError(f"Expected {lib_name} under {a.build_dir}")
    print(f"[build_native_cuda] Built {hits[0]} ({hits[0].stat().st_size} B)")

    if not a.skip_pack:
        subprocess.check_call([
            sys.executable,
            str(ROOT / "scripts" / "build_prism_pack.py"),
            "--model-dir", str(a.model_dir),
            "--out-dir", str(a.weights_dir),
        ])


if __name__ == "__main__":
    main()
