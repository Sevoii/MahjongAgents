# SPDX-License-Identifier: GPL-3.0-or-later
"""ctypes runner for libprism_native.so / prism_native.dll (no JNI or PyTorch at runtime)."""
from __future__ import annotations

import collections
import ctypes
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MAX_TRANSITIONS_PER_ROW = 192
MAX_ACTIONS_PER_ROW = 32
ALIGNMENT = 256
# Element byte widths matching prism::Section order (build_prism_pack.py::SECTIONS).
SECTION_ELEM_BYTES = (1, 2, 1, 2, 1, 1, 2, 1, 1, 2, 1, 4, 4, 4, 4)


def _align256(n: int) -> int:
    return (n + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def _max_input_bytes(rows: int, events: int, transitions: int, actions: int, unit_bytes: tuple[int, ...]) -> int:
    counts = (
        rows, rows,
        4 * rows, 4 * rows,
        34 * rows, events, events,
        39 * rows + events,
        transitions, transitions, transitions, transitions,
        actions, actions,
        rows,
    )
    cursor = 0
    for c, ub in zip(counts, unit_bytes):
        cursor = _align256(cursor) + c * ub
    return _align256(cursor)


def _find_lib_path(lib_path: Path | str | None = None) -> Path:
    if lib_path is not None:
        p = Path(lib_path)
    elif os.environ.get("EPSILON_CUDA_LIB"):
        p = Path(os.environ["EPSILON_CUDA_LIB"])
    else:
        name = "prism_native.dll" if platform.system() == "Windows" else "libprism_native.so"
        hits = sorted((ROOT / "native" / "build").rglob(name))
        if not hits:
            raise FileNotFoundError(
                f"{name} not found under {ROOT / 'native' / 'build'} (or set EPSILON_CUDA_LIB). "
                "Build it with: python agents/epsilon_prism/scripts/build_native_cuda.py"
            )
        p = hits[0]
    if not p.is_file():
        raise FileNotFoundError(f"native CUDA library not found: {p}")
    return p


def _resolve_weights_prefix(weights_dir: Path | str | None = None, model_name: str = "epsilon-prism-v760") -> Path:
    if weights_dir is not None:
        return Path(weights_dir) / model_name
    env_prefix = os.environ.get("EPSILON_WEIGHTS")
    if env_prefix:
        return Path(env_prefix)
    return ROOT / "weights" / model_name


def _load_lib(lib_path: Path | str | None) -> ctypes.CDLL:
    path = _find_lib_path(lib_path)
    if platform.system() == "Windows":
        os.add_dll_directory(str(path.parent))
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            bin_dir = Path(cuda_path) / "bin"
            if bin_dir.is_dir():
                os.add_dll_directory(str(bin_dir))
    lib = ctypes.CDLL(str(path))
    lib.prism_declaration_abi.restype = ctypes.c_int32
    lib.prism_declaration_abi.argtypes = []

    lib.prism_device_check.restype = ctypes.c_int32
    lib.prism_device_check.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]

    lib.prism_pinned_alloc.restype = ctypes.c_int32
    lib.prism_pinned_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int32]

    lib.prism_pinned_free.restype = None
    lib.prism_pinned_free.argtypes = [ctypes.c_void_p]

    lib.prism_plan_create.restype = ctypes.c_int32
    lib.prism_plan_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_int32,
    ]

    lib.prism_plan_upload_weights.restype = ctypes.c_int32
    lib.prism_plan_upload_weights.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_char_p, ctypes.c_int32
    ]

    lib.prism_plan_forward_async.restype = ctypes.c_int32
    lib.prism_plan_forward_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]

    lib.prism_plan_sync.restype = ctypes.c_int32
    lib.prism_plan_sync.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]

    lib.prism_plan_sync_argmax.restype = ctypes.c_int32
    lib.prism_plan_sync_argmax.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_int32,
    ]

    lib.prism_plan_destroy.restype = None
    lib.prism_plan_destroy.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    return lib


@dataclass
class _Lane:
    plan: ctypes.c_void_p
    stream: ctypes.c_void_p
    in_buf: ctypes.c_void_p
    in_view: object
    scores_buf: ctypes.c_void_p
    sections: object
    row_first: object
    row_counts: object
    picks: object
    pending_rows: int = 0


class NativeCudaAgent:
    """Pipelined native-CUDA BF16 runner using KoutaChan/Epsilon's inference kernels via a C ABI."""

    def __init__(
        self,
        *,
        device: int = 0,
        max_batch: int = 256,
        lanes: int = 2,
        weights_dir: Path | str | None = None,
        lib_path: Path | str | None = None,
        model_name: str = "epsilon-prism-v760",
    ):
        self.device = int(device)
        if self.device < 0:
            raise ValueError(f"CUDA device index must be >= 0, got {self.device}")
        self.max_batch = int(max_batch)
        if self.max_batch < 1:
            raise ValueError(f"max_batch must be >= 1, got {self.max_batch}")
        self.n_lanes = int(lanes)
        if self.n_lanes < 1:
            raise ValueError(f"lanes must be >= 1, got {self.n_lanes}")

        self.lib = _load_lib(lib_path)
        self.err = ctypes.create_string_buffer(1024)
        self._closed = False
        self.lanes: list[_Lane] = []
        self._check(self.lib.prism_device_check(self.device, self.err, len(self.err)), "prism_device_check")

        prefix = _resolve_weights_prefix(weights_dir, model_name)
        meta_path = Path(f"{prefix}.pack.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        wdir = meta_path.parent
        decl = (wdir / meta["decl_file"]).read_bytes()
        pack = (wdir / meta["pack_file"]).read_bytes()
        self.version = int(meta["version"])
        self.max_events_per_row = int(meta["max_events"])

        sec_widths = meta["section_widths"]
        if len(sec_widths) != len(SECTION_ELEM_BYTES):
            raise RuntimeError(f"unexpected section_widths length {len(sec_widths)} in {meta_path}")
        row_bytes = tuple(int(w) * eb for w, eb in zip(sec_widths, SECTION_ELEM_BYTES))

        abi = self.lib.prism_declaration_abi()
        if abi != int(meta["abi"]):
            raise RuntimeError(f"prism_native ABI {abi} != {meta['abi']} in {meta['decl_file']}")

        cap_rows = self.max_batch
        cap_events = cap_rows * self.max_events_per_row
        cap_trans = cap_rows * MAX_TRANSITIONS_PER_ROW
        cap_actions = cap_rows * MAX_ACTIONS_PER_ROW
        in_cap = _max_input_bytes(cap_rows, cap_events, cap_trans, cap_actions, row_bytes)
        scores_cap = cap_actions * 4
        decl_buf = (ctypes.c_char * len(decl)).from_buffer_copy(decl)
        pack_buf = (ctypes.c_char * len(pack)).from_buffer_copy(pack)

        try:
            for _ in range(self.n_lanes):
                plan = ctypes.c_void_p()
                stream = ctypes.c_void_p()
                in_buf = ctypes.c_void_p()
                scores_buf = ctypes.c_void_p()
                lane = _Lane(
                    plan=plan,
                    stream=stream,
                    in_buf=in_buf,
                    in_view=None,
                    scores_buf=scores_buf,
                    sections=(ctypes.c_size_t * 15)(),
                    row_first=(ctypes.c_int32 * cap_rows)(),
                    row_counts=(ctypes.c_int32 * cap_rows)(),
                    picks=(ctypes.c_int32 * cap_rows)(),
                )
                self.lanes.append(lane)
                self._check(
                    self.lib.prism_plan_create(
                        self.device, decl_buf, len(decl), abi, 0, 0,
                        cap_rows, cap_events, cap_trans, cap_actions,
                        in_cap, len(pack),
                        ctypes.byref(lane.plan), ctypes.byref(lane.stream),
                        self.err, len(self.err),
                    ),
                    "prism_plan_create",
                )
                self._check(self.lib.prism_pinned_alloc(in_cap, ctypes.byref(lane.in_buf), self.err, len(self.err)), "pinned_alloc(in)")
                lane.in_view = (ctypes.c_char * in_cap).from_address(int(lane.in_buf.value))
                self._check(self.lib.prism_pinned_alloc(scores_cap, ctypes.byref(lane.scores_buf), self.err, len(self.err)), "pinned_alloc(scores)")
                self._check(
                    self.lib.prism_plan_upload_weights(lane.plan, pack_buf, len(pack), self.version, self.err, len(self.err)),
                    "prism_plan_upload_weights",
                )
        except Exception:
            self.close()
            raise

        self.timing = {"encode": 0.0, "submit": 0.0, "sync": 0.0, "decisions": 0, "steps": 0}

    def __enter__(self) -> NativeCudaAgent:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{op} failed (rc={rc}): {self.err.value.decode('utf-8', errors='replace')}")

    def _flush_lane(self, lane: _Lane, out_picks: list[int]) -> None:
        n = lane.pending_rows
        if n <= 0:
            return
        t0 = time.perf_counter()
        try:
            self._check(
                self.lib.prism_plan_sync_argmax(
                    lane.stream,
                    lane.scores_buf,
                    lane.row_first,
                    lane.row_counts,
                    n,
                    lane.picks,
                    self.err,
                    len(self.err),
                ),
                "prism_plan_sync_argmax",
            )
            self.timing["sync"] += time.perf_counter() - t0
            out_picks.extend(lane.picks[:n])
        finally:
            lane.pending_rows = 0

    def decide_native(self, native, n_req: int) -> list[int]:
        """Encode requests straight into pinned CUDA buffers and overlap CPU encode with GPU lanes."""
        self.timing["steps"] += 1
        out_picks: list[int] = []
        inflight: collections.deque[_Lane] = collections.deque()
        lane_idx = 0
        step = self.max_batch

        try:
            for i0 in range(0, n_req, step):
                i1 = min(i0 + step, n_req)
                lane = self.lanes[lane_idx]
                lane_idx = (lane_idx + 1) % self.n_lanes
                if lane.pending_rows > 0:
                    self._flush_lane(lane, out_picks)
                    inflight.popleft()

                t0 = time.perf_counter()
                packed = native.encode_packed(i0, i1, lane.in_view)
                self.timing["encode"] += time.perf_counter() - t0
                if packed is None:
                    continue
                rows, events, transitions, actions, nbytes, sections, row_first, row_counts = packed
                self.timing["decisions"] += rows
                for s in range(15):
                    lane.sections[s] = sections[s]
                for r in range(rows):
                    lane.row_first[r] = row_first[r]
                    lane.row_counts[r] = row_counts[r]

                t0 = time.perf_counter()
                self._check(
                    self.lib.prism_plan_forward_async(
                        lane.plan,
                        lane.in_buf,
                        rows,
                        events,
                        transitions,
                        actions,
                        nbytes,
                        lane.sections,
                        lane.scores_buf,
                        self.version,
                        self.err,
                        len(self.err),
                    ),
                    "prism_plan_forward_async",
                )
                self.timing["submit"] += time.perf_counter() - t0
                lane.pending_rows = rows
                inflight.append(lane)

            while inflight:
                self._flush_lane(inflight.popleft(), out_picks)
        except Exception:
            for lane in inflight:
                if lane.stream:
                    self.lib.prism_plan_sync(lane.stream, self.err, len(self.err))
                lane.pending_rows = 0
            raise
        return out_picks

    def eval_packed_scores(self, native, i0: int, i1: int) -> tuple[list[float], list[int], list[int]]:
        """Run one chunk (at most `max_batch` requests) synchronously and return FP32 action scores."""
        if i1 - i0 > self.max_batch:
            raise ValueError(f"chunk {i1 - i0} exceeds max_batch {self.max_batch}")
        lane = self.lanes[0]
        packed = native.encode_packed(i0, i1, lane.in_view)
        if packed is None:
            return [], [], []
        rows, events, transitions, actions, nbytes, sections, row_first, row_counts = packed
        for s in range(15):
            lane.sections[s] = sections[s]
        self._check(
            self.lib.prism_plan_forward_async(
                lane.plan, lane.in_buf, rows, events, transitions, actions, nbytes,
                lane.sections, lane.scores_buf, self.version, self.err, len(self.err),
            ),
            "prism_plan_forward_async",
        )
        self._check(self.lib.prism_plan_sync(lane.stream, self.err, len(self.err)), "prism_plan_sync")
        arr = (ctypes.c_float * actions).from_address(int(lane.scores_buf.value or 0))
        return list(arr), list(row_first), list(row_counts)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        lib = getattr(self, "lib", None)
        if lib is None:
            return
        device = getattr(self, "device", 0)
        for lane in getattr(self, "lanes", []):
            lane.in_view = None
            if lane.plan or lane.stream:
                lib.prism_plan_destroy(device, lane.plan, lane.stream)
                lane.plan = ctypes.c_void_p()
                lane.stream = ctypes.c_void_p()
            if lane.in_buf:
                lib.prism_pinned_free(lane.in_buf)
                lane.in_buf = ctypes.c_void_p()
            if lane.scores_buf:
                lib.prism_pinned_free(lane.scores_buf)
                lane.scores_buf = ctypes.c_void_p()
            lane.pending_rows = 0
        self.lanes.clear()
