"""The policy's runner: whole ticks of any size on fixed shapes, as CUDA graphs of fixed micro-batches.

    run = load_runner("<weights>", slots=6000, rows=2500)       # FastPolicy on CUDA graphs, buffers for 2500 decisions
    logits = run(x)                                             # (M, 121): the new events into the games' states, then
                                                                # the decisions
    staged = run.stage(x, mirror)                               # x's copies on their way (on the engine's thread)
    logits = run(staged)

x: a batch of play.engine's or play.seats' arrays (`batch_tensors`).

Without what the CUDA kernels need (accel.build.available) or with their build failing, load_runner(.., fallback=True)
warns and gives a runner on plain PyTorch (the GPU if there is one, else the CPU); without fallback it raises.  On a
device that is not CUDA (load_runner(.., device="mps")) the runner is on plain PyTorch there.
"""
from __future__ import annotations

import functools
import os
import subprocess
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from mjagents_pxr.accel import ops as native_ops
from mjagents_pxr.accel.build import available, library
from mjagents_pxr.accel.graphs import capture
from mjagents_pxr.accel.ops import Ops
from mjagents_pxr.accel.pinned import Ring
from mjagents_pxr.accel.plan import START, TAILS, packed, plan
from mjagents_pxr.accel.stage import Mirror
from mjagents_pxr.model import cuda_blocks
from mjagents_pxr.model.cuda_blocks import pack_a, pad_tokens, unpack_a
from mjagents_pxr.model.fast import GAME_KEYS, ROW_KEYS, FastPolicy, Kernels, take, tensors
from mjagents_pxr.model.layers import NEG, TILES
from mjagents_pxr.model.policy import Policy
from mjagents_pxr.model.reader import NMAX
from mjagents_pxr.paths import checkpoint

PER_ROW = 8                     # new events, and discards after calls, a batch holds per decision (engine.room_for)
# the most one game brings to a batch: decisions (three seats' reactions to a discard); new events (a whole kyoku's: 74
# draws, 90 discards, 16 calls, 4 kan dora, 8 riichi, its start and end: 197); discards after calls (one seat's 6 chi
# and three seats' 2 pon, 11 kinds each: 132).  A batch of few decisions must still take any one game: its rows
# at least ONE_GAME_ROWS (arena.loop.flight_for, play.engine.room_for), its room for the others room_per.
ONE_GAME_ROWS, ONE_GAME = 3, 256


def room_per(rows: int) -> int:
    """Room for a batch's new events, and for its discards after calls, at most `rows` decisions: PER_ROW per decision,
    and never less than one game's most (ONE_GAME)."""
    return max(PER_ROW * rows, ONE_GAME)

CALIBRATE = (1, 6, 12, 20, 30, 100, 300, 1000)            # the ticks whose decisions set the INT8 products' scales
THREADS_PER_ROW = 4                                       # CPU threads per decision of a plain call (`cpus()` at most)
# torch's threads as the plain runners last set them, and the most they may use (torch's own as set elsewhere)
_threads = {"set": 0, "cap": 0}


def cpus() -> int:
    """The CPUs this process may use: within its affinity and its cgroup's CPU quota (a container's, which torch does
    not see)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            quota, *period = Path(path).read_text().split()
            if not period:                                                       # cgroup v1: the period in its own file
                period = Path(path).with_name("cpu.cfs_period_us").read_text().split()
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(quota) // int(period[0])))
        except (OSError, ValueError, IndexError):
            continue
    return max(1, n)


class Runner:
    """Whole ticks of any size on fixed shapes: the tick's arrays go into static buffers on the GPU, and compiled CUDA
    graphs, one per micro-batch shape (`mb` decisions or `emb` events, the river cut to a multiple of `cells`), read
    their rows by index.

    Buffers grow when a tick is larger than any before (the graphs are then captured again): give the capacities to
    avoid it.

    `run(x)` gives a tick's logits; `run(run.stage(x, mirror))` with the batch's copies started (and its graphs
    planned) on the caller's own thread.  Subclasses queue a staged tick with more graphs around it (`_launch`).
    """

    # what a key's rows are, by its prefix (else game rows for GAME_KEYS, decisions for the rest)
    AXES: tuple[tuple[str, str], ...] = (("e_", "event"), ("t_", "trans"))

    def __init__(
        self,
        f: FastPolicy,
        rows: int = 1536,
        events: int = 4096,
        trans: int = 6144,
        mb: int = 64,
        emb: int = 256,
        cells: int = 8,
        compiled: bool = True,
        inductor: bool = True,
        cuda: bool = False,
        chunk: int = 0,
        copies: int = 3,
        int8: bool = False,
        native: bool = True,
        threads: int = 0,
        sizes: tuple[int, ...] = (),
        event_sizes: tuple[int, ...] = (),
    ) -> None:
        """cuda: the blocks as the hand-written kernels of model.cuda_blocks (the shapes that model.cuda_blocks.check
        accepts; the river is then cut to 16 n - 1 cells); chunk: the decisions that go through the policy's blocks
        together (by default what is best on an RTX 4000 Ada: 34 with blocks of d 256, one full wave of its 48 SMs, 8
        warps each, within its cache; 85 with blocks of d 128); copies: of each decision graph, launched in turn; int8:
        the blocks' products on INT8 (with cuda), scaled by what is seen at the ticks CALIBRATE (several, since the
        first ticks of a match hold only first-turn decisions); native:
        accel.ops' calls (nvcc's build) for `stage` and the ticks of subclasses; without them `stage` only picks x's
        keys and __call__ copies them; compiled: the micro-batches as CUDA graphs (else eager, one call each);
        inductor: the code between the kernels through torch.compile (else eager inside the graphs: nothing to compile
        at the start, the same values within float16's rounding).  Neither compiled nor on the kernels the runner is
        plain PyTorch, eager (`_plain`); threads: on the CPU, torch's threads for its calls (0: by each call's
        decisions, THREADS_PER_ROW each, at most `cpus()` and torch's threads as set elsewhere; torch's default, all the
        cores, costs more than the work of a call of few decisions); sizes: smaller micro-batches beside mb for what is
        left over of a tick (accel.plan; with cuda and compiled, without int8);
        event_sizes: the same beside emb (compiled)."""
        if event_sizes and not (compiled and max(event_sizes) < emb):
            raise ValueError("event_sizes: smaller than emb, as graphs")
        self.event_sizes = tuple(sorted(event_sizes))
        if sizes and not (cuda and compiled and not int8 and max(sizes) < mb):
            raise ValueError("sizes: smaller than mb, on the CUDA kernels as graphs, without INT8")
        self.sizes = tuple(sorted(sizes))
        self.copies, self.int8, self.on_int8, self.ticks, self.peaks = copies, int8, False, 0, {}
        self.native, self.plain = native, not (compiled or cuda)
        self.threads, self.cpus = threads, cpus()
        self.ring = Ring(torch.device(f.dev).type == "cuda")      # the graphs' inputs of __call__
        self.f, self.mb, self.emb, self.cells, self.compiled = f, mb, emb, 16 if cuda else cells, compiled
        self.kernels = Kernels(f, mb, chunk or (34 if f.d == 256 else 85)) if cuda else None
        self.cap = {"row": rows, "game": rows, "event": events, "trans": trans}
        self.buf: dict[str, Tensor] = {}
        self.graphs: dict[tuple, list[torch.cuda.CUDAGraph]] = {}
        self.pool = torch.cuda.graph_pool_handle() if compiled else None
        self.n_graphs = 0
        self.inductor = compiled and inductor
        comp = lambda g: torch.compile(g, dynamic=False) if self.inductor else g                                # noqa: E731
        # a version per river length
        if self.inductor:
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        self._main, self._event = comp(self._main_rows), comp(self._event_rows)
        # the graphs by kind: what they run for a size, their input's shape, and (where a run changes the games' states)
        # the part of it that holds slots
        self.fns: dict[str, Callable[[int], None]] = {
            "event": self._event,
            "start": self._start_rows,
            "tail": self._tail_rows,
        }
        self.shapes: dict[str, tuple[int, ...]] = {"main": (mb,), "event": (2, emb), "start": (2, START), "tail": (1,)}
        self.slots_in: dict[str, int | slice] = {"event": 1, "start": 1}
        for n in self.event_sizes:
            kind = f"event{n}"
            self.fns[kind], self.shapes[kind] = functools.partial(self._small_events, kind), (2, n)
            self.slots_in[kind] = 1
        if cuda:
            self._parts = [
                comp(g) for g in (self._part_embed, self._part_film, self._part_hand, self._part_join, self._part_heads)
            ]
            self._main = self._main_cuda
        self.fns["main"] = self._main
        # the smaller micro-batches: the same code on kernels' buffers of their own
        self.small = {f"main{n}": Kernels(f, n, min(n, self.kernels.main.chunk)) for n in self.sizes}
        for (kind, k), n in zip(self.small.items(), self.sizes):
            self.fns[kind], self.shapes[kind] = functools.partial(self._small_rows, kind, k), (n,)

    @torch.no_grad()
    def warm(self) -> None:
        """Capture every graph now (the buffers must exist: after the first tick)."""
        for N in sorted({self._river(n) for n in range(NMAX + 1)}):
            for kind in ("event", "main", *self.small, *(f"event{n}" for n in self.event_sizes)):
                self.graph(kind, N)
        self.graph("start", 0)
        for T in TAILS:
            self.graph("tail", min(T, self.cap["trans"]))

    @classmethod
    def axis(cls, k: str) -> str:
        """What a key's rows are: decisions, games, events or after-call rows (`AXES`)."""
        return next((a for p, a in cls.AXES if k.startswith(p)), "game" if k in GAME_KEYS else "row")

    def _alloc(self, x: dict) -> None:
        """Buffers for x's keys, and the graphs' inputs and outputs."""
        dev, f = self.f.dev, self.f
        for k in x:
            self.cap[self.axis(k)] = max(self.cap[self.axis(k)], len(x[k]))
        self.buf = {
            k: torch.zeros(self.cap[self.axis(k)], *v.shape[1:], dtype=v.dtype, device=dev) for k, v in x.items()
        }
        self.graphs.clear()
        M = self.cap["row"]
        self.inp = {k: torch.zeros(s, dtype=torch.long, device=dev) for k, s in self.shapes.items()}
        self.i, (self.e, self.sl) = self.inp["main"], self.inp["event"]
        self.lg = torch.zeros(M, 121, device=dev)
        self.o = [
            torch.zeros(M, 113, device=dev),
            torch.zeros(M, TILES, f.d, device=dev, dtype=f.dt),
            torch.zeros(M, f.d, device=dev, dtype=f.dt),
            torch.zeros(M, TILES, device=dev),
        ]

    def _main_rows(self, N: int) -> None:
        for o, v in zip(self.o, self.f.main(take(self.buf, self.i), N)):
            o[self.i] = v

    # the same with the blocks' kernels between compiled parts
    def _part_embed(self, g: int) -> None:
        k, N = self.kernels, min(NMAX, 16 * g - 1)
        cells, kinds, seat, cseat, ckc, tcc = self.f.embed(take(self.buf, self.i), N)
        at = cseat[..., None]
        cells = self.f.layers[0]["film"](self.f.film0(cells, seat, at), seat, at)
        k.put_river(g, cells, kinds, seat, cseat, ckc, tcc)

    def _part_film(self, i: int, g: int) -> None:
        self.kernels.film(i, g)

    def _part_hand(self) -> None:
        k, f = self.kernels, self.f
        x = take(self.buf, self.i)
        ew = f.copies_left(x, k.bridge.cnt[:, 1:])
        t, rows = f.hand_tokens(x, ew)
        k.main.x[:, :3] = pack_a(pad_tokens(t))
        k.rows.copy_(rows)
        self.o[3][self.i] = ew

    def _part_join(self) -> None:
        k = self.kernels
        k.main.x[:, 2] = torch.where(k.river, k.third, k.main.x[:, 2])

    def _part_heads(self) -> None:
        k = self.kernels
        for o, v in zip(self.o, self.f.heads(unpack_a(k.main.x[:, :3])[:, :TILES + 1], k.rows)):
            o[self.i] = v

    def _main_cuda(self, N: int) -> None:
        k, g, (embed, film, hand, join, heads) = self.kernels, self._groups(N), self._parts
        embed(g)
        for i in range(len(self.f.layers)):
            if i:
                film(i, g)
            k.read.layer(i, g)
        k.bridge.run(k.read.z, k.main.x, k.third, self.buf["seat5"], self.i)
        hand()
        k.hand.run(self._rel())
        join()
        k.main.run()
        heads()

    def _small_rows(self, kind: str, k: Kernels, N: int) -> None:
        """_main_cuda on a smaller micro-batch."""
        was = self.kernels, self.i
        self.kernels, self.i = k, self.inp[kind]
        try:
            self._main_cuda(N)
        finally:
            self.kernels, self.i = was

    def calibrate(self, rows: Tensor) -> None:
        """The scales of the INT8 products from these decisions of the tick in the buffers (their events done) and those
        before."""
        f = self.f
        bs = [b for _, part in self._stacks() for e in part for b in (e.values() if isinstance(e, dict) else (e,))]
        for i, b in enumerate(bs):
            b.peaks = self.peaks.setdefault(i, {})
        for i in rows.split(64):
            f.main(take(self.buf, i.to(f.dev)), NMAX)
        for b in bs:
            b.peaks = None
        self._load_kernels()

    @torch.no_grad()
    def refresh(self) -> None:
        """The policy's parameters have changed: their fused and packed copies again, in place (the graphs stay).  The
        games' states go on as they are; the INT8 scales keep what they have seen, and see the next ticks' decisions."""
        f = self.f
        new = FastPolicy(f.m, f.dt, 1)
        names = [k for k in vars(f) if k not in ("m", "rd", "P", "R", "K", "V")]
        pairs = [(a, b) for k in names for a, b in zip(tensors(getattr(f, k)), tensors(getattr(new, k)), strict=True)]
        torch._foreach_copy_([a for a, _ in pairs], [b for _, b in pairs])
        # the null cell's
        f.K[:, :, :, 0], f.V[:, :, :, 0] = new.K[0, :, :, 0], new.V[0, :, :, 0]
        if self.kernels is not None:
            self.kernels.bridge.load(f)
            self._load_kernels()
            self.ticks = 0
            for k in self.small.values():
                k.bridge.load(f)
                for st in (k.hand, k.main, k.read):
                    st.load()

    def _load_kernels(self) -> None:
        """The kernels' weights from f's, with the scales seen so far (none: fp16)."""
        if not self.peaks:
            for st, _ in self._stacks():
                st.load()
            return
        if not self.on_int8:                                     # other kernels: the graphs of those before are void
            torch.cuda.synchronize()
            self.graphs.clear()
            self.on_int8 = True
        # in _stacks' order
        seen = iter([{n: v.clamp(min=1e-3 * float(v.max())) for n, v in p.items()} for p in self.peaks.values()])
        for st, part in self._stacks():
            st.load([{n: next(seen) for n in e} if isinstance(e, dict) else next(seen) for e in part])

    def _stacks(self) -> list[tuple]:
        """The kernels' stacks and their blocks."""
        f, k = self.f, self.kernels
        return [
            (k.hand, [b for b, _, _ in f.hand]),
            (k.main, [b for b, _ in f.blocks]),
            (k.read, [{n: L[n] for n in ("cell", "tok", "mix") if L[n] is not None} for L in f.layers]),
        ]

    def _rel(self) -> Tensor:
        """The micro-batch's relations in the kernels' buffer."""
        torch.index_select(self.buf["hand_rel"], 0, self.i, out=self.kernels.rel)
        return self.kernels.rel

    @staticmethod
    def _groups(N: int) -> int:
        return min(7, (N + 16) // 16)

    def _event_rows(self, N: int) -> None:
        self.f.event(self.buf, self.e, self.sl, N)

    def _small_events(self, kind: str, N: int) -> None:
        self.f.event(self.buf, *self.inp[kind], N)

    def _start_rows(self, _: int) -> None:
        g, slot = self.inp["start"]
        self.f.P[slot] = self.f.rd.start(self.buf["ctx"][g].long()).float()

    def _tail_rows(self, T: int) -> None:
        """Every decision's logits, with at most T after-call rows."""
        b, M = self.buf, self.cap["row"]
        on = torch.arange(T, device=self.f.dev) < self.inp["tail"]
        c = self.f.calls(
            {k: b[k][:T] for k in ("t_row", "t_slot", "t_rows", "t_eff")}
            | {"t_dec": torch.where(on, b["t_dec"][:T], M), "dp_rows": b["dp_rows"]},
            *self.o[1:],
        )
        self.lg.copy_(torch.cat([self.o[0], c], 1).masked_fill(~b["legal"].bool(), NEG))

    def _play(self, kind: str, N: int) -> None:
        """One micro-batch of the kind at river N, its rows already in i or e / sl."""
        if not self.compiled:
            return self.fns[kind](N)
        self.graph(kind, N).replay()

    def graph(self, kind: str, N: int) -> torch.cuda.CUDAGraph:
        """The graph of fns[kind] at size N, captured if it is not there."""
        gs, fn = self.graphs.get((kind, N)), self.fns[kind]
        # compile and warm up (a warm-up that changes the games' states: on the spare slot)
        if gs is None:
            if self.inductor:                                    # (dynamo's settings hold for one thread only)
                torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            own = self.inp[kind][self.slots_in.get(kind, slice(0))]
            # others' threads go on with their copies
            gs = self.graphs[kind, N] = capture(
                lambda: fn(N), fill=[(own, self.f.slots)], copies=self.copies if kind == "main" else 2, pool=self.pool,
                errors="thread_local",
            )
            self.n_graphs += 1
        # launching a graph that still runs would make the host wait: take turns
        gs.append(gs.pop(0))
        return gs[-1]

    def stage(self, x: dict, mirror: Mirror, also: tuple[str, ...] = ()) -> dict:
        """Start x's copies to the GPU on a stream of their own, beside what is being computed, into `mirror` (kept by
        the caller, one per batch in the making; from any thread), and plan its graphs.  Returns what `tick` takes, and
        __call__ in x's place; neither x nor the mirror may be used again until its logits are out: the copies and the
        graphs' inputs are read then.  also: more keys of x to copy (their rows: `axis`)."""
        x = {
            k: v
            for k, v in x.items()
            if k in ROW_KEYS or k in GAME_KEYS or k[:2] in ("e_", "t_") or k == "c_fresh" or k in also
        }
        if not self.native:
            return x
        gpu = mirror.put(x, lambda k: self.cap[self.axis(k)], self.f.dev)
        return {"host": x, "gpu": gpu, "event": mirror.event, "plan": self._plan(x, mirror)}

    def _plan(self, x: dict, mirror: Mirror) -> list[tuple[str, int, Tensor]]:
        """A tick's graphs in their order: the kind, the size and the input (views of one page-locked block)."""
        return packed(self._steps(x), mirror.block)

    def _steps(self, x: dict, only: Tensor | None = None) -> list[tuple[str, int, np.ndarray]]:
        """accel.plan's steps of a batch (its arrays on the host)."""
        keys = ("n_n", "c_slots", "c_fresh", "rb", "t_dec", "e_row", "e_pos", "e_n_b")
        host = {k: x[k].cpu().numpy() for k in keys if k in x}
        return plan(host, self.f.slots, self.emb, self.mb, self._river, self.cap["trans"],
                    None if only is None else only.cpu().numpy(), self.sizes,
                    self.event_sizes)

    @torch.no_grad()
    def _launch(self, staged: dict, steps: Sequence[tuple[str, int, Tensor]], then: Ops | None = None) -> None:
        """Queue a staged batch's work by one native call (compiled, with cuda): its arrays into the buffers, then the
        graphs of steps (kind, size, its input for inp[kind], page-locked and unchanged until it has run), then `then`.
        At a tick of CALIBRATE the INT8 scales are set before the first decisions' graph."""
        x = staged["gpu"]
        if any(k not in self.buf or len(v) > len(self.buf[k]) for k, v in x.items() if k != "c_fresh"):
            torch.cuda.synchronize()
            self._alloc({k: v for k, v in x.items() if k != "c_fresh"})
        self.ticks += 1
        look = self.int8 and self.ticks in CALIBRATE
        ops, stream = Ops(), torch.cuda.current_stream()
        ops.wait(staged["event"])
        for k, v in x.items():
            if k != "c_fresh":
                ops.copy(self.buf[k], v)
        for kind, N, v in steps:
            # the first time before any graph is captured: it brings the INT8 weights
            if look and kind == "main":
                ops.run(stream)
                self.calibrate(torch.randperm(len(x["rb"]))[:1024])
                ops, look = Ops(), False
            ops.copy(self.inp[kind], v)
            ops.launch(self.graph(kind, N))
        ops.v += then.v if then else []
        ops.run(stream)

    def _river(self, n: int) -> int:
        if self.kernels is not None:                             # 16 g - 1 cells, at most the whole river
            return min(NMAX, (n + 16) // 16 * 16 - 1)
        return min(NMAX, max(self.cells, -(-n // self.cells) * self.cells))

    def __call__(self, x: dict, only: Tensor | None = None) -> Tensor:
        """(M, 121) float32 logits on the GPU, illegal actions at NEG: the tick's graphs as `_plan` plans them, run one
        by one (plain PyTorch: `_plain`).  only: the rows wanted (int64, on the host; the others' logits mean nothing,
        the games' states go on all the same)."""
        if self.plain:
            return self._plain(x, only)
        b = self.buf
        staged = None
        if "host" in x:
            staged, ev, x = x["gpu"], x["event"], x["host"]
            ev.wait()
        host = x
        x = {k: v for k, v in x.items() if k in ROW_KEYS or k in GAME_KEYS or k[:2] in ("e_", "t_")}
        if any(k not in b or len(v) > len(b[k]) for k, v in x.items()):
            self._alloc(x)
            b = self.buf
        src = x if staged is None else {k: staged[k] for k in x}
        torch._foreach_copy_([b[k][:len(v)] for k, v in src.items()], list(src.values()), non_blocking=True)
        M = len(x["rb"])
        # the graphs' inputs, planned first and copied from one page-locked block (a copy from pageable memory would
        # make the host wait for the GPU)
        steps = packed(self._steps(host, only), self.ring.take)
        self.ticks += 1
        calibrate = self.int8 and self.ticks in CALIBRATE
        for kind, N, v in steps:
            # before the first decisions' graph; with none wanted, before the after-call rows
            if calibrate and kind in ("main", "tail"):
                self.calibrate(torch.randperm(M)[:1024])
                calibrate = False
            self.inp[kind].view(-1).copy_(v, non_blocking=True)
            self._play(kind, N)
        self.ring.done()
        return self.lg[:M].clone()

    @torch.inference_mode()
    def _plain(self, x: dict, only: Tensor | None) -> Tensor:
        """__call__ on plain PyTorch, eager: `_plan`'s steps, each on its rows as they are (no padding: fixed shapes
        gain nothing here).  A step's rows are a slice of x's arrays where they are in its order already, else indices
        sorted on the device: no index goes from the host to the device (on MPS that copy waits for all the work queued
        before it)."""
        f, dev = self.f, self.f.dev
        if dev.type == "cpu":
            now = torch.get_num_threads()
            if now != _threads["set"]:                           # set elsewhere (or the first call): the most to use
                _threads["cap"] = now
            m = len(x["rb"]) if only is None else len(only)
            n = self.threads or min(self.cpus, _threads["cap"], THREADS_PER_ROW * max(1, m))
            if n != now:
                torch.set_num_threads(n)
            _threads["set"] = n
        b = {k: v.to(dev, non_blocking=True) for k, v in x.items()
             if k in ROW_KEYS or k in GAME_KEYS or k[:2] in ("e_", "t_") or k == "c_fresh"}
        fresh = b["c_fresh"].long()
        for a in range(0, len(fresh), START):
            g = fresh[a:a + START]
            f.P[b["c_slots"][g].long()] = f.rd.start(b["ctx"][g].long()).float()
        if "e_pos" in x and len(x["e_pos"]):
            pos, nb = x["e_pos"].cpu().numpy().astype(np.int64), x["e_n_b"].cpu().numpy()
            if (np.diff(pos) < 0).any():
                raise ValueError("a batch's events must come by their position in the rows' windows (play.engine)")
            cut = [0, *(np.flatnonzero(np.diff(pos)) + 1).tolist(), len(pos)]
            for a, z in zip(cut, cut[1:]):
                for e, N in self._chunks(b["e_n_b"], nb, slice(a, z), np.arange(a, z), self.emb):
                    f.event(b, e, b["c_slots"][b["e_row"][e].long()].long(), N)
        M, T, d = len(b["rb"]), len(b["t_dec"]), f.d
        n = x["n_n"].cpu().numpy()[x["rb"].cpu().numpy()]
        rows = (slice(0, M), np.arange(M)) if only is None else (only.to(dev), only.cpu().numpy())
        steps = list(self._chunks(b["n_n"][b["rb"].long()], n, *rows, self.mb))
        if len(steps) == 1 and isinstance(steps[0][0], slice):                  # all the rows, as they are
            o = f.main(b, steps[0][1])
        else:
            o = [torch.zeros(M, *s, device=dev, dtype=t) for s, t in
                 (((113,), torch.float32), ((TILES, d), f.dt), ((d,), f.dt), ((TILES,), torch.float32))]
            for i, N in steps:
                i = torch.arange(i.start, i.stop, device=dev) if isinstance(i, slice) else i
                for t, v in zip(o, f.main(take(b, i), N)):
                    t[i] = v
        # (no rows after calls: no call is legal)
        c = f.calls(b, *o[1:]) if T else o[0].new_zeros(M, 8)
        return torch.cat([o[0], c], 1).masked_fill(~b["legal"].bool(), NEG)

    def _chunks(self, key: Tensor, host: np.ndarray, rows: slice | Tensor, at: np.ndarray,
                size: int) -> Iterator[tuple[slice | Tensor, int]]:
        """`_plan`'s steps of these rows (a slice, or indices; `at`: on the host): in a stable sort by key (on the
        device; `host`: its copy), `size` at a time, each with its river.  A step's rows are a slice where they are in
        that order already, else indices sorted on the device by unique keys (any sort gives the stable order)."""
        n = host[at]
        if isinstance(rows, slice) and (np.diff(n.astype(np.int64)) >= 0).all():
            part = lambda a: slice(rows.start + a, rows.start + min(a + size, len(n)))                  # noqa: E731
        else:
            i = torch.arange(rows.start, rows.stop, device=key.device) if isinstance(rows, slice) else rows
            i, n = i[torch.argsort(key[i].long() * len(host) + i)], np.sort(n, kind="stable")
            part = lambda a: i[a:a + size]                                                              # noqa: E731
        for a in range(0, len(n), size):
            yield part(a), self._river(int(n[a:a + size].max()))


def load_policy(ref: str | Path, device: str | torch.device = "cuda") -> tuple[Policy, dict]:
    """The policy of a registered model or a checkpoint's file, on the device, and the checkpoint."""
    ck = torch.load(checkpoint(ref), map_location=device, weights_only=False)
    m = Policy(**ck["config"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck


def kernels_missing() -> str | None:
    """Why the runner's CUDA kernels cannot be used here (accel.build.available, or their build or load failing), or
    None."""
    why = available()
    if why is None:
        try:
            for src in (cuda_blocks.SRC, native_ops.SRC):
                library(src)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
            why = f"their build or load failed ({type(e).__name__}: {e})"
    return why


@functools.cache
def _warn_plain(why: str) -> None:
    warnings.warn(f"the CUDA kernels are not used: {why}; the policy runs on plain PyTorch (slower, no INT8)",
                  RuntimeWarning, stacklevel=3)


def load_runner(ref: str | Path, slots: int, rows: int, mb: int = 170, cls: type[Runner] | None = None,
                fallback: bool = False, device: str | torch.device | None = None, **kw) -> Runner:
    """The runner of a registered model or a checkpoint's file, with buffers for batches of `rows` decisions
    (play.engine.room_for), on the CUDA kernels.

    cls: Runner or a subclass; fallback: without the kernels (`kernels_missing`), warn once and give a Runner on plain
    PyTorch (kw's int8 is left out) instead of raising; device: where the policy runs (None: a CUDA GPU if there is
    one, else the CPU); on a device that is not CUDA the runner is on plain PyTorch, without a warning (fallback must be
    given); plain PyTorch takes float16 on CUDA, float32 elsewhere (on Apple's MPS faster than float16); kw: cls's
    arguments (int8, copies, ..).
    """
    dev = torch.device(device) if device is not None else None
    if dev is None or dev.type == "cuda":
        why = kernels_missing()
        if why is None:
            f = FastPolicy(load_policy(ref, dev or "cuda")[0], torch.float16, slots)
            return (cls or Runner)(f, rows=rows, events=room_per(rows), trans=room_per(rows), mb=mb, cuda=True, **kw)
        if not fallback:
            raise RuntimeError(f"the CUDA kernels are needed: {why}")
        _warn_plain(why)
    elif not fallback:
        raise RuntimeError(f"the CUDA kernels are needed: the device is {dev}")
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = FastPolicy(load_policy(ref, dev)[0], torch.float16 if dev.type == "cuda" else torch.float32, slots,
                   fused=dev.type != "cpu")
    kw.pop("int8", None)
    return (cls or Runner)(f, rows=rows, events=room_per(rows), trans=room_per(rows), mb=mb, compiled=False,
                           native=False, **kw)
