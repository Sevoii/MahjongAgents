# SPDX-License-Identifier: GPL-3.0-or-later
"""Client of the encoding service (protocol: docs/agent-service.md).

    svc = EpsilonService()                       # the Rust port in-process (epsilon_rs, `bash epsilon_rs/build_python.sh`)
    svc = EpsilonService(version="v760")         # ... encoding for the older network
    svc = EpsilonService(version="v760", backend="java")    # v760's Java original (java/oracle/EpsilonService.java on the slim
                                                 # jar, `bash java/build_slim.sh`), for parity checks against the port
    svc.open("g1-s0", seat=0)
    (r,) = svc.step([StepItem("g1-s0", events)])
    r.kind                                       # "none" | "forced" | "decision" | "error"
    r.legal                                      # [Legal(code, mjai, followup)] in Epsilon's legal / network-output order
    r.decision                                   # Decision dict (1-row HostBatch) ready for mjagents_epsilon_prism.collate
    svc.close()

Frames (both directions): u32 LE total, then u32 LE jsonLen, json UTF-8, binary payload (the view blocks of the
"decision" results, raw = uncompressed, layout of docs/encoding-format.md with D = 1).  The Rust backend takes the same
request JSON and returns the same reply JSON and payload through a function call (epsilon_rs/src/protocol.rs), without
a process or a pipe.  The default backend is $EPSILON_BACKEND or "rust"; "java" exists only to check the port
against the original (EpsilonPrismPort: scripts/check_service.py --backend java, scripts/check_vecenv.py --java).
"""
import collections
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # agents/epsilon_prism
# The Java original (backend="java", parity checks only) lives in the EpsilonPrismPort verification repository.
JAVA_ROOT = Path(os.environ.get("EPSILON_PORT_DIR", ROOT.parents[2] / "EpsilonPrismPort"))
from .encoded import View  # noqa: E402

from . import tables as T  # noqa: E402
from .batch import Decision  # noqa: E402

PROTOCOL = "epsilon-service-v1"
DEFAULT_JAVA = r"C:\Program Files\Java\jdk-25\bin\java.exe"
BACKENDS = ("java", "rust")


class ServiceError(RuntimeError):
    pass


@dataclass
class Legal:
    code: int            # Action.toIndex()
    mjai: dict           # the reply for choosing this action (RIICHI_DAHAI: the "reach" message)
    followup: dict | None = None   # RIICHI_DAHAI only: the dahai to send after the server echoes the reach


@dataclass
class StepItem:
    stream: str
    events: list         # new mjai events since the last step (this seat's view: others' tiles masked as "?")
    reach_allowed: bool = False   # the server allows a riichi declaration at this decision even with < 1000 points
    possible_actions: list | None = None   # the server's possible actions (mjai); the service reports differences
    assume_reach_accepted: bool = False    # encode a response to a riichi discard as if reach_accepted had arrived


@dataclass
class Reply:
    stream: str
    kind: str                       # none | forced | decision | error
    events: int = 0                 # events this stream has received so far (the next event's index)
    dkind: str | None = None        # EngineDecisionKind of a decision ("TURN", "RESPONSE", "CHANKAN", "POST_CALL_DAHAI")
    legal: list = field(default_factory=list)
    decision: Decision | None = None
    block: bytes | None = None      # the raw view block of a decision
    view: object = None             # step(merged=True): the step's multi-decision View (shared by its decisions) ...
    row: int = -1                   # ... and this decision's row in it
    reach_followup: bool = False    # kind == none: our own reach was just echoed, the pending riichi discard is due
    error: str | None = None
    consumed: int = 0               # events of the item that were applied; the caller must resend events[consumed:]
    repairs: int = 0                # own tedashi flags repaired to tsumogiri on this stream so far
    possible_mismatch: dict | None = None   # {"service_only": [...], "server_only": [...]} vs StepItem.possible_actions


class _HeaderShard:
    """What epsilon_encoded.View needs of a shard: the header-derived tensor list."""

    def __init__(self, header):
        self.header = header
        self.tensors = header["tensors"]
        self.fixed = header["fixed_tokens"]


def check_header(h, version="v760"):
    """The service's hello header against what the network of ``version`` reads (v760: as batch.load_decisions)."""
    if h.get("service") != PROTOCOL:
        raise ServiceError(f"service protocol {h.get('service')} != {PROTOCOL}")
    if h["format"] != "epsilon-encoded-v1":
        raise ServiceError(f"block format {h['format']}")
    if version != "v760":
        from .v4 import INPUT_SCHEMA as schema
    else:
        schema = T.INPUT_SCHEMA
    if h["input_schema"] != schema:
        raise ServiceError(f"service input schema {h['input_schema']} != network input schema {schema}")
    if h["fixed_tokens"] != T.FIXED_TOKENS:
        raise ServiceError("fixed_tokens differ")
    if version != "v760":
        return          # (the widths are the encoder's own, v4.py reads them from there)
    got = [(t["name"], t["axis"], t["dtype"], t["width"]) for t in h["tensors"]]
    want = [(n, t["axis"], t["element"], t["width"]) for n, t in T.TENSORS.items()]
    if got != want:
        raise ServiceError(f"service tensor list differs from tables.json: {got} vs {want}")


def load_rust():
    """The epsilon_rs extension: the local build of epsilon_rs/build_python.sh if there is one, else an installed one.
    (A plain `import epsilon_rs` from the project root finds the crate's source folder as a namespace package.)"""
    import importlib.machinery
    import importlib.util
    mod = sys.modules.get("epsilon_rs")
    if mod is not None and hasattr(mod, "Service"):
        return mod
    for f in sorted((ROOT / "epsilon_rs" / "target" / "python").glob("epsilon_rs.*")):
        if any(f.name.endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES + [".pyd", ".so"]):
            loader = importlib.machinery.ExtensionFileLoader("epsilon_rs", str(f))
            mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("epsilon_rs", f, loader=loader))
            loader.exec_module(mod)
            sys.modules["epsilon_rs"] = mod
            return mod
    sys.modules.pop("epsilon_rs", None)
    try:
        import epsilon_rs
    except ImportError:
        epsilon_rs = None
    if epsilon_rs is None or not hasattr(epsilon_rs, "Service"):
        raise ServiceError("the epsilon_rs extension is not built: `uv sync --extra epsilon-prism` (or `maturin develop -m "
                           "agents/epsilon_prism/epsilon_rs/Cargo.toml`)")
    return epsilon_rs


class EpsilonService:
    """backend "java": one Java process.  `timeout` (seconds, default 120) bounds every reply wait.  Any pipe problem,
    EOF, timeout or error frame raises ServiceError (with the tail of the Java stderr); after that the process is
    unusable: call `restart()` (all streams are lost and must be reopened and replayed from their start_game /
    start_kyoku).  backend "rust": the Rust port in this process (same requests, replies and blocks; no timeout, an
    error reply raises ServiceError and leaves the service usable; `restart()` drops all streams)."""

    def __init__(self, java=None, jar=None, classes=None, jvm_args=("-XX:+UseSerialGC",), timeout=120.0, stderr_lines=400,
                 backend=None, version=None):
        from .model import DEFAULT_VERSION, VERSIONS
        self.version = version or DEFAULT_VERSION
        if self.version not in VERSIONS:
            raise ServiceError(f"unknown Epsilon-Prism version {version!r}: one of {', '.join(VERSIONS)}")
        self.backend = backend or os.environ.get("EPSILON_BACKEND") or "rust"
        if self.backend not in BACKENDS:
            raise ServiceError(f"backend {self.backend!r} is not one of {BACKENDS}")
        if self.backend == "java" and self.version != "v760":
            raise ServiceError('the Java backend encodes for v760 only: pass version="v760"')
        self.timeout = timeout
        self.service_seconds = 0.0    # time the service reports spent inside step (state, legal moves, encoding, blocks)
        self.roundtrip_seconds = 0.0  # wall time of step() calls (service + JSON + pipe)
        self.parse_seconds = 0.0      # Python time decoding blocks into Decision dicts
        self.restarts = 0
        if self.backend == "rust":
            self._rs = load_rust()
            self.proc = None
            self._err = collections.deque(maxlen=stderr_lines)
            self._start()
            return
        self._java = java or os.environ.get("EPSILON_JAVA") or (DEFAULT_JAVA if os.path.exists(DEFAULT_JAVA) else "java")
        self._jar = Path(jar or JAVA_ROOT / "build" / "epsilon-slim.jar")
        self._classes = Path(classes or JAVA_ROOT / "java" / "build")
        if not self._jar.exists() or not (self._classes / "EpsilonService.class").exists():
            raise ServiceError(f"backend 'java' needs an EpsilonPrismPort checkout at {JAVA_ROOT} ($EPSILON_PORT_DIR) with "
                               "`bash java/build_slim.sh` run in it")
        self._jvm_args = tuple(jvm_args)
        self._stderr_lines = stderr_lines
        self._start()

    def _start(self):
        if self.backend == "rust":
            self._svc = self._rs.Service(v4=self.version == "v4.0")
            self._hello()
            return
        self.proc = subprocess.Popen([self._java, *self._jvm_args, "-cp", f"{self._jar}{os.pathsep}{self._classes}", "EpsilonService"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._err = collections.deque(maxlen=self._stderr_lines)   # bounded: only the last lines are kept, nothing on disk
        self._frames = queue.Queue()
        threading.Thread(target=self._drain_err, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_frames, args=(self.proc, self._frames), daemon=True).start()
        self._hello()

    def _hello(self):
        self.header = self._call({"op": "hello"})[0]["header"]
        check_header(self.header, self.version)
        self._shard = _HeaderShard(self.header)

    def restart(self):
        """Kill and start the Java process again (rust: a fresh service).  All open streams are lost."""
        self._kill()
        self.restarts += 1
        self._start()

    # ------------------------------------------------------------------ framing
    def _drain_err(self, proc):
        for line in iter(proc.stderr.readline, b""):
            self._err.append(line.decode("utf-8", "replace").rstrip())

    @staticmethod
    def _read_exact(f, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = f.read(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    def _read_frames(self, proc, q):
        try:
            while True:
                h = self._read_exact(proc.stdout, 4)
                if h is None:
                    break
                total = struct.unpack("<I", h)[0]
                body = self._read_exact(proc.stdout, total) if total < (1 << 27) else None
                if body is None:
                    break
                q.put(body)
        except OSError:
            pass
        q.put(None)   # EOF marker

    def stderr_tail(self, n=2000):
        return "\n".join(self._err)[-n:]

    def _write(self, data):
        view = memoryview(data)
        try:
            while len(view):
                n = self.proc.stdin.write(view)   # raw pipe: may write less than asked
                if not n:
                    raise BrokenPipeError("0 bytes written")
                view = view[n:]
        except (BrokenPipeError, OSError, ValueError) as e:
            raise ServiceError(f"cannot write to the service ({e!r}); stderr: {self.stderr_tail()}") from e

    def _call(self, req):
        j = json.dumps(req, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if self.backend == "rust":
            rj, payload = self._svc.call(j)
            reply = json.loads(rj)
            if not reply.get("ok"):
                raise ServiceError(reply.get("error", "service error"))
            return reply, memoryview(payload)
        self._write(struct.pack("<II", 4 + len(j), len(j)) + j)
        try:
            body = self._frames.get(timeout=self.timeout)
        except queue.Empty:
            self._kill()
            raise ServiceError(f"no reply within {self.timeout}s (process killed; restart() to continue); stderr: {self.stderr_tail()}")
        if body is None:
            raise ServiceError(f"service closed the pipe (exit code {self.proc.poll()}); stderr: {self.stderr_tail()}")
        jl = struct.unpack_from("<I", body, 0)[0]
        reply = json.loads(body[4:4 + jl].decode("utf-8"))
        if not reply.get("ok"):
            raise ServiceError(reply.get("error", "service error"))
        return reply, memoryview(body)[4 + jl:]

    # ------------------------------------------------------------------ API
    def open(self, stream, seat, replay_state=True, repair_tsumogiri=True):
        """replay_state=False reproduces Epsilon's own MjaiRoundState exactly: it forgets that a dora indicator is a red
        five and does not mark the rinshan draw after daiminkan / kakan as "new dora still hidden" (docs/agent-service.md).
        repair_tsumogiri=False disables the repair of provably wrong tedashi flags on the observer's own discards."""
        self._call({"op": "open", "stream": str(stream), "seat": int(seat),
                    **({} if replay_state else {"replay_state": False}),
                    **({} if repair_tsumogiri else {"repair_tsumogiri": False})})

    def close_stream(self, stream):
        self._call({"op": "close", "stream": str(stream)})

    def step(self, items, decode=True, merged=False):
        """One BATCH step: items = [StepItem]; returns one Reply per item, same order.  A stream whose events raise
        is marked broken (kind "error"); the other streams are unaffected.  If an item's events cross a decision window
        with events left over, the window is answered and `Reply.consumed < len(events)`: the rest has NOT been applied
        and must be resent (BatchedAgent does this; `step_all` does it for plain service users).

        merged=True (rust backend): the service returns every decision of the step in one multi-decision block, parsed
        once into a View; each decision Reply gets `view` and `row` instead of `block` / `decision` (``collate_view``
        builds the batch from it)."""
        merged = merged and self.backend == "rust"
        t0 = time.perf_counter()
        req_items = []
        for i in items:
            d = {"stream": str(i.stream), "events": i.events}
            if i.reach_allowed:
                d["reach_allowed"] = True
            if i.possible_actions is not None:
                d["possible_actions"] = i.possible_actions
            if i.assume_reach_accepted:
                d["assume_reach_accepted"] = True
            req_items.append(d)
        reply, payload = self._call({"op": "step", "items": req_items, **({"merged": True} if merged else {})})
        t1 = time.perf_counter()
        self.roundtrip_seconds += t1 - t0
        self.service_seconds += reply.get("service_ns", reply.get("java_ns", 0)) / 1e9
        out = []
        view = View(self._shard, None, payload, raw=True) if merged and len(payload) else None
        for it, r in zip(items, reply["results"]):
            if r["stream"] != str(it.stream):
                raise ServiceError("reply order mismatch")
            if r["kind"] != "error" and "consumed" not in r:   # a resend of events[0:] would loop forever
                raise ServiceError(f"reply without consumed for stream {it.stream}")
            rep = Reply(stream=it.stream, kind=r["kind"], events=r["events"], dkind=r.get("dkind"),
                        legal=[Legal(x["code"], x["mjai"], x.get("followup")) for x in r.get("legal", [])],
                        reach_followup=r.get("reach_followup", False), error=r.get("error"),
                        consumed=r.get("consumed", 0), repairs=r.get("repairs", 0), possible_mismatch=r.get("possible_mismatch"))
            if r["kind"] == "decision" and merged:
                rep.view, rep.row = view, int(r["row"])
                if view.legal_codes(rep.row).tolist() != [x.code for x in rep.legal]:
                    raise ServiceError("block action codes differ from the legal list")
            elif r["kind"] == "decision":
                rep.block = bytes(payload[r["block_offset"]:r["block_offset"] + r["block_length"]])
                if decode:
                    rep.decision = self.decode(rep.block)
                    if [int(c) for c in rep.decision.codes] != [x.code for x in rep.legal]:
                        raise ServiceError("block action codes differ from the legal list")
            out.append(rep)
        self.parse_seconds += time.perf_counter() - t1
        return out

    def step_all(self, item, decode=True):
        """Single stream convenience: feed all of item.events, returning every window met on the way
        ([Reply]; the last one is the state after the final event)."""
        out, events = [], list(item.events)
        while True:
            (r,) = self.step([StepItem(item.stream, events, item.reach_allowed, item.possible_actions, item.assume_reach_accepted)], decode)
            out.append(r)
            if r.kind == "error" or r.consumed >= len(events):
                return out
            events = events[r.consumed:]

    def decode(self, block):
        """Raw 1-decision view block -> Decision (HostBatch regions, tagged with the input schema)."""
        v = View(self._shard, None, block, raw=True)
        d = Decision(v.decision(0))
        d.schema = self.header["input_schema"]
        d.codes = v.legal_codes(0)       # Action.toIndex() per legal action (network column order)
        d.meta = {k: int(a[0]) for k, a in v.meta.items()}
        d.prior_shanten, d.prior_ukeire = v.prior_shanten, v.prior_ukeire
        return d

    def _kill(self):
        if self.proc is None:   # rust: nothing to kill
            return
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def close(self):
        if self.backend == "rust":
            self._svc = None
            return
        if self.proc.poll() is None:
            try:
                j = b'{"op":"quit"}'
                self._write(struct.pack("<II", 4 + len(j), len(j)) + j)
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
