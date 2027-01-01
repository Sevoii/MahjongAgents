#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert Epsilon-Prism weights.bin (DJL block parameter stream) to safetensors + JSON sidecar, without Java.

  python scripts/convert_weights.py --model-dir vendor/epsilon-v4.0/epsilon-prism-v4.0-balance      # v4.0
  python scripts/convert_weights.py                                                                 # v760

v4.0 is written to weights/<name of the model directory>, in the release's float16, with the networks' names as in Java
("network0.river.entry"). The rest of this text is about v760.

weights.bin is PrismNetwork.saveParameters(): a pre-order walk of the DJL block tree (see docs/weights-format.md).
Tensor names are the keys of PrismNetwork.getParameters() ("<NN><child>_<param>", NN = 1-based child index).
Every tensor is kept as Java holds it after load: float32, same shape, row-major, no transposition.

  python scripts/convert_weights.py [--model-dir vendor/epsilon-prism-v760] [--out-dir weights]
Output name: epsilon-prism-v<policy.json version>.{safetensors,json}. The converter is strict: model.json, every block's
parameter names/shapes/order and trailing data are checked against the structure PrismNetwork builds.
"""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
ARCHITECTURE = "epsilon-prism-v2"
# Fingerprints the v760 jar computes (InputSchema.fingerprint(), TargetSchema.fingerprint()); PrismNetwork.readShape
# rejects a model.json whose values differ. java/DumpWeights records the jar's live values and check_weights.py compares.
INPUT_SCHEMA = "eeeb4f583cd2b92a"
HEAD_SCHEMA = "391be70aa4a7bf7b"
LICENSE_NOTE = ("Weights: MIT License, (c) KoutaChan, from https://github.com/KoutaChan/Epsilon (see "
                "vendor/epsilon-prism-v760/LICENSE). Epsilon code: GPL-3.0. This converter: GPL-3.0-or-later.")
DTYPES = {"FLOAT32": (np.dtype("<f4"), "F32", "float32"), "FLOAT16": (np.dtype("<f2"), "F16", "float16")}
# Parameters of these children are training-only auxiliary heads (PrismNetwork.auxiliaryChildren()), not in
# inferenceParameters(); they are in weights.bin and are kept, but flagged.
AUXILIARY = {"reading", "outcome"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Reader:
    def __init__(self, data: bytes):
        self.b, self.p = data, 0

    def take(self, n):
        if self.p + n > len(self.b):
            raise ValueError("truncated weights.bin at %d" % self.p)
        s = self.b[self.p:self.p + n]
        self.p += n
        return s

    def u8(self):
        return self.take(1)[0]

    def i32(self):
        return struct.unpack(">i", self.take(4))[0]

    def utf(self):  # DataOutputStream.writeUTF (ASCII names only here)
        n = struct.unpack(">H", self.take(2))[0]
        return self.take(n).decode("utf-8")

    def eof(self):
        return self.p >= len(self.b)


def parse(data: bytes):
    """Returns a list of blocks: each a list of (local_name, shape, dtype_name, raw_bytes). Block 0 is the root."""
    r = Reader(data)
    blocks = []
    while not r.eof():
        if data[r.p:r.p + 2] == b"\x00P":  # Parameter.save: writeChar('P'), byte version, UTF name, NDArray
            r.take(2)
            if r.u8() != 1:
                raise ValueError("unexpected parameter record version at %d" % r.p)
            name = r.utf()
            if r.utf() != "NDAR" or r.i32() != 3:
                raise ValueError("bad NDArray header for %s" % name)
            has_name = r.u8()
            if has_name == 1:
                r.utf()
            elif has_name != 0:
                raise ValueError("bad NDArray name flag for %s" % name)
            if r.utf() != "DENSE":
                raise ValueError("sparse NDArray for %s" % name)
            dtype = r.utf()
            if dtype not in DTYPES:
                raise ValueError("unsupported dtype %s for %s" % (dtype, name))
            nd = r.i32()
            shape = struct.unpack(">%dq" % nd, r.take(8 * nd))
            layout_len = r.i32()
            r.take(2 * layout_len)  # Shape layout chars (all '?'), writeChar each
            order = chr(r.u8())
            if order != "<":
                raise ValueError("unsupported byte order %r for %s" % (order, name))
            n = r.i32()
            expect = int(np.prod(shape, dtype=np.int64)) * DTYPES[dtype][0].itemsize
            if n != expect:
                raise ValueError("%s: data length %d != %d" % (name, n, expect))
            blocks[-1].append((name, tuple(int(x) for x in shape), dtype, r.take(n)))
        else:  # Block header: byte version 1, int number of input shapes (0)
            if r.u8() != 1 or r.i32() != 0:
                raise ValueError("unexpected block header at %d" % (r.p - 5))
            blocks.append([])
    return blocks


def child_names(depth: int):
    # PrismNetwork constructor registration order; DJL names a child "%02d%s" % (1-based position, name)
    return ["stateEmbedding"] + ["encoder%d" % i for i in range(depth)] + [
        "finalNorm", "candidate", "discardValue", "gates", "reading", "outcome"]


def expected_structure(shape):
    """Per block (index 1..): [(local name, shape)] in registration order, as the PrismNetwork constructor builds it.
    H/F/G/A come from model.json; the other numbers are code constants of this architecture + inputSchema/headSchema
    (TokenType/FieldPack table rows and input widths, RelationClass.ROWS 112, KeyBlock.CODE_COUNT 109, 6 gate kinds,
    10 exact columns, 8 DiscardExact, 64 bilinear rows, 58 CandidateTarget.WIDTH, outcome hidden 128)."""
    H, F, G = shape["hidden"], shape["ffn"], shape["gate"]
    A, heads = H // 2, H // 32
    emb = []
    for suffix, rows, dim, width in (("G", 149, 16, 187), ("P", 238, 16, 248), ("T", 91, 8, 102), ("E", 193, 8, 69)):
        emb += [("table" + suffix, (rows, dim)), ("project" + suffix, (H, width)), ("project%sBias" % suffix, (H,))]
    encoder = [("attentionNorm", (H,)), ("qkv", (3 * A, H)), ("qkvBias", (3 * A,)), ("relation", (112, heads)),
               ("output", (H, A)), ("outputBias", (H,)), ("ffnNorm", (H,)), ("up", (F, H)), ("upBias", (F,)),
               ("down", (H, F)), ("downBias", (H,))]
    candidate = [("table", (255, 8)), ("project", (H, 144)), ("projectBias", (H,)), ("tileEntry", (H, H)),
                 ("queryNorm", (H,)), ("query", (A, H)), ("queryBias", (A,)), ("keyValue", (2 * A, H)),
                 ("keyValueBias", (2 * A,)), ("codeKey", (109, A)), ("codeValue", (109, A)), ("output", (H, A)),
                 ("outputBias", (H,)), ("ffnNorm", (H,)), ("up", (F, H)), ("upBias", (F,)), ("down", (H, F)),
                 ("downBias", (H,))]
    discard = [("norm", (H,)), ("hidden", (G, H)), ("hiddenBias", (G,)), ("output", (G,)), ("exact", (8,))]
    gates = [("norm", (H,)), ("hidden", (G, 3 * H)), ("hiddenBias", (G,)), ("kindOffset", (6, G)),
             ("exactProjection", (6, G, 10)), ("output", (6, G)), ("outputBias", (6,)), ("exactOutput", (6, 10))]
    reading = [("tenpai", (1, H)), ("tenpaiBias", (1,)), ("shanten", (4, H)), ("shantenBias", (4,)),
               ("dangerSeat", (64, H)), ("dangerTile", (64, H)), ("dangerBias", (1,)),
               ("waitsSeat", (64, H)), ("waitsTile", (64, H)), ("waitsBias", (1,)),
               ("dangerPointsSeat", (64, H)), ("dangerPointsTile", (64, H)), ("dangerPointsBias", (1,))]
    outcome = [("norm", (H,)), ("hidden", (128, 2 * H)), ("hiddenBias", (128,)), ("output", (58, 128)),
               ("outputBias", (58,))]
    return ([emb] + [encoder] * shape["depth"] + [[("gain", (H,))], candidate, discard, gates, reading, outcome])


def validate_model(meta, policy):
    if meta.get("architecture") != ARCHITECTURE:
        sys.exit("unsupported architecture %r" % meta.get("architecture"))
    if meta.get("inputSchema") != INPUT_SCHEMA:
        sys.exit("inputSchema %r != %r expected by the v760 jar" % (meta.get("inputSchema"), INPUT_SCHEMA))
    if meta.get("headSchema") != HEAD_SCHEMA:
        sys.exit("headSchema %r != %r expected by the v760 jar" % (meta.get("headSchema"), HEAD_SCHEMA))
    if meta.get("frontierSchema") is not None:
        sys.exit("frontierSchema present: frontier arm not supported")
    sh = meta.get("shape")
    if not isinstance(sh, dict) or set(sh) != {"hidden", "ffn", "gate", "depth", "frontier"}:
        sys.exit("model.json shape must have exactly hidden, ffn, gate, depth, frontier: %r" % (sh,))
    for k in ("hidden", "ffn", "gate", "depth"):
        if type(sh[k]) is not int:
            sys.exit("shape.%s must be an integer: %r" % (k, sh[k]))
    if sh["frontier"] is not False:
        sys.exit("frontier arm not supported")
    if sh["hidden"] <= 0 or sh["hidden"] % 32:
        sys.exit("hidden must be a positive multiple of 32")
    if sh["ffn"] <= 0 or sh["ffn"] % 128:
        sys.exit("ffn must be a positive multiple of 128")
    if sh["gate"] <= 0 or sh["gate"] % 64:
        sys.exit("gate must be a positive multiple of 64")
    if sh["depth"] not in (2, 3):
        sys.exit("depth must be 2 or 3")
    if type(policy.get("version")) is not int or policy["version"] < 0:
        sys.exit("policy.json has no integer version")


ARCHITECTURE_V4, INPUT_SCHEMA_V4 = "epsilon-prism-v4", "b65c2bd1c1cd7181"


def structure_v4(shape):
    """[(block, [(parameter, shape)])] of one network, in registration order (TransitionNetwork and its blocks for four
    players). Hidden width 256; the table rows and input widths follow from the input schema."""
    H, A, F, C, P, W = 256, 128, shape["ffn"], shape["candidate"], shape["product"], shape["river"]
    attention = [("queryNorm", (H,)), ("query", (A, H)), ("queryBias", (A,)), ("keyValue", (2 * A, H)), ("keyValueBias", (2 * A,)),
                 ("codeKey", (109, A)), ("codeValue", (109, A)), ("output", (H, A)), ("outputBias", (H,))]
    ffn = lambda w: [("ffnNorm", (H,)), ("up", (w, H)), ("upBias", (w,)), ("down", (H, w)), ("downBias", (H,))]     # noqa: E731
    embedding = []
    for suffix, rows, dim, width in (("G", 149, 16, 187), ("P", 199, 16, 198), ("T", 755, 8, 202), ("E", 193, 8, 69)):
        embedding += [("table" + suffix, (rows, dim)), ("project" + suffix, (H, width)), ("project%sBias" % suffix, (H,))]
    river = [("eventNorm", (H,)), ("entry", (24, H)), ("entryBias", (24,)), ("tileNorm", (H,)), ("shared", (14, H)),
             ("near", (40, 11 * 38)), ("nearBias", (40,)), ("seatNorm", (H,)), ("seat", (40, H)), ("roundNorm", (H,)),
             ("round", (40, H)), ("tileOutput", (H, 120)), ("seatOutput", (H, 40))]
    board = lambda facts: [("norm", (H,)), ("down", (64 - facts, H)), ("mix", (64, 11 * 64)), ("up", (H, 64))]      # noqa: E731
    encoder = [("attentionNorm", (H,)), ("qkv", (3 * A, H)), ("qkvBias", (3 * A,)), ("relation", (112, 8)), ("output", (H, A)),
               ("outputBias", (H,))] + ffn(F)
    layers = [x for i in range(shape["depth"]) for x in (("encoder%d" % i, encoder), ("board%d" % (2 + i), board(0)))]
    value = [("direct", (H,)), ("projection", (64, H)), ("projectionBias", (64,))]
    for name in ("inner0", "outer0", "inner1", "outer1"):
        value += [(name, (64, 64)), (name + "Bias", (64,))]
    return [("embedding", embedding), ("river", river), ("board0", board(23)), ("board1", board(23)), *layers,
            ("finalNorm", [("gain", (H,))]),
            ("riverCost", [("board", (W, 40)), ("boardBias", (W,)), ("seat", (W, H)), ("seatBias", (W,)), ("output", (H, W))]),
            ("candidate", [("table", (259, 8)), ("project", (H, 152)), ("projectBias", (H,)), ("tileEntry", (H, H))] + attention + ffn(C)),
            ("segments", [("ukeireRiver", (4, 2 * A)), ("ukeireDora", (10, 2 * A))]
             + [("waitDiscardSafetyRiichi%d" % i, (32, 2 * A)) for i in range(4)]),
            ("reread", attention),
            ("product", [("norm", (H,)), ("up", (2 * P, H)), ("upBias", (2 * P,)), ("state", (P, 2 * H)), ("seat", (2 * P, H)),
                         ("down", (H, P))]),
            ("value", value + [("output", (64,))])]


def convert_v4(a, meta, policy):
    weights, shape = a.model_dir / "m0/weights.bin", meta.get("shape")
    if meta.get("inputSchema") != INPUT_SCHEMA_V4:
        sys.exit("inputSchema %r != %r of the four-player v4.0 network" % (meta.get("inputSchema"), INPUT_SCHEMA_V4))
    if not isinstance(shape, dict) or set(shape) != {"networks", "depth", "ffn", "candidate", "product", "river"} \
            or any(type(v) is not int or v < 1 for v in shape.values()):
        sys.exit("unexpected shape in model.json: %r" % (shape,))
    try:
        blocks = parse(weights.read_bytes())
    except (ValueError, struct.error) as e:
        sys.exit("invalid weights.bin: %s" % e)
    expected = [("", [])]                                       # the root
    for i in range(shape["networks"]):
        expected += [("network%d" % i, [])] + [("network%d.%s" % (i, name), params) for name, params in structure_v4(shape)]
    if len(blocks) != len(expected):
        sys.exit("expected %d blocks, found %d" % (len(expected), len(blocks)))
    tensors, entries = {}, []
    for (block, params), found in zip(expected, blocks):
        if [(l, s) for l, s, _, _ in found] != params:
            sys.exit("block %r does not match the expected structure:\n  got      %s\n  expected %s" % (
                block, [(l, s) for l, s, _, _ in found], params))
        for local, shp, dtype, raw in found:
            arr = np.frombuffer(raw, dtype=DTYPES[dtype][0]).reshape(shp)
            if not np.isfinite(arr).all():
                sys.exit("%s.%s has values that are not finite" % (block, local))
            tensors["%s.%s" % (block, local)] = arr
            entries.append({"name": "%s.%s" % (block, local), "shape": list(shp), "dtype": DTYPES[dtype][2]})
    st_path, js_path = (a.out_dir / (a.model_dir.name + ext) for ext in (".safetensors", ".json"))
    refuse_other_source(js_path, weights, a.force)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(st_path), metadata={"format": ARCHITECTURE_V4, "policyVersion": str(policy["version"]),
                                               "source_sha256": sha256_file(weights), "license": "MIT (weights, KoutaChan)"})
    sort_metadata(st_path)
    sidecar = {
        "architecture": ARCHITECTURE_V4, "shape": shape, "inputSchema": meta["inputSchema"], "reward": meta.get("reward"),
        "policyVersion": policy["version"],
        "source": {"file": "m0/weights.bin", "sha256": sha256_file(weights), "bytes": weights.stat().st_size},
        "safetensors": {"file": st_path.name, "sha256": sha256_file(st_path)},
        "parameterCount": sum(x.size for x in tensors.values()), "tensorCount": len(entries),
        "license": LICENSE_NOTE.replace("vendor/epsilon-prism-v760/LICENSE", "the release's LICENSE"),
        "converter": {"script": "scripts/convert_weights.py", "git": git_info()}, "tensors": entries,
    }
    js_path.write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    print("wrote %s (%d tensors, %d parameters) and %s" % (st_path, len(entries), sidecar["parameterCount"], js_path))


def sort_metadata(path):
    """Put the file's metadata in order: save_file writes it in a random one, and the same weights should have the same sha256."""
    b = path.read_bytes()
    n = struct.unpack_from("<Q", b)[0]
    header = json.loads(b[8:8 + n])
    header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    new = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8").ljust(n)
    if len(new) != n:
        sys.exit("cannot rewrite the header of %s" % path)
    path.write_bytes(b[:8] + new + b[8 + n:])


def refuse_other_source(js_path, weights, force):
    if js_path.exists() and not force:
        old = json.loads(js_path.read_text(encoding="utf-8")).get("source", {}).get("sha256")
        if old != sha256_file(weights):
            sys.exit("%s was made from a different weights.bin (sha256 %s); pass --force to overwrite" % (js_path, old))


def git_info():
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "scripts/convert_weights.py"))}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "vendor/epsilon-prism-v760")
    ap.add_argument("--jar", type=Path, default=ROOT / "vendor/epsilon-prism-1.0-SNAPSHOT-all.jar")
    ap.add_argument("--force", action="store_true", help="overwrite outputs made from a different weights.bin")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "weights")
    a = ap.parse_args()
    weights = a.model_dir / "m0/weights.bin"
    meta = json.loads((a.model_dir / "m0/model.json").read_text(encoding="utf-8"))
    policy = json.loads((a.model_dir / "policy.json").read_text(encoding="utf-8"))
    if meta.get("architecture") == ARCHITECTURE_V4:
        return convert_v4(a, meta, policy)
    validate_model(meta, policy)
    shape = meta["shape"]
    name = "epsilon-prism-v%d" % policy["version"]
    names = child_names(shape["depth"])
    try:
        blocks = parse(weights.read_bytes())
    except (ValueError, struct.error) as e:
        sys.exit("invalid weights.bin: %s" % e)
    expected = expected_structure(shape)
    if len(blocks) != len(names) + 1 or blocks[0]:
        sys.exit("expected root (no parameters) + %d child blocks, found %d blocks%s" % (
            len(names), len(blocks), "" if len(blocks) < 1 or not blocks[0] else ", root has parameters"))
    for i, child in enumerate(names, start=1):
        got = [(l, shp) for l, shp, _, _ in blocks[i]]
        if got != expected[i - 1]:
            sys.exit("block %02d%s does not match the expected structure:\n  got      %s\n  expected %s" % (
                i, child, got, expected[i - 1]))

    tensors, entries = {}, []
    for i, child in enumerate(names, start=1):
        for local, shp, dtype, raw in blocks[i]:
            key = "%02d%s_%s" % (i, child, local)
            np_dtype, st_dtype, java_dtype = DTYPES[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shp)
            tensors[key] = arr
            entries.append({
                "name": key, "block": "%02d%s" % (i, child), "parameter": local, "shape": list(shp),
                "dtype": java_dtype, "safetensorsDtype": st_dtype,
                "elements": int(arr.size), "sha256": hashlib.sha256(raw).hexdigest(),
                "inference": child not in AUXILIARY, "derived": False,
            })
    total = sum(e["elements"] for e in entries)

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    st_path, js_path = out / (name + ".safetensors"), out / (name + ".json")
    refuse_other_source(js_path, weights, a.force)
    save_file(tensors, str(st_path), metadata={
        "format": "epsilon-prism-v2 weights, DJL parameter names", "policyVersion": str(policy["version"]),
        "source_sha256": sha256_file(weights), "license": "MIT (weights, KoutaChan)"})

    groups = {}
    for e in entries:
        g = groups.setdefault(e["block"], {"count": 0, "elements": 0, "inference": e["inference"]})
        g["count"] += 1
        g["elements"] += e["elements"]
    sidecar = {
        "architecture": meta["architecture"], "shape": shape,
        "inputSchema": meta["inputSchema"], "headSchema": meta["headSchema"],
        "policyVersion": policy["version"],
        "source": {"file": "m0/weights.bin", "sha256": sha256_file(weights), "bytes": weights.stat().st_size},
        "releaseJar": {"file": a.jar.name, "sha256": sha256_file(a.jar)},
        "safetensors": {"file": st_path.name, "sha256": sha256_file(st_path)},
        "parameterCount": total,
        "inferenceParameterCount": sum(e["elements"] for e in entries if e["inference"]),
        "tensorCount": len(entries),
        "derivedTensors": [],
        "derivedNote": "None: every tensor comes from weights.bin. Constants such as RMSNorm epsilon (1e-5*256/hidden), "
                       "attention scale 1/sqrt(16), ValueGraphHead TAU 0.01 are code constants, not parameters.",
        "layoutNote": "float32 row-major exactly as Java holds them after load (no transpose, no dtype change); "
                      "safetensors little-endian. 'inference': false marks the training-only auxiliary heads "
                      "(reading, outcome) that play never uses.",
        "license": LICENSE_NOTE,
        "converter": {"script": "scripts/convert_weights.py", "git": git_info()},
        "groups": groups, "tensors": entries,
    }
    js_path.write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    print("wrote %s (%d tensors, %d parameters) and %s" % (st_path, len(entries), total, js_path))


if __name__ == "__main__":
    main()
