# SPDX-License-Identifier: GPL-3.0-or-later
"""The network's action values against Epsilon v4.0's own: ``compare_values.py [--device cuda --amp fp16] dump.bin values.bin ...``
(the files of ``oracle_dump`` and ``EpsilonValues``)."""
import argparse
import struct

import numpy as np


def decisions(path):
    """The view block of every decision of a dump that was not forced."""
    b, at = memoryview(open(path, "rb").read()), 0
    while at < len(b):
        codes, single = struct.unpack_from("<2i", b, at + 12)
        at += 20 + 4 * codes
        if single:
            continue
        at += 4 + 8 * struct.unpack_from("<i", b, at)[0]
        n = struct.unpack_from("<i", b, at)[0]
        yield bytes(b[at + 4:at + 4 + n])
        at += 4 + n


def java_values(path):
    b, at = open(path, "rb").read(), 0
    while at < len(b):
        number, n, chosen = struct.unpack_from(">3i", b, at)
        yield number, chosen, np.frombuffer(b, ">f4", n, at + 12).astype(np.float32)
        at += 12 + 4 * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", default=None)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    from mjagents_epsilon_prism.graphs import GraphNet
    from mjagents_epsilon_prism.model import load_model
    net = GraphNet(load_model("v4.0", device=a.device), amp=a.amp)
    off, moves, gaps = [], 0, []
    for dump, values in zip(a.files[::2], a.files[1::2]):
        want = list(java_values(values))
        blocks = {number: b for number, b in enumerate(decisions(dump))}
        for i in range(0, len(want), a.batch):
            part = want[i:i + a.batch]
            for number, _, _ in part:
                net.add(blocks[number])
            job = net.submit()
            picks, scores = net.collect(job, scores=True)
            for (_, chosen, java), pick, ours in zip(part, picks, scores):
                off.append(np.abs(ours - java).max())
                moves += 1
                if pick != chosen:
                    gaps.append(float(java[chosen] - java[pick]))
    print(f"{moves} decisions: values differ by {np.mean(off):.2e} on average, {np.max(off):.2e} at most; "
          f"{len(gaps)} other moves, whose values differ by at most {max(gaps, default=0):.2e}")


if __name__ == "__main__":
    main()
