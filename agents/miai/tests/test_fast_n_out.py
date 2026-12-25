# SPDX-License-Identifier: MIT
"""``FastMikiri.step(n_out=...)``: rows whose logits nobody reads still have to leave their k / v in every layer.

Needs CUDA and the weights, but no oracle fixtures: the reference is the same network asked for all logits.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mjagents_miai.model import DEFAULT_WEIGHTS, MikiriNet  # noqa: E402

if not DEFAULT_WEIGHTS.exists() or not torch.cuda.is_available():
    pytest.skip("needs CUDA and the Mikiri weights", allow_module_level=True)


@pytest.mark.parametrize("graphs", (True, False))
@pytest.mark.parametrize("precision,kernels", (("tf32", False), ("fp16", False), ("fp16", True)))
def test_skipped_logits_keep_the_history(precision, kernels, graphs):
    """Steps that want no logits at all (``n_out=0``), of some rows and of all rows, against always asking for all."""
    from mjagents_miai.fast import FastMikiri
    net = MikiriNet.from_safetensors(DEFAULT_WEIGHTS, "cuda")
    a, B = net.spec, 4
    full, part = (FastMikiri(net, B, graphs=graphs, precision=precision, kernels=kernels) for _ in range(2))
    gen = torch.Generator().manual_seed(0)
    idx = torch.arange(B)
    for f, n in enumerate((0, 0, 2, 0, B)):
        cells = torch.randint(0, a["cell_vocab"], (B, a["keys"], a["slots"]), generator=gen)
        cells[torch.rand(cells.shape, generator=gen) < 0.8] = -1
        reset = torch.full((B,), f == 0)
        want = full.step(cells, idx, reset).clone()
        got = part.step(cells, idx, reset, n_out=n)
        assert got.shape == (n, a["actions"])
        torch.testing.assert_close(got, want[:n], atol=0.05, rtol=0)
        for layer in range(a["layers"]):
            kv, ref = part.kv[layer, :, :B, :, f].float(), full.kv[layer, :, :B, :, f].float()
            assert bool(ref.any()), "the reference wrote nothing"
            torch.testing.assert_close(kv, ref, atol=0.05, rtol=0.01, msg=lambda m: f"frame {f}, layer {layer}: {m}")
