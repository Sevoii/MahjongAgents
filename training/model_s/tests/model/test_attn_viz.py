# SPDX-License-Identifier: MIT
"""mjtrain_model_s.viz.attention: the captured weights are the ones the attention layer actually uses."""
import torch

from mjagents_model_s.model import preset
from mjagents_model_s.model.backbone import Attention, rope_tables
from mjtrain_model_s.viz.attention import hand_str, layer_names, record_attention


def test_captured_weights_reproduce_the_layer_output():
    torch.manual_seed(0)
    cfg = preset("tiny", core_ffn="dense")
    attn = Attention(cfg).eval()
    L, hd = 11, cfg.d_model // cfg.n_heads
    x = torch.randn(2, L, cfg.d_model)
    cos, sin = (t[None, None] for t in rope_tables(L, hd, cfg.rope_base, x.device))
    with torch.no_grad():
        ref = attn(x, cos, sin)
        with record_attention(attn) as store:
            out = attn(x, cos, sin)
        assert torch.equal(out, ref)  # the capture does not change the output
        assert "_attend" not in vars(attn)  # and is removed afterwards
        (p,) = store
        assert p.shape == (2, cfg.n_heads, L, L)
        assert torch.allclose(p.sum(-1), torch.ones(2, cfg.n_heads, L), atol=1e-5)
        assert (p.triu(1) == 0).all()  # causal
        _, _, v = attn._project(x, cos, sin)
        v = v.repeat_interleave(attn.h // attn.kv, dim=1)
        y = attn.o((p @ v).transpose(1, 2).reshape(2, L, -1))
        assert torch.allclose(y, ref, atol=1e-5)
        queries = [3, 7]
        with record_attention(attn, queries) as sub:
            attn(x, cos, sin)
        assert torch.allclose(sub[0], p[:, :, queries, :8], atol=1e-6)


def test_layer_names_follow_the_call_order():
    cfg = preset("tiny", core_ffn="dense")
    names = layer_names(cfg)
    assert len(names) == cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda
    assert names[0] == "prelude 0" and names[cfg.n_prelude] == "core 0 · loop 0" and names[-1] == f"coda {cfg.n_coda - 1}"


def test_hand_str_marks_red_fives():
    h = [0] * 37
    h[4], h[34], h[0], h[27] = 2, 1, 1, 1
    assert hand_str(h) == "105m E"
