# SPDX-License-Identifier: MIT
"""The learner's behaviour policy: ``ModelAgent`` that samples and records what it needs for off-policy ratios.

``LearnerAgent`` is a thin extension of ``mjagents_model_s.agent.ModelAgent`` (round format only). It does not touch
the inference path: the sampling is ``mjagents_model_s.pick.pick_round`` unchanged (same RNG draws, same KV cache), which also scores
the executed action (``heads.logprobs_of_choices``, the same definition as ``heads.head_logprobs``) on the very logits the
sample was drawn from. After every
``act(poll)`` the arrays of that poll are in ``agent.behaviour`` (rows are poll decision rows; only the rows the agent
controls are meaningful):

    logp_heads  float32 [n, 5]  log-prob per head used (``heads.HEADS`` order; 0 where unused)
    used        bool    [n, 5]
    logp        float32 [n]     joint log-prob of the executed action = sum of the used heads (0 for forced rows)
    entropy     float32 [n]     entropy of the factored policy at the row (see ``heads``), 0 for forced rows
    forced      bool    [n]     exactly one legal action (answered without the model; log-prob 0)
    version     int32   [n]     ``agent.version`` when the row was answered

The behaviour policy is ``softmax(logits / temperature)`` (temperature 1 by default, no top-k); the recorded log-probs
are those of that distribution.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from mjtrain_model_s.checkpoint import ModelAgent


class LearnerAgent(ModelAgent):
    """Sampling round-format policy that records behaviour log-probs. Arguments as ``ModelAgent`` (greedy is off)."""

    def __init__(self, checkpoint, device: Optional[str] = None, temperature: float = 1.0, version: int = 0,
                 name: str = "learner", **kw):
        kw.pop("greedy", None)
        super().__init__(checkpoint, device=device, greedy=False, temperature=temperature, name=name, **kw)
        if not self.round:
            raise ValueError("LearnerAgent needs a round-format checkpoint (model.format = 'round')")
        self._track_rows = True
        self._want_logp = True
        self.version = int(version)
        self.behaviour: Optional[dict] = None
        self._beh: Optional[dict] = None

    def set_weights(self, state_dict, version: int) -> None:
        """Load new weights (a ``MahjongModel.state_dict()``, any device, ``_orig_mod.`` prefixes tolerated) and stamp
        the following decisions with `version`. Safe between any two polls, also while games are in flight (decisions already
        submitted to the GPU finish with, and are stamped as, the weights they started with): only the
        weights and the version change; the live tokenizers (token history of every game) are kept and the KV cache is
        invalidated, so the next decision of every stream recomputes its round prefix under the new weights."""
        sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}
        self.model.load_state_dict(sd)
        self.refresh_inference_model()
        for a in (self, *self._lanes.values()):  # (the lanes of an agent share its weights)
            a.version = int(version)
        self.invalidate_cache()

    def _begin(self, poll):
        n = int(poll["n_decisions"])
        # the version of the weights the rows are computed with: `set_weights` may come between ``submit`` and ``act``
        self._beh = {"logp_heads": np.zeros((n, 5), np.float32), "used": np.zeros((n, 5), bool),
                     "entropy": np.zeros(n, np.float32), "version": np.full(n, self.version, np.int32)}
        return super()._begin(poll)

    def act(self, poll) -> np.ndarray:
        out = super().act(poll)
        m = np.asarray(poll["mask"]).astype(np.uint64)
        forced = (m != 0) & ((m & (m - np.uint64(1))) == 0)
        b = self._beh
        b["logp_heads"][forced] = 0
        b["used"][forced] = False
        b["entropy"][forced] = 0
        b["logp"] = b["logp_heads"].sum(1, dtype=np.float32)
        if not (np.isfinite(b["logp"]).all() and np.isfinite(b["entropy"]).all()):
            # fp16 autocast can overflow (inf / NaN logits) where bf16 would not: never record such rows
            bad = int((~np.isfinite(b["logp"]) | ~np.isfinite(b["entropy"])).sum())
            raise FloatingPointError(f"{bad} non-finite behaviour log-probs / entropies (amp={self.amp_dtype}); "
                                     "fp16 overflow? rerun with --amp bf16")
        b["forced"] = forced
        self.behaviour, self._beh = b, None
        return out

    def _store_logp(self, rows, logp_heads, used, entropy) -> None:
        # the heads were sampled and scored on the device from the same fp32 logits (``mjagents_model_s.pick.pick_round``)
        self._beh["logp_heads"][rows] = logp_heads
        self._beh["used"][rows] = used
        self._beh["entropy"][rows] = entropy
