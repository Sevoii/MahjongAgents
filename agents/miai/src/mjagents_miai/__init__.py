# SPDX-License-Identifier: MIT
"""Mikiri 2612 (Miai Mahjong, nanomena): PyTorch network, the Rust encoder (``miai_rs``) and the VecEnv agent ``miai``."""
from .model import MikiriNet

__all__ = ["MikiriNet", "make_agent"]


def make_agent(device=None, bot=None, weights=None, controlled=None, strict=False, name="miai", fast=None,
               precision="tf32"):
    """``MiaiVecEnvAgent`` for ``riichienv_ext.VecEnv`` (mjagents protocol; sets ``exact`` after every ``act``).

    ``device`` None = cuda if available else cpu; ``weights`` "4p" (default, bot "B") | "4p-H" (bot "H") | a path;
    ``bot`` overrides the bot (A / B / C / H); ``fast`` (default: on CUDA) = bf16 + CUDA graphs (``fast.py``), off =
    the fp32 reference step;
    ``precision`` "tf32" (default, oracle-level accuracy) | "fp16" (fp16 matrix inputs)."""
    from .vecenv import MiaiVecEnvAgent

    return MiaiVecEnvAgent(device=device, bot=bot, weights=weights, controlled=controlled, strict=strict, name=name,
                           fast=fast, precision=precision)
