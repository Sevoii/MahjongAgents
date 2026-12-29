# SPDX-License-Identifier: MIT
"""Mikiri 2613 / H-2612 (Miai Mahjong, nanomena): PyTorch network, the Rust encoder (``miai_rs``) and the VecEnv agent ``miai``."""
from .model import MikiriNet

__all__ = ["MikiriNet", "make_agent"]


def make_agent(device=None, bot=None, weights=None, controlled=None, strict=False, name="miai", fast=None,
               precision="fp16", cublas=False, threads=1, json=False, east_only=False, outcome=False):
    """``MiaiVecEnvAgent`` for ``riichienv_ext.VecEnv`` (mjagents protocol; sets ``exact`` after every ``act``).

    ``device`` None = cuda if available else cpu; ``weights`` "4p" (default, bot "B") | "4p-H" (bot "H") | a path (the bot of
    its release); ``bot`` overrides the bot (A / B / C / H); ``east_only`` True for East-only games (the network is told); ``fast`` (default: on CUDA) = the GPU fast path with CUDA graphs
    (``fast.py``), off = the fp32 reference step;
    ``precision`` "fp16" (default: fp16 matrix inputs, ~1.8x faster than tf32; its decisions match fp32 on 99.94% of
    real-game decisions, every flip a near tie) | "tf32" (oracle-level accuracy);
    ``cublas`` True (experimental, fp16 on CUDA only) = matrix products that also sum in fp16 (``mjagents.cublas``): faster on
    GeForce cards, about twice the rounding error;
    ``outcome`` True = also the network's value and temperature: ``agent.value`` / ``agent.temperature`` after every ``act``;
    ``threads`` encoder threads; ``json`` True = the slow dict path, the reference for the direct one (``vecenv.py``)."""
    from .vecenv import MiaiVecEnvAgent

    return MiaiVecEnvAgent(device=device, bot=bot, weights=weights, controlled=controlled, strict=strict, name=name,
                           fast=fast, precision=precision, cublas=cublas, threads=threads, json=json,
                           east_only=east_only, outcome=outcome)
