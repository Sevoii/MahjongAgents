# SPDX-License-Identifier: MIT
"""pxr: the PxR (player x river) policy of Shintaro Minami's pxr-mahjong, ported to the mjagents contract.

The policy, its runner and pxr's Rust inputs (``pxr_rs``) are upstream's (MIT); the VecEnv adapter is ``vecenv``.
Weights: CC BY-NC 4.0, not in git (``agents/pxr/weights/README.md``).
"""

__all__ = ["make_agent"]


def make_agent(weights=None, device=None, sample="deterministic", seed=0, threads=0, controlled=None, name="pxr",
               json=False):
    """``PxrVecEnvAgent`` for ``riichienv_ext.VecEnv`` (mjagents protocol; sets ``exact`` after every ``act``).

    ``weights`` a registered name (default: the catalogue's, ``pxr_7M_v1.2``) or a ``.pt`` path; ``device`` None = a
    GPU if there is one, else the CPU; ``sample`` "deterministic" | "stochastic" (seeded by ``seed``); ``threads`` the
    CPU threads (0: upstream's choice by batch size); ``json`` True = the slow mjai path, the reference for the direct one."""
    from .vecenv import PxrVecEnvAgent

    return PxrVecEnvAgent(weights=weights, device=device, sample=sample, seed=seed, threads=threads,
                          controlled=controlled, name=name, json=json)
