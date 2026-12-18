# SPDX-License-Identifier: MIT
"""Self-play data collection for the RL stage (docs/selfplay.md)."""
from mjagents_model_s.heads import HEADS, decompose, head_logprobs
from .records import (GameBuilder, GameRecord, align_omniscient, load_records, save_records, tokenize_record)
from .runner import LEARNER, MixtureSeatSampler, SelfPlayRunner
from .starts import RoundContexts, StartSampler, StartSpec, extract_round_contexts, start_game

__all__ = [n for n in dir() if not n.startswith("_")]


def __getattr__(name):  # torch-heavy pieces load on demand
    if name == "LearnerAgent":
        from .learner import LearnerAgent
        return LearnerAgent
    if name == "logprob_mismatch":
        from .check import logprob_mismatch
        return logprob_mismatch
    raise AttributeError(name)
