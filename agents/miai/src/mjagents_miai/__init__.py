# SPDX-License-Identifier: MIT
"""Mikiri 2612 (Miai Mahjong, nanomena): PyTorch network and the Rust encoder (``miai_rs``).

The native agent ``miai`` (Rust encoder + PyTorch network) comes next and registers as an entry point then."""
from .model import MikiriNet

__all__ = ["MikiriNet"]
