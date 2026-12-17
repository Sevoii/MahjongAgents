# SPDX-License-Identifier: MIT
"""Token fields and batch collation of the Model S token stream (inference subset of RoboIchi's data/pretrain.py)."""
import numpy as np
import torch

from riichienv_ext import ACTION_COUNT

PAD_KIND = 255
TOKEN_FIELDS = ("kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn",
                "flags", "meld", "numeric", "hand", "reveal", "hands4", "cat")
SENTINEL_FIELDS = {"kind", "actor", "target", "tile", "tile2", "sub", "meld", "cat"}


def _padded(length, multiple):
    return (length + multiple - 1) // multiple * multiple


def _collate_decisions(batch):
    """The concatenated ``dec_*`` / ``aux_*`` arrays of the samples, in batch order (``dec_batch`` excluded)."""
    result = {}
    for key in batch[0]:
        if key.startswith(("dec_", "aux_")):
            values = np.concatenate([sample[key] for sample in batch])
            if key == "dec_mask":
                values = values.view(np.int64)
            elif key == "dec_weight":
                values = values.astype(np.float32)
            elif key in ("dec_pos", "dec_target"):
                values = values.astype(np.int64)
            result[key] = torch.from_numpy(values)
    return result


def collate_packed(batch, spans):
    """Token ranges of samples -> one packed sequence without padding. ``spans[i] = (start, stop)`` selects the tokens
    ``[start, stop)`` of ``batch[i]``; every token field is the concatenation of the selected ranges with a leading axis
    of 1 ([1, N, ...]) and there is no attention mask. The ``dec_*`` / ``aux_*`` arrays are concatenated whole, as in
    ``collate_pretrain`` (``dec_batch`` indexes the samples)."""
    if not batch or len(batch) != len(spans):
        raise ValueError("A nonempty batch with one span per sample is required")
    result = {key: torch.from_numpy(np.concatenate([s[key][a:b] for s, (a, b) in zip(batch, spans)]))[None]
              for key in TOKEN_FIELDS if key in batch[0]}
    counts = [len(sample["dec_pos"]) for sample in batch]
    result["dec_batch"] = torch.from_numpy(np.repeat(np.arange(len(batch), dtype=np.int64), counts))
    result.update(_collate_decisions(batch))
    return result


def collate_pretrain(batch, pad_to_multiple=64):
    """Pad tokens and flatten decision arrays in batch order."""
    if not batch or pad_to_multiple < 1:
        raise ValueError("A nonempty batch and positive padding multiple are required")
    lengths = np.array([len(sample["kind"]) for sample in batch])
    width = _padded(int(lengths.max()), pad_to_multiple)
    result = {"attention_mask": torch.from_numpy(np.arange(width)[None, :] < lengths[:, None])}
    for key in TOKEN_FIELDS:
        if key not in batch[0]:
            continue
        first = batch[0][key]
        fill = PAD_KIND if key in SENTINEL_FIELDS else 0
        padded = np.full((len(batch), width, *first.shape[1:]), fill, dtype=first.dtype)
        for row, sample in enumerate(batch):
            padded[row, :lengths[row]] = sample[key]
        result[key] = torch.from_numpy(padded)

    counts = [len(sample["dec_pos"]) for sample in batch]
    result["dec_batch"] = torch.from_numpy(np.repeat(np.arange(len(batch), dtype=np.int64), counts))
    result.update(_collate_decisions(batch))
    for key in ("n_dropped_rounds", "pos_shift"):
        if key in batch[0]:
            result[key] = torch.from_numpy(np.concatenate([sample[key] for sample in batch]))
    if "omniscient" in batch[0]:
        result["omniscient"] = collate_pretrain([sample["omniscient"] for sample in batch], pad_to_multiple)
    return result


def expand_dec_mask(mask):
    """Expand signed int64 storage of legal-action bits to a bool[..., 46] tensor."""
    bits = torch.arange(ACTION_COUNT, device=mask.device, dtype=torch.int64)
    return ((mask.unsqueeze(-1) >> bits) & 1).bool()

