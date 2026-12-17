# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The step-prep routes' one-time checks against vLLM's own code, by key, on this rank.

No decision here waits on another rank: what the routes that take them change is which of vLLM's kernels write a
rank's own buffers, never a collective, so a rank that kept vLLM's code would still meet the others at every
collective. (The embedding's route takes a collective away; its ranks decide together, in ``embedding``.)"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch

__all__ = ["same_writes", "verdict"]

_LOGGER = logging.getLogger(__name__)
# by key: whether the route's code did what vLLM's does at the key's check
_VERDICTS: dict[tuple, bool] = {}
# the two fills of every output byte before each run: a byte neither run writes keeps its fill in both
_FILLS = (0x00, 0xA5)


def verdict(key: tuple, check: Callable[[], bool], what: str) -> bool | None:
    """Whether ``check`` held at ``key``'s first call outside a CUDA graph capture, which runs it; None inside one
    before that call (a capture is preceded by an eager run of the same step, so this only means a step vLLM never
    ran eagerly)."""
    if key in _VERDICTS:
        return _VERDICTS[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    same = bool(check())
    _VERDICTS[key] = same
    if not same:
        _LOGGER.warning("aklr %s differs from vLLM's at %s; vLLM's code runs there", what, key)
    return same


def same_writes(
    outputs: Sequence[torch.Tensor],
    vllms: Callable[[], None],
    ours: Callable[[], None],
    compared: Callable[[list[torch.Tensor]], list[torch.Tensor]] | None = None,
) -> bool:
    """Whether ``ours`` leaves every byte of ``outputs`` as ``vllms`` does, from each of two fills of them (a byte one
    writes and the other does not differs under one fill at least); ``outputs`` hold what they held before.
    ``compared`` takes a run's outputs (their bytes, in order) to what of them is compared, all by default."""
    saved = [out.clone() for out in outputs]
    raw = [out.view(torch.uint8) for out in outputs]
    try:
        for fill in _FILLS:
            results = []
            for run in (vllms, ours):
                for out in raw:
                    out.fill_(fill)
                run()
                written = [out.clone() for out in raw]
                results.append(written if compared is None else compared(written))
            if not all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(*results, strict=True)):
                return False
        return True
    finally:
        for out, kept in zip(outputs, saved, strict=True):
            out.copy_(kept)
