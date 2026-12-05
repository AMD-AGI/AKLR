# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A stretch of vLLM's code that vLLM runs on its own: every route of the plugin stands aside for it.

A route asked at a hooked call costs its own function and AKLR's dispatch even where it hands the call back. On a
step the GPU bounds that is nothing; on a step the host bounds (a small eager step: a prefill of some hundred
tokens outside any CUDA graph, a thousand hooked calls) it is a fifth of the step. A route that hands such a step
back to vLLM whole opens ``standing_aside`` around vLLM's own function: the hook then calls vLLM's own callee at
once, at the cost of one check, without entering a route or tracing a decision.

The block is the vLLM plugin's own. AKLR's aiter provider has a block of its own
(``aklr.plugins.aiter.provider.declining``), for a route that asked AKLR about one call and fell back: the routes
inside that one are still asked. ``vllms_own`` is both: what runs in it is vLLM's own, asked of neither."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

__all__ = ["is_standing_aside", "standing_aside", "vllms_own"]

_STATE = threading.local()


@contextlib.contextmanager
def standing_aside() -> Iterator[None]:
    """Every route of the vLLM plugin stands aside for the calls made in this block on this thread. Blocks nest,
    and what the block found is back after it, on an exception too."""
    previous = getattr(_STATE, "active", False)
    _STATE.active = True
    try:
        yield
    finally:
        _STATE.active = previous


def is_standing_aside() -> bool:
    """Whether this thread is in :func:`standing_aside`."""
    return getattr(_STATE, "active", False)


@contextlib.contextmanager
def vllms_own() -> Iterator[None]:
    """What runs in this block on this thread is vLLM's own: AKLR's aiter provider declines every aiter call and
    every route of the vLLM plugin stands aside. For a step a route hands back to vLLM whole, and for the side a
    route holds its kernels to. The provider's package, with every selector, is loaded when the first such
    block is entered, not with the hook."""
    from aklr.plugins.aiter.provider import declining

    with declining(), standing_aside():
        yield
