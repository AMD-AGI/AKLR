# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The card a campaign works on: kept while free, left for a free card of the pool, waited for until a stop."""

from __future__ import annotations

import asyncio

from kernelforge.utils.gpu import GpuChoice, free_card


def _pick(free: dict[str, bool], current: str = "0", should_stop=lambda: False):
    waits: list[list[str]] = []
    card = asyncio.run(
        free_card(
            GpuChoice(gpu="0", pool=("0", "1"), poll_sec=0),
            current,
            on_wait=waits.append,
            probe=lambda threshold: free,
            should_stop=should_stop,
        )
    )
    return card, waits


def test_a_taken_card_is_left_for_a_free_card_of_the_pool():
    assert _pick({"0": False, "1": True}) == ("1", [])
    assert _pick({"0": True, "1": True}) == ("0", [])


def test_a_stop_ends_the_wait_for_a_card():
    polls = iter([False, False, True])
    card, waits = _pick({"0": False, "1": False}, should_stop=lambda: next(polls))
    assert card is None and waits == [["0", "1"]]
