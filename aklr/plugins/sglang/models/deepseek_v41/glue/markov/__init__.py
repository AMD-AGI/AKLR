# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark draft's sampled Markov steps on gfx950 (``markov.hip``): a step's bias
GEMV, scores, Gumbel-max pick and the ranks' bests swapped in two launches, or every
step of a block in one launch of resident CTAs (``markov_sample_block``), every
rank's token alike without a collective."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
DIM = 256  # the Markov rank the kernels hold in registers
MAX_SEQUENCES = 4
BLOCK_ROWS = 64
# a sequence's 16 packet slots of 16 B (markov.hip's SLOTS)
EXCHANGE_BYTES = MAX_SEQUENCES * 16 * 16
# markov_sample_block's part slots past them: a 16 B packet a sequence and CTA
# (markov.hip's PART_POLLS x THREADS CTAs at most)
PART_BYTES = MAX_SEQUENCES * 1024 * 16


@functools.cache
def ops():
    """``torch.ops`` of ``markov.hip``, built at first use."""
    from aklr.plugins.sglang.monokernels.common.hip_ext import load

    sources = {p.name: p.read_text() for p in sorted(_HERE.glob("*.hip"))}
    return load("aklr_dsv41_markov", sources, "gfx950")


class Exchange:
    """One TP group's exchange: every rank's buffer address (int64 on the host), and
    the per-sequence call counters and last tokens (collective: every rank builds it
    together, ``group`` the gloo group)."""

    def __init__(self, group, rank: int, size: int, device: torch.device):
        from aklr.plugins.sglang.monokernels.common.peer import PeerBuffer

        self.rank, self.size = rank, size
        self._buffer = PeerBuffer(
            EXCHANGE_BYTES + PART_BYTES, group, rank, size, device
        )
        self._buffer.bytes.zero_()
        self.peers = self._buffer.addresses.cpu()
        # this rank's part slots (uncached, as the exchange's)
        self.part = self._buffer.bytes[EXCHANGE_BYTES:]
        self.calls = torch.zeros(MAX_SEQUENCES, dtype=torch.int32, device=device)
        self.tok = torch.zeros(MAX_SEQUENCES, dtype=torch.int64, device=device)

    def close(self) -> None:
        self._buffer.close()


def blocks(width: int) -> int:
    return -(-width // BLOCK_ROWS)
