# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``shard_argmax.hip``: ``dspark_verify_logits.shard_argmax`` in one launch on gfx950, the ranks' bests
swapped through peer buffers in place of the partial, all-gather and finish launches."""

from __future__ import annotations

import functools
import logging
import socket
from pathlib import Path

import torch

_LOGGER = logging.getLogger(__name__)
_HERE = Path(__file__).resolve().parent
MAX_ROWS = 512
MAX_TP = 8
# a row's packets: two halves by call parity, a rank's 16 B slot in each (shard_argmax.hip)
EXCHANGE_BYTES = MAX_ROWS * 2 * MAX_TP * 16
DEADLINE_S = 60.0


@functools.cache
def ops():
    """``torch.ops`` of ``shard_argmax.hip``, built at first use."""
    from aklr.plugins.sglang.monokernels.common.hip_ext import load

    return load(
        "aklr_dspark_shard_argmax", {"shard_argmax.hip": (_HERE / "shard_argmax.hip").read_text()}, "gfx950"
    )


def usable(device: torch.device, size: int) -> bool:
    """Whether the one launch serves a TP group of ``size`` ranks on ``device``."""
    if not torch.version.hip or torch.device(device).type != "cuda" or not 1 < size <= MAX_TP:
        return False
    return getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0] == "gfx950"


def exchange(group, rank: int, size: int, device: torch.device) -> Exchange | None:
    """The TP group's ``Exchange``, or None on every rank where any rank cannot take it (not ``usable``, the
    extension does not build, ranks on more than one host, the peer handshake fails). Collective: every rank of
    ``group`` (the gloo group) calls it together, outside a capture."""
    import torch.distributed as dist

    from aklr.plugins.sglang.monokernels.common.peer import PeerMemoryError

    ready = usable(device, size)
    if ready:
        try:
            ops()
        except Exception:
            _LOGGER.exception("aklr: shard_argmax.hip did not build, the verify argmax runs SGLang's gather")
            ready = False
    ranks: list = [None] * size
    dist.all_gather_object(ranks, (socket.gethostname(), ready), group=group)
    if not all(ok for _, ok in ranks) or len({host for host, _ in ranks}) != 1:
        return None
    try:
        return Exchange(group, rank, size, device)
    except PeerMemoryError:
        _LOGGER.exception(
            "aklr: the shard_argmax exchange did not open, the verify argmax runs SGLang's gather"
        )
        return None


class Exchange:
    """One TP group's exchange: every rank's buffer address (int64 on the host) and the per-row call
    counters (collective: every rank builds it together, ``group`` the gloo group)."""

    def __init__(self, group, rank: int, size: int, device: torch.device):
        from aklr.plugins.sglang.monokernels.common.peer import PeerBuffer

        self.rank, self.size = rank, size
        self._buffer = PeerBuffer(EXCHANGE_BYTES, group, rank, size, device)
        self._buffer.bytes.zero_()
        self.peers = self._buffer.addresses.cpu()
        self.calls = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)

    def argmax(self, shard, *, valid: int, start: int):
        """The row argmax of every rank's ``shard`` (int64 [rows])."""
        out = torch.empty(shard.shape[0], dtype=torch.int64, device=shard.device)
        ops().shard_argmax(shard, valid, start, out, self.calls, self.peers, self.rank, DEADLINE_S)
        return out

    def takes(self, shard) -> bool:
        return (
            shard.dtype == torch.bfloat16
            and 1 <= shard.shape[0] <= MAX_ROWS
            and shard.stride(1) == 1
            and shard.stride(0) % 8 == 0
            and shard.data_ptr() % 16 == 0
        )
