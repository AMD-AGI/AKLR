# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fail-stop of Kimi-K3's MoE tail collectives in sglang (kimi_k3_reduce_scatter, kimi_k3_all_gather): a rank
whose in-kernel wait gives up sets its own ``health[0]`` (this rank's wait gave up) and goes on, so the rows it
moved are not the sums and the other ranks need not have seen anything in theirs. So after each tail call
(``check``), every rank waits for the copy of its groups' ``health[0]`` the call before queued to pinned host memory
behind that call's launches, the ranks vote on them over the TP group's CPU group, and where any rank's word was set
every rank raises; else the rank queues the next copy behind this call's launches. The rank whose wait gives up
first always sets its own word, so the vote sees every failure.

A wait that gave up in one call stops every rank at the next, inside the same forward unless it was the forward's
last tail call, so the tokens of a forward that read such rows leave the server only in that case. A rank that
raised alone would leave the others waiting in their next collective. Every rank calls the tail alike (a prefill
batch is the TP group's), so the votes pair up. The host runs at most a call ahead of the device here: the wait is
for the launches of the call before, while this call's are queued."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

__all__ = ["WATCHES", "check", "watch"]

# by device: this rank's give-up words (health[0]) of the groups watched on it
WATCHES: dict[torch.device, _FailedWords] = {}


def watch(group: Any, device: torch.device) -> None:
    """Vote on ``group.health[0]``, set where this rank's wait in ``group``'s kernels gave up, at every ``check``
    on ``device`` from now on."""
    WATCHES.setdefault(device, _FailedWords(device)).groups.append(group)


def check(device: torch.device, cpu_group: Any) -> None:
    """After a tail call's launches on ``device``, on every rank of the TP group (``cpu_group`` its CPU group):
    raise on every rank where any rank's wait gave up in the call before or earlier; else queue the copy the
    next check votes on. Nothing inside a graph capture (no host call there) or without a watched group."""
    words = WATCHES.get(device)
    if words is None or torch.cuda.is_current_stream_capturing():
        return
    vote = torch.tensor([words.last()], dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=cpu_group)
    if int(vote[0]):
        raise RuntimeError(
            "Kimi-K3 MoE tail on rows: a TP rank's kimi_k3_reduce_scatter / kimi_k3_all_gather gave up an in-kernel "
            "wait (its health[0] is set); stopping every rank (AKLR_DISABLE=kimi_k3_reduce_scatter@1.0,"
            "kimi_k3_all_gather@1.0 runs sglang's all-reduce)"
        )
    words.queue()


class _FailedWords:
    """A rank's give-up words (``health[0]``) of the groups watched on a device, copied to pinned host memory behind
    a call's launches; ``last`` waits for the last copy. The words are sticky, so a copy never reads them clearer than the
    launches before it left them."""

    def __init__(self, device: torch.device) -> None:
        self.groups: list[Any] = []
        self.cuda = device.type == "cuda"
        self.host: torch.Tensor | None = None
        self.copied = torch.cuda.Event(blocking=True) if self.cuda else None

    def last(self) -> int:
        if self.host is None:
            return 0
        if self.copied is not None:
            self.copied.synchronize()
        return int(self.host.max())

    def queue(self) -> None:
        if self.host is None or len(self.host) != len(self.groups):
            self.host = torch.zeros(len(self.groups), dtype=torch.int32, pin_memory=self.cuda)
        for i, group in enumerate(self.groups):
            self.host[i : i + 1].copy_(group.health[:1], non_blocking=True)
        if self.copied is not None:
            self.copied.record()
