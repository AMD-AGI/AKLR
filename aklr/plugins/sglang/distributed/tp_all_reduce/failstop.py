# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fail-stop of tp_all_reduce's kernels: a rank whose in-kernel wait gives up sets its own ``health[0]`` and goes
on, so the rows it summed are not the sum. After each served call (``check``) every rank of the group votes, over
the group's CPU group, on the latest copy of its watched groups' words that has reached pinned host memory, and
where any rank's word was set every rank raises; then, once that copy has landed, the rank queues the next one
behind this call's launches. The host never waits for the device here: a copy still in flight is voted on as the
last one that landed, and the words are sticky, so a failure is seen at a later call (a forward's last calls
can leave before it). Every rank of a group makes the same calls, so the votes pair up."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

__all__ = ["WATCHES", "check", "watch"]

# by (group name, device): this rank's give-up words (health[0]) of the kernel groups watched there
WATCHES: dict[tuple[str, torch.device], _FailedWords] = {}


def watch(group: Any, name: str, device: torch.device) -> None:
    """Vote on ``group.health[0]`` at every ``check`` of the group ``name`` on ``device`` from now on."""
    WATCHES.setdefault((name, device), _FailedWords(device)).groups.append(group)


def check(name: str, device: torch.device, cpu_group: Any) -> None:
    """After a served call's launches on ``device``, on every rank of the group ``name`` (``cpu_group`` its CPU
    group, None for a group of one process): raise on every rank where any rank's wait gave up in a call whose
    words have reached the host; else queue the next copy. Nothing without a watched group."""
    words = WATCHES.get((name, device))
    if words is None:
        return
    vote = torch.tensor([words.landed()], dtype=torch.int32)
    if cpu_group is not None:
        dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=cpu_group)
    if int(vote[0]):
        raise RuntimeError(
            "tp_all_reduce: a rank's in-kernel wait gave up (its health[0] is set), so a sum is wrong; stopping every "
            "rank of the group (AKLR_DISABLE=tp_all_reduce@1.0 runs SGLang's all-reduce)"
        )
    words.queue()


class _FailedWords:
    """A rank's give-up words of the groups watched on a device, copied to pinned host memory behind a call's
    launches; ``landed`` reads the last copy that has reached the host without waiting for one in flight."""

    def __init__(self, device: torch.device) -> None:
        self.groups: list[Any] = []
        self.cuda = device.type == "cuda"
        self.host: torch.Tensor | None = None
        self.copied = torch.cuda.Event() if self.cuda else None
        self.pending = False
        self.seen = 0

    def landed(self) -> int:
        if self.pending and (self.copied is None or self.copied.query()):
            self.pending = False
            self.seen = max(self.seen, int(self.host.max()))
        return self.seen

    def queue(self) -> None:
        if self.pending:
            return
        if self.host is None or len(self.host) != len(self.groups):
            self.host = torch.zeros(len(self.groups), dtype=torch.int32, pin_memory=self.cuda)
        for i, group in enumerate(self.groups):
            self.host[i : i + 1].copy_(group.health[:1], non_blocking=True)
        if self.copied is not None:
            self.copied.record()
        self.pending = True
