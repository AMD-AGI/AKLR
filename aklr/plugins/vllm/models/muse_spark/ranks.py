# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What Muse Spark's blocks that several GPUs compute together share: the same kernel picked on every GPU, and
the check that no GPU gave up waiting for another inside a kernel.
"""

import sys
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group

from aklr.core.kernel import Kernel, build
from aklr.core.logger import logger
from aklr.core.operator import DistOperator
from aklr.core.runtime import Choice, select
from aklr.core.runtime.table import read_table

_is_alike: dict[type[DistOperator], bool] = {}  # whether every GPU has the operator's same kernels
_watches: dict[str, "_Watch"] = {}  # by the kernel's code hash


def tp_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons why the GPUs of a server of this config do not compute together, none where they do. A kernel's
    GPUs are those of torch.distributed's default group, which is then the tensor parallel group.
    """
    parallel = vllm_config.parallel_config
    reasons = []
    if parallel.tensor_parallel_size == 1:
        reasons.append("tensor parallel is off")
    if parallel.pipeline_parallel_size != 1:
        reasons.append("pipeline parallel is on")
    if parallel.data_parallel_size != 1:
        reasons.append("data parallel is on")
    return reasons


def select_on_every_rank(operator: type[DistOperator], inputs: tuple[Any, ...]) -> Choice | None:
    """select's pick for a call every GPU of the server makes at once, None on all of them where they would
    not pick alike.

    WORKAROUND: select picks for its own GPU, and these kernels wait for the other GPUs: one GPU left out, or
    on another kernel, hangs them all. The pick follows from the call, which is alike on every GPU, and from
    the kernels with results there. So the GPUs compare those, once an operator. To go once select does this
    for a DistOperator.
    """
    if operator not in _is_alike:
        if torch.cuda.is_current_stream_capturing():  # select picks nothing new in a capture either
            return None
        device = next(value.device for value in inputs if isinstance(value, torch.Tensor) and value.is_cuda)
        mine = [
            (row.kernel.code_hash(), str(row.workload), row.speedup) for row in read_table(operator, device)
        ]
        group = get_tp_group()
        of_ranks: list[Any] = [None] * group.world_size
        dist.all_gather_object(of_ranks, mine, group=group.cpu_group)
        _is_alike[operator] = all(other == mine for other in of_ranks)
        if not _is_alike[operator]:
            logger.warning(
                "%s is not used: the GPUs of the server have different kernels or results", operator.name
            )
    if not _is_alike[operator]:
        return None
    choice = select(operator, inputs, {})
    if choice is not None:
        code_hash = choice.kernel.code_hash()
        if code_hash not in _watches:
            _watches[code_hash] = _Watch(choice.kernel)
    return choice


def raise_if_a_wait_gave_up() -> None:
    """Raises if in an earlier step a kernel gave up waiting for another GPU, which leaves its output made of
    stale data. To be called once a step after its kernels are launched. As vLLM's own kernels check theirs
    (MuseSparkMono.poll_health), it never waits for the GPU: it reads what the last copy of the kernel's flag
    brought and starts the next, so it raises a step or a few after the wait gave up.
    """
    if _watches and not torch.cuda.is_current_stream_capturing():
        for watch in _watches.values():
            watch.poll()


class _Watch:
    """The flag a kernel sets on every GPU when a wait inside it gives up on one."""

    def __init__(self, kernel: Kernel) -> None:
        self._kernel = kernel
        self._runtime = _runtime_of(kernel)
        self._flag: torch.Tensor | None = None  # where the copies land, in pinned memory
        self._copied: torch.cuda.Event | None = None  # of the copy under way

    def poll(self) -> None:
        if self._runtime is None or not self._runtime.GROUPS:  # it waits for no GPU, or has not run
            return
        if self._flag is None:
            self._flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        if self._copied is not None:
            if not self._copied.query():
                return
            if self._flag.item():
                raise RuntimeError(
                    f"kernel {self._kernel.id} of {self._kernel.operator}: a GPU gave up waiting for"
                    " another inside the kernel, so the outputs since are wrong"
                )
        group = next(iter(self._runtime.GROUPS.values()))  # a process has one GPU
        group.hip.copy_word(self._flag, group.failed_word, torch.cuda.current_stream().cuda_stream)
        self._copied = torch.cuda.Event()
        self._copied.record()


def _runtime_of(kernel: Kernel) -> ModuleType | None:
    """The kernel's runtime.py, where its sources have one: it holds the memory the GPUs share."""
    entry = sys.modules[build(kernel).__module__]
    return getattr(entry, "runtime", None)
