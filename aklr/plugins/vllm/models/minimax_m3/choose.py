# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How the kernel of a block that several GPUs compute together is picked: the same one on every GPU
(choose_kernel).

glm53/mono/choose.py picks a step's kernels when the server starts, and raises where one is missing. A block
may have no kernel for a call: vLLM's code then runs it, so the pick is made at the call.
"""

from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import in_the_same_node_as

from aklr.core.logger import logger
from aklr.core.operator import DistOperator
from aklr.core.runtime import Choice, select
from aklr.core.runtime.table import read_table

# whether the GPUs are of one host and every one has the operator's same kernels
_is_alike: dict[type[DistOperator], bool] = {}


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
    if parallel.prefill_context_parallel_size != 1:
        reasons.append("prefill context parallel is on")
    return reasons


def choose_kernel(operator: type[DistOperator], inputs: tuple[Any, ...]) -> Choice | None:
    """select's pick for a call every GPU of the server makes at once, None on all of them where they would
    not pick alike, or are not of one host: the kernels share memory between the GPUs.

    WORKAROUND: select picks for its own GPU, and these kernels wait for the other GPUs: one GPU left out, or
    on another kernel, hangs them all. The pick follows from the call, which is alike on every GPU, and from
    the kernels with results there. So the GPUs compare those, once an operator. To go once select does this
    for a DistOperator.
    """
    if torch.compiler.is_compiling():  # select picks nothing then, and the GPUs' exchange is not to be traced
        return None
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
        on_one_host = all(in_the_same_node_as(group.cpu_group))
        _is_alike[operator] = on_one_host and all(other == mine for other in of_ranks)
        if not _is_alike[operator]:
            reason = "have different kernels or results" if on_one_host else "are not of one host"
            logger.warning("%s is not used: the GPUs of the server %s", operator.name, reason)
    if not _is_alike[operator]:
        return None
    return select(operator, inputs, {})
