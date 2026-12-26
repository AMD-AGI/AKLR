# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The all-reduces of the latent MoE of Kimi-K3 in a long prefill step on AMD GPUs, by AKLR where it has a
kernel. layers/latent_moe_tail calls it.
"""

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce

from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel
from aklr.plugins.vllm.models.kimi_k3.layers.all_reduce.operator import KimiK3AllReduce


def all_reduce(rows: torch.Tensor) -> torch.Tensor:
    """vLLM's tensor_model_parallel_all_reduce."""
    # a kernel's GPUs are those of torch.distributed's default group
    if 1 < get_tp_group().world_size == dist.get_world_size() and rows.is_contiguous():
        # WORKAROUND: select, not a dispatcher: every GPU must pick alike. To go once select picks for all the
        # GPUs of a DistOperator.
        choice = choose_kernel(KimiK3AllReduce, (rows,))
        if choice is not None:
            return choice.run(rows)  # type: ignore[no-any-return]  # Any
    return tensor_model_parallel_all_reduce(rows)  # type: ignore[no-any-return]  # vLLM's
