# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The checks of a server's config that AKLR's classes for GLM-5.3 share: the MoEs' (layers/moe/layer.py)
and the mono kernel's (mono/spec.py). Each gives the reasons a server is not supported, none for one that
is.
"""

from typing import Any

FP8_BLOCK = [128, 128]  # the rows and columns a scale of an fp8 weight covers, as vLLM's Fp8Config has it


def tensor_parallel_disable_reasons(vllm_config: Any, sizes: tuple[int, ...]) -> list[str]:
    """A reason where the tensor parallel size is none of sizes."""
    size = vllm_config.parallel_config.tensor_parallel_size
    if size in sizes:
        return []
    return [f"tensor parallel size {size} is not {' or '.join(str(one) for one in sizes)}"]


def expert_parallel_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where expert parallel is on."""
    return ["expert parallel is on"] if vllm_config.parallel_config.enable_expert_parallel else []


def routed_experts_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where the server returns the routed experts: vLLM's MoE hands them to a callback of its
    router, and AKLR's kernels do not give them.
    """
    if vllm_config.aux_output_config.enable_return_routed_experts:
        return ["the routed experts are returned (enable_return_routed_experts)"]
    return []


def fp8_weights_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where the weights are not fp8 with a scale per FP8_BLOCK."""
    quant = vllm_config.quant_config
    if quant is None:
        return ["the weights are not quantized, fp8 is required"]
    if quant.get_name() != "fp8":
        return [f"the weights are {quant.get_name()}, fp8 is required"]
    if quant.weight_block_size != FP8_BLOCK:
        return [f"the fp8 weights' block size is {quant.weight_block_size}, not {FP8_BLOCK}"]
    return []
