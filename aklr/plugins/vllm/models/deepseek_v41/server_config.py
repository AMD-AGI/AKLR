# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The checks of a server's config that AKLR's blocks of DeepSeek-V4.1 share."""

from typing import Any

import torch
from vllm.platforms import current_platform


def dtype_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where the model's dtype is not bfloat16."""
    dtype = vllm_config.model_config.dtype
    return [] if dtype == torch.bfloat16 else [f"the model's dtype is {dtype}, not bfloat16"]


def lora_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where LoRA is on: vLLM then wraps the linear layers."""
    return ["LoRA is on"] if vllm_config.lora_config is not None else []


def tensor_parallel_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where tensor parallel splits the weights of the tower's MLPs and of the aligner."""
    # As vLLM's is_vit_use_data_parallel decides: they are split unless the size is 1, the vision heads do not
    # divide by it, or --mm-encoder-tp-mode is data.
    size = vllm_config.parallel_config.tensor_parallel_size
    multimodal = vllm_config.model_config.multimodal_config
    whole_on_each_gpu = (
        size == 1
        or vllm_config.model_config.hf_config.vision_n_heads % size != 0
        or (multimodal is not None and multimodal.mm_encoder_tp_mode == "data")
    )
    return [] if whole_on_each_gpu else [f"the vision tower is split over tensor parallel size {size}"]


def mxfp8_linear_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons where a decoder layer's linears are not 32 x 32 MXFP8 on vLLM's tl.dot_scaled kernel."""
    # vLLM picks that kernel on a GPU of native MX (gfx95x) for a shape AITER has not tuned its own MXFP8
    # kernels for.
    quant_config = vllm_config.quant_config
    if quant_config is None or quant_config.get_name() != "deepseek_v4_fp8":
        return ["the quantization config is not DeepSeek-V4's fp8 (deepseek_v4_fp8)"]
    reasons = []
    if quant_config.weight_block_size != [32, 32]:
        reasons.append(f"the linears' fp8 blocks are {quant_config.weight_block_size}, not [32, 32]")
    if not quant_config.is_scale_e8m0:
        reasons.append(f"the expert_dtype is {quant_config.expert_dtype}, so the scales are not e8m0 (MXFP8)")
    if quant_config.ignored_layers:
        reasons.append("the quantization config leaves some layers unquantized")
    if not current_platform.supports_mx():
        reasons.append("the GPU has no native MX, so vLLM computes the linears in bfloat16")
    return reasons
