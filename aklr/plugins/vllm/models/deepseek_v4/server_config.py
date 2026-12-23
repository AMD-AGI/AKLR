# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The checks of a server's config that AKLR's blocks of DeepSeek-V4 share: those of the vision tower
(vision/) and those of the decoder layers (layers/). Each gives the reasons a server is not supported, none
for one that is.
"""

from typing import Any

import torch
from vllm.platforms.rocm import on_gfx1250


def dtype_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where the model's dtype, which vLLM casts the vision tower and the aligner to and the
    decoder layers compute in, is not bfloat16.
    """
    dtype = vllm_config.model_config.dtype
    return [] if dtype == torch.bfloat16 else [f"the model's dtype is {dtype}, not bfloat16"]


def lora_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where LoRA is on: vLLM then wraps the tower's and the aligner's linear layers, whose own
    weights are all a block reads.
    """
    return ["LoRA is on"] if vllm_config.lora_config is not None else []


def tensor_parallel_disable_reasons(vllm_config: Any) -> list[str]:
    """A reason where the weights of the tower's MLPs and of the aligner are split over the GPUs of tensor
    parallel. As vLLM's is_vit_use_data_parallel decides, they are unless the size is 1, the vision heads
    do not divide by it, or --mm-encoder-tp-mode is data.
    """
    size = vllm_config.parallel_config.tensor_parallel_size
    multimodal = vllm_config.model_config.multimodal_config
    whole_on_each_gpu = (
        size == 1
        or vllm_config.model_config.hf_config.vision_n_heads % size != 0
        or (multimodal is not None and multimodal.mm_encoder_tp_mode == "data")
    )
    return [] if whole_on_each_gpu else [f"the vision tower is split over tensor parallel size {size}"]


def fp8_linear_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons where a decoder layer's linears are not block-128 fp8 as vLLM keeps them on a GPU of
    aiter's linear kernel: the checkpoint's fp8 under DeepseekV4FP8Config, quantized per 128 x 128 block
    with dynamic inputs, none of its layers left unquantized, on a GPU other than gfx1250, where aiter's
    kernel preshuffles each weight.
    """
    quant_config = vllm_config.quant_config
    if quant_config is None or quant_config.get_name() != "deepseek_v4_fp8":
        return ["the quantization config is not DeepSeek-V4's fp8 (deepseek_v4_fp8)"]
    reasons = []
    if quant_config.weight_block_size != [128, 128]:
        reasons.append(f"the linears' fp8 blocks are {quant_config.weight_block_size}, not [128, 128]")
    if not quant_config.is_checkpoint_fp8_serialized:
        reasons.append("the checkpoint's linears are not fp8")
    if quant_config.activation_scheme != "dynamic":
        reasons.append(f"the linears' inputs are quantized {quant_config.activation_scheme}, not dynamic")
    if quant_config.ignored_layers:
        reasons.append("the quantization config leaves some layers unquantized")
    if on_gfx1250():
        reasons.append("the GPU is gfx1250, where aiter's linear kernel preshuffles each fp8 weight")
    return reasons
