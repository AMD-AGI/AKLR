# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's attention residual on a tensor-parallel partial: the all-reduce of the layer output before it, in the
same launch."""

from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce.api import (
    kimi_k3_attn_res_all_reduce,
    kimi_k3_attn_res_all_reduce_fp8,
)

__all__ = ["kimi_k3_attn_res_all_reduce", "kimi_k3_attn_res_all_reduce_fp8"]
