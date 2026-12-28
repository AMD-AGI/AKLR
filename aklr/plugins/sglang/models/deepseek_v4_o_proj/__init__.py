# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's attention output projection on SGLang's gfx950 path (``MQALayer._project_wo_a``'s fused
inverse-RoPE branch, then ``_project_wo_b``'s wo_b on aiter's MXFP8 GEMM): the inverse RoPE with wo_a's MXFP8
quantization, the wo_a batched GEMM, wo_b's MXFP8 quantization and the wo_b GEMM, in one op, before the all-reduce."""

from aklr.plugins.sglang.models.deepseek_v4_o_proj.api import deepseek_v4_o_proj

__all__ = ["deepseek_v4_o_proj"]
