# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's MoE router GEMM and its sqrtsoftplus top-k with the shared experts fused, as one op, and its
routes from sglang's ``deepseek_v2_hip_moe.forward_gate`` and ``TopK.forward_cuda``."""

from aklr.plugins.sglang.layers.dsv4_router_gate.api import deepseek_v4_router_gate

__all__ = ["deepseek_v4_router_gate"]
