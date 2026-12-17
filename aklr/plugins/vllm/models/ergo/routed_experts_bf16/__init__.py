# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on one expert-parallel rank on bf16 rows (the stock router's), quantized to MXFP8 in the op:
then ``routed_experts``' math."""

from aklr.plugins.vllm.models.ergo.routed_experts_bf16.api import ergo_routed_experts_bf16

__all__ = ["ergo_routed_experts_bf16"]
