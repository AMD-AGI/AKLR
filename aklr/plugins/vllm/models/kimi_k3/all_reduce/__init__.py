# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's all-reduce over the tensor-parallel group in one kernel that moves the rows over peer memory, as they
are or in an 8-bit wire format."""

from aklr.plugins.vllm.models.kimi_k3.all_reduce.api import kimi_k3_all_reduce

__all__ = ["kimi_k3_all_reduce"]
