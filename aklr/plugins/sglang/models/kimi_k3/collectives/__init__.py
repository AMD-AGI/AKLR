# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's reduce-scatter and all-gather over the tensor-parallel group, each in one kernel that moves the rows
over peer memory, as they are or in an 8-bit wire format."""

from aklr.plugins.sglang.models.kimi_k3.collectives.api import kimi_k3_all_gather, kimi_k3_reduce_scatter

__all__ = ["kimi_k3_all_gather", "kimi_k3_reduce_scatter"]
