# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under DCP: each rank's local top-k candidates merged into the rows' global top-k, this
rank's KV rows of it packed over the rows (``akr_dsa.gather_merge``), in one kernel that exchanges over peer memory."""

from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.api import kimi_k3_dcp_topk_merge

__all__ = ["kimi_k3_dcp_topk_merge"]
