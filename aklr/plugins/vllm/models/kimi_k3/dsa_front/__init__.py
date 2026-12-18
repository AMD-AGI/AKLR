# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA layer front under decode context parallelism in vLLM's layer route: the attention residual, the
projections, the norms, the absorb, the bf16 query of every rank's heads over peer memory, and the indexer's two
inputs in one kernel."""

from aklr.plugins.vllm.models.kimi_k3.dsa_front.api import kimi_k3_dsa_front

__all__ = ["kimi_k3_dsa_front"]
