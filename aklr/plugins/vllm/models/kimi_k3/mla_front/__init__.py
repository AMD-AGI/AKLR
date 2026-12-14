# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's MLA layer front under decode context parallelism in vLLM's layer route: the attention residual, the
projections, the norms, the absorb and the packed fp8 query of every rank's heads in one kernel over peer memory."""

from aklr.plugins.vllm.models.kimi_k3.mla_front.api import kimi_k3_mla_front

__all__ = ["kimi_k3_mla_front"]
