# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs without AKLR: muse_spark_moe's baseline (fused_rmsnorm_expand, then aiter's fused_moe on
the paired routes), whose per-route result, zeros on the other ranks' routes, vLLM hands to its finalize as the
route buffer. Nothing is copied into routed and no route slots are computed: vLLM does neither, so the timed call
does neither."""

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.muse_spark.baseline import MuseSparkMoeBaseline

__all__ = ["MuseSparkMoeOwnedBaseline"]


class MuseSparkMoeOwnedBaseline(OpBaseline):
    def baseline(self, *, routed, route_slots=None, **call):
        """vLLM's experts on the call, timed as vLLM runs them; none of the op's outputs: vLLM has no route slots,
        and its route buffer is fused_moe's own result, not ``routed``."""
        MuseSparkMoeBaseline().baseline(**call)
        return {}
