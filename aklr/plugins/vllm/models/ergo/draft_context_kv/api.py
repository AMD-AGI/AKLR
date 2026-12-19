# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft context K / V's api; its vLLM route is ``context_kv``."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.ergo.draft_context_kv.contract import ERGO_DRAFT_CONTEXT_KV

__all__ = ["ergo_draft_context_kv"]


@api(ERGO_DRAFT_CONTEXT_KV)
def ergo_draft_context_kv(
    states,
    norm_weight,
    kv_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    kv_cache0,
    kv_cache1,
    kv_cache2,
    kv_cache3,
    kv_cache4,
    eps=1e-12,
    kv=None,
): ...
