# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention core on vLLM: the new tokens' QK-norm, RoPE and KV-cache insert (vLLM's
``fused_muse_spark_qknorm_rope_kv_insert``) and their attention over the paged cache, one op."""

from aklr.plugins.vllm.models.muse_spark.attn_core.api import muse_spark_attn_core

__all__ = ["muse_spark_attn_core"]
