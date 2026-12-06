# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer metadata of a decode step, staged for the full CUDA graph (vLLM's
``DeepseekV32IndexerMetadataBuilder.build`` as ``models/kimi_k3/common/dsa_cache.py`` calls it)."""

from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta.api import kimi_k3_indexer_decode_meta

__all__ = ["kimi_k3_indexer_decode_meta"]
