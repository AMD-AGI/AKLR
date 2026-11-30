# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer before a decode step's scores, with an MXFP4 index cache (vLLM's ``models/kimi_k3/amd/dsa.py``,
``_fp4_indexer``): the key store, the top-k reset and the query quantization."""

from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.api import kimi_k3_fp4_indexer_decode_prep

__all__ = ["kimi_k3_fp4_indexer_decode_prep"]
