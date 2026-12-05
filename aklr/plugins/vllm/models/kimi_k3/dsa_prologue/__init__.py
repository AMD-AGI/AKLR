# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode prologue (vLLM's ``models/kimi_k3/amd/dsa.py``, ``_ms_prologue``): the q and kv RMS norms of
the extended qkv_a projection, the KV insert and the index key's LayerNorm, one launch for vLLM's four; the key's
store goes with the index's query preparation (``kimi_k3_fp4_indexer_decode_prep``)."""

from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.api import kimi_k3_dsa_prologue

__all__ = ["kimi_k3_dsa_prologue"]
