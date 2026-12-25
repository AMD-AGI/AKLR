# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA attention: the indexer's block selection and the sparse attend over it (vLLM's
``MiniMaxM3SparseAttention._run_attention``)."""

from aklr.plugins.vllm.models.minimax_m3.msa.api import minimax_m3_msa_decode, minimax_m3_msa_prefill

__all__ = ["minimax_m3_msa_decode", "minimax_m3_msa_prefill"]
