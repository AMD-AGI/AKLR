# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The bf16 projections of Ergo's prefill steps that a TP rank runs as [m, 1024] x [1024, 8192] on vLLM's stock GEMM:
the attention's wo (``ErgoAttentionKernels.wo_proj`` past its skinny rows) and the shared expert's down projection
(``ErgoMoE._shared_partial``), one op whose rows take any size."""

from aklr.plugins.vllm.models.ergo.attn_proj_prefill.api import ergo_attn_proj_prefill

__all__ = ["ergo_attn_proj_prefill"]
