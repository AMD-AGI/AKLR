# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM serves today for these rows: ``amd_kernels``' ``verify_fp8kv`` (route
``attn_verify_fp8kv``), called as ``ErgoAttentionKernels.decode`` calls it."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoVerifyFp8kvBaseline"]


class ErgoVerifyFp8kvBaseline(OpBaseline):
    def baseline(
        self, *, q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, output=None
    ):
        """amd_kernels' launches for these rows (into a buffer of its own when none is given)."""
        output = torch.empty_like(q) if output is None else output
        from amd_kernels.attention import verify_fp8kv

        verify_fp8kv(q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, output)
        return {}
