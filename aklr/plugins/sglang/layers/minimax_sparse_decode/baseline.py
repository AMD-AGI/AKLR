# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on ROCm for minimax_sparse_decode: flash_decode_with_gqa_share_sparse on a bf16 query
and an fp8 (or bf16) KV pool, as MiniMax-M3's decode calls it (no sink, no sm_scale, unit scales, no HiSparse,
no output quantization) at sglang's default page size on ROCm, 1: the Triton split-K kernel, which gathers each
position's slot, then its merge kernel."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxSparseDecodeBaseline"]


class MinimaxSparseDecodeBaseline(OpBaseline):
    def baseline(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, topk_indices, seq_lens, block_size=128,
        output=None,
    ):  # fmt: skip
        """flash_decode_with_gqa_share_sparse with the call's pool, table, rows and top-k."""
        from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
            flash_decode_with_gqa_share_sparse,
        )

        attended = flash_decode_with_gqa_share_sparse(
            q=q,
            sink=None,
            k_cache=k_cache,
            v_cache=v_cache,
            req_to_token=req_to_token,
            seq_lens=seq_lens,
            slot_ids=req_pool_indices,
            block_size=block_size,
            topk_idx=topk_indices,
            page_size=1,
        )
        return {"output": attended}
