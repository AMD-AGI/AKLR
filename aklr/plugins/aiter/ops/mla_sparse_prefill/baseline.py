# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class MlaSparsePrefillBaseline(Baseline):
    """Run the allocating form of aiter's BF16 sparse prefill."""

    def run(
        self,
        q: torch.Tensor,
        unified_kv: torch.Tensor,
        kv_indices_prefix: torch.Tensor,
        kv_indptr_prefix: torch.Tensor,
        kv: torch.Tensor,
        kv_indices_extend: torch.Tensor,
        kv_indptr_extend: torch.Tensor,
        attn_sink: torch.Tensor | None,
        softmax_scale: float,
        num_kv_splits: int | None = None,
    ) -> torch.Tensor:
        from aiter.ops.mla_sparse_prefill import mla_sparse_prefill

        return mla_sparse_prefill(
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            softmax_scale,
            num_kv_splits=num_kv_splits,
        )


class MlaSparsePrefillV4Baseline(Baseline):
    """Run the aiter op shared by the FP8 opus entry and MLA v4 sparse prefill."""

    def run(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        unified_kv_nope: torch.Tensor,
        unified_kv_rope: torch.Tensor,
        kv_indices_prefix: torch.Tensor,
        kv_indptr_prefix: torch.Tensor,
        kv_nope: torch.Tensor,
        kv_rope: torch.Tensor,
        kv_indices_extend: torch.Tensor,
        kv_indptr_extend: torch.Tensor,
        attn_sink: torch.Tensor | None,
        softmax_scale: float,
        out: torch.Tensor | None = None,
        num_kv_splits: int | None = None,
    ) -> torch.Tensor:
        from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v4

        return mla_sparse_prefill_v4(
            q_nope,
            q_rope,
            unified_kv_nope,
            unified_kv_rope,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv_nope,
            kv_rope,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            softmax_scale,
            out,
            num_kv_splits,
        )
