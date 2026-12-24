# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class PaFwdBaseline(Baseline):
    """aiter's pa_fwd_asm, without the output buffer its op leaves out."""

    def run(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables_stride0: int,
        max_qlen: int = 1,
        K_QScale: torch.Tensor | None = None,
        V_QScale: torch.Tensor | None = None,
        qo_indptr: torch.Tensor | None = None,
        high_precision: int | None = 1,
    ) -> torch.Tensor:
        from aiter.ops.attention import pa_fwd_asm  # on use: AKLR also loads without aiter

        return pa_fwd_asm(
            Q,
            K,
            V,
            block_tables,
            context_lens,
            block_tables_stride0,
            max_qlen,
            K_QScale,
            V_QScale,
            qo_indptr=qo_indptr,
            high_precision=high_precision,
        )


class MlaPrefillPsBaseline(Baseline):
    """aiter's mla_prefill_ps_asm_fwd."""

    def run(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_page_indices: torch.Tensor,
        work_indptr: torch.Tensor | None,
        work_info_set: torch.Tensor | None,
        max_seqlen_q: int,
        softmax_scale: float,
        is_causal: bool,
        splitData: torch.Tensor,
        splitLse: torch.Tensor,
        output: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
    ) -> None:
        from aiter.ops.attention import mla_prefill_ps_asm_fwd  # on use: AKLR also loads without aiter

        mla_prefill_ps_asm_fwd(
            Q,
            K,
            V,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            work_indptr,
            work_info_set,
            max_seqlen_q,
            softmax_scale,
            is_causal,
            splitData,
            splitLse,
            output,
            q_scale,
            k_scale,
            v_scale,
        )


class MlaReduceBaseline(Baseline):
    """aiter's mla_reduce_v1."""

    def run(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        reduce_indptr: torch.Tensor,
        reduce_final_map: torch.Tensor | None,
        reduce_partial_map: torch.Tensor,
        max_seqlen_q: int,
        num_kv_splits: int,
        final_output: torch.Tensor,
        final_lse: torch.Tensor | None = None,
    ) -> None:
        from aiter.ops.attention import mla_reduce_v1  # on use: AKLR also loads without aiter

        mla_reduce_v1(
            partial_output,
            partial_lse,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
            max_seqlen_q,
            num_kv_splits,
            final_output,
            final_lse,
        )
