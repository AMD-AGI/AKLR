# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class FlashAttnVarlenBaseline(Baseline):
    """aiter's flash_attn_varlen_func."""

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        min_seqlen_q: int | None = 0,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = 0.0,
        causal: bool = False,
        window_size: tuple[int, ...] = (-1, -1, 0),
        bias: torch.Tensor | None = None,
        alibi_slopes: torch.Tensor | None = None,
        deterministic: bool = False,
        return_lse: bool = False,
        return_attn_probs: bool = False,
        how_v3_bf16_cvt: int | None = 1,
        block_table: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        cu_seqlens_q_padded: torch.Tensor | None = None,
        cu_seqlens_k_padded: torch.Tensor | None = None,
        sink_ptr: torch.Tensor | None = None,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without aiter
        from aiter.ops.mha import flash_attn_varlen_func

        if alibi_slopes is not None:  # aiter takes a row a sequence, no fewer and no more
            sequences = cu_seqlens_q.shape[0] - 1
            alibi_slopes = alibi_slopes[:sequences].expand(sequences, -1)
        q_descale, k_descale, v_descale = (
            descale.flatten() if descale is not None and descale.numel() == 1 else descale
            for descale in (q_descale, k_descale, v_descale)
        )
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q,
            dropout_p,
            softmax_scale,
            logits_soft_cap,
            causal,
            window_size,
            bias,
            alibi_slopes,
            deterministic,
            return_lse,
            return_attn_probs,
            how_v3_bf16_cvt,
            block_table,
            out,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
            sink_ptr,
            q_descale,
            k_descale,
            v_descale,
        )
