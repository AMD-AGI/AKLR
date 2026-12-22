# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class MhcPreBaseline(Baseline):
    """aiter's standalone mHC pre."""

    def run(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float = 1e-6,
        hc_pre_eps: float = 1e-6,
        hc_sinkhorn_eps: float = 1e-6,
        hc_post_mult_value: float = 1.0,
        sinkhorn_repeat: int = 20,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        large_m_splitk: bool = False,
        w_preshuffle_bf16: int = 0,
        res_preshuffle: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from aiter.ops.mhc import mhc_pre

        return mhc_pre(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            large_m_splitk,
            w_preshuffle_bf16,
            res_preshuffle,
        )


class MhcPostBaseline(Baseline):
    """aiter's mHC post, writing out and returning nothing."""

    def run(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        store_nt: int = -1,
        res_preshuffle: bool = False,
    ) -> None:
        from aiter.ops.mhc import mhc_post

        mhc_post(out, x, residual, post_layer_mix, comb_res_mix, store_nt, res_preshuffle)


class MhcFusedPostPreBaseline(Baseline):
    """aiter's post and next pre with automatic backend selection."""

    def run(
        self,
        layer_input: torch.Tensor,
        residual_in: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float = 1e-6,
        hc_pre_eps: float = 1e-6,
        hc_sinkhorn_eps: float = 1e-6,
        hc_post_mult_value: float = 1.0,
        sinkhorn_repeat: int = 20,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        w_preshuffle_bf16: bool = False,
        res_preshuffle: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from aiter.ops.mhc import mhc_fused_post_pre

        # v0.1.30's fused HIP GEMM reads 24 rows even for the four-row hc_head.
        # Use aiter's own post + pre decomposition only for this unsafe case.
        # https://github.com/ROCm/aiter/blob/v0.1.30/csrc/kernels/mhc_kernels.cu#L2569
        if sinkhorn_repeat == 0 and fn.shape[0] == 4:
            from aiter.ops.mhc import mhc_post, mhc_pre

            residual = torch.empty_like(residual_in, memory_format=torch.contiguous_format)
            mhc_post(
                residual,
                layer_input,
                residual_in,
                post_layer_mix,
                comb_res_mix,
                res_preshuffle=res_preshuffle,
            )
            post, comb, folded = mhc_pre(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_weight,
                norm_eps,
                w_preshuffle_bf16=int(w_preshuffle_bf16),
            )
            return post, comb, folded, residual

        # The public function has an extra force_fused argument before w_preshuffle_bf16.
        return mhc_fused_post_pre(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            w_preshuffle_bf16=w_preshuffle_bf16,
            res_preshuffle=res_preshuffle,
        )
