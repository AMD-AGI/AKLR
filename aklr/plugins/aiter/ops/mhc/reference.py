# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP32_TOLERANCE

# Fused FP32 mixes match aiter's precision standard: checkAllclose's default tolerances
# https://github.com/ROCm/aiter/blob/c08df45686fd3d32c928b9c9a77ed1f6226aae8f/aiter/test_common.py#L641-L645
# applied to the fused mixes
# https://github.com/ROCm/aiter/blob/c08df45686fd3d32c928b9c9a77ed1f6226aae8f/op_tests/test_mhc.py#L1199-L1200
_MIX_TOLERANCE = ToleranceCriterion(atol=1e-2, rtol=1e-2)


def _unpack_projection(fn: torch.Tensor) -> torch.Tensor:
    block = 8  # mhc_shuffle_fn on gfx950
    high, low = fn.contiguous().view(torch.bfloat16).reshape(-1, 2, block).unbind(1)
    return (high.float() + low.float()).reshape(fn.shape)


def _post(
    x: torch.Tensor, residual: torch.Tensor, post_layer_mix: torch.Tensor, comb_res_mix: torch.Tensor
) -> torch.Tensor:
    post = x.float().reshape(residual.shape[0], 1, residual.shape[2]) * post_layer_mix.reshape(
        *residual.shape[:2], 1
    )
    return (post + comb_res_mix.mT @ residual.float()).to(residual.dtype)


class MhcPreReference(Reference):
    """RMS-scaled projection, sigmoid gates and Sinkhorn normalization in FP32."""

    criteria = {
        "post_mix": {torch.float32: FP32_TOLERANCE},
        "comb_mix": {torch.float32: FP32_TOLERANCE},
        "layer_input": {torch.bfloat16: BF16_TOLERANCE},
    }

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
        if w_preshuffle_bf16:
            fn = _unpack_projection(fn)
        tokens, streams, _ = residual.shape
        flat = residual.float().flatten(1)
        rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
        logits = (flat @ fn.mT) * rms
        pre_mix = torch.sigmoid(logits[:, :streams] * hc_scale[0] + hc_base[:streams]) + hc_pre_eps
        if sinkhorn_repeat <= 0:
            # HIP writes both mix buffers only for positive counts. AKLR zeros unused outputs.
            post_mix = logits.new_zeros((tokens, streams))
            comb_mix = logits.new_zeros((tokens, streams, streams))
        else:
            sizes = (streams, streams, streams * streams)
            _, post, comb = logits.split(sizes, dim=-1)
            _, post_bias, comb_bias = hc_base.split(sizes)
            post_mix = torch.sigmoid(post * hc_scale[1] + post_bias) * hc_post_mult_value
            comb_mix = (comb * hc_scale[2] + comb_bias).reshape(tokens, streams, streams)
            comb_mix = comb_mix.softmax(dim=-1) + hc_sinkhorn_eps
            comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
            for _ in range(sinkhorn_repeat - 1):
                comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
                comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
        layer_input = (residual.float() * pre_mix.unsqueeze(-1)).sum(dim=1)
        if norm_weight is not None:
            mean_square = layer_input.square().mean(dim=-1, keepdim=True)
            layer_input = layer_input * torch.rsqrt(mean_square + norm_eps) * norm_weight.float()
        return post_mix.unsqueeze(-1), comb_mix, layer_input.to(residual.dtype)


class MhcPostReference(Reference):
    """Combine old stream i into new stream j with comb_res_mix[:, i, j]."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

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
        out.copy_(_post(x, residual, post_layer_mix, comb_res_mix))


class MhcFusedPostPreReference(Reference):
    """Round post to BF16 before pre and return the new residual last, in aiter order."""

    criteria = {
        "next_post_mix": {torch.float32: _MIX_TOLERANCE},
        "next_comb_mix": {torch.float32: _MIX_TOLERANCE},
        "layer_input_out": {torch.bfloat16: BF16_TOLERANCE},
        "next_residual": {torch.bfloat16: BF16_TOLERANCE},
    }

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
        next_residual = _post(layer_input, residual_in, post_layer_mix, comb_res_mix)
        post, comb, folded = MhcPreReference().run(
            next_residual,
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
        return post, comb, folded, next_residual
