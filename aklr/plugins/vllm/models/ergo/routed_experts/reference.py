# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts from the contract's math, in float32 with its roundings: the MXFP8 rows and MXFP4 weights
decoded, ReLU² requantized to MXFP8 between the projections, each route's output rounded to bf16, normalized with its
expert's scale and rounded to bf16, the weighted routes summed in route order and rounded to bf16 once."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["ErgoRoutedExpertsReference", "mxfp8", "routed_rows"]


def _blocks(scales, dtype):
    """Per-element scales of ``dtype`` (``[.., K / 32]``) widened to ``[.., K]``."""
    return to_float32(scales, dtype).repeat_interleave(32, dim=-1)


def mxfp8(act):
    """``act`` [rows, K] in float32 rounded as MXFP8 per 1 x 32 and decoded: the block's scale is the exponent of
    ceil_pow2(amax / 448), at least 2**-126; the codes e4m3, nearest even, saturating."""
    rows, k = act.shape
    blocks = act.reshape(rows, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    scale = torch.exp2(e.float() - 127.0).unsqueeze(-1)
    codes = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (codes * scale).reshape(rows, k)


def routed_rows(x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, expert_offset):
    """The rank's routed rows from the rows' MXFP8 values ``x`` (float32)."""
    n_experts = w1.shape[0]
    local = topk_ids.long() - int(expert_offset)
    acc = torch.zeros(x.shape[0], norm_scale.shape[1], dtype=torch.float32, device=x.device)
    for k in range(topk_ids.shape[1]):  # route order, as the sum's
        for e in local[:, k].unique().tolist():
            if not 0 <= e < n_experts:
                continue
            rows = torch.nonzero(local[:, k] == e).squeeze(1)
            up = to_float32(w1[e], "float4_e2m1") * _blocks(w1_scale[e], "float8_e8m0")
            down = to_float32(w2[e], "float4_e2m1") * _blocks(w2_scale[e], "float8_e8m0")
            act = mxfp8(torch.relu(x[rows] @ up.T).square())
            y = (act @ down.T).bfloat16().float()
            slot = (
                y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_scale[e].float()
            ).bfloat16()
            acc[rows] += topk_weights[rows, k].float().unsqueeze(1) * slot.float()
    return acc.bfloat16()


class ErgoRoutedExpertsReference(OpReference):
    def reference(
        self,
        *,
        x_codes,
        x_scales,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        norm_scale,
        eps,
        expert_offset,
        **_,
    ):
        """out: the rank's routed rows."""
        x = x_codes.float() * _blocks(x_scales, "float8_e8m0")
        return {
            "out": routed_rows(
                x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, expert_offset
            )
        }
