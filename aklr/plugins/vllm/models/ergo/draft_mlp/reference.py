# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's draft MLP from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoDraftMlpReference", "draft_mlp_reference"]


def draft_mlp_reference(branch, residual, norm_weight, gate_up_weight, down_weight, eps):
    """(residual_out, partial): the float32 sum rounded to bf16; then the norm of that sum, the
    gate_up GEMM, SiLU-and-multiply and the down GEMM in float64, x rounded to bf16 as every
    kernel feeds its GEMM, partial rounded to bf16."""
    s = branch.float() + residual.float()
    sd = s.double()
    x = (sd * torch.rsqrt(sd.square().mean(-1, keepdim=True) + eps) * norm_weight.double()).to(torch.bfloat16)
    gate_up = x.double() @ gate_up_weight.double().t()
    inter = gate_up.shape[-1] // 2
    h = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
    partial = h @ down_weight.double().t()
    return s.to(torch.bfloat16), partial.to(torch.bfloat16)


class ErgoDraftMlpReference(OpReference):
    def reference(self, *, branch, residual, norm_weight, gate_up_weight, down_weight, eps=1e-12, **_):
        residual_out, partial = draft_mlp_reference(
            branch, residual, norm_weight, gate_up_weight, down_weight, eps
        )
        return {"residual_out": residual_out, "partial": partial}
