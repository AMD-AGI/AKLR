# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_kda_in_proj from its arithmetic."""

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16

__all__ = ["KimiK3KdaInProjFaReference", "KimiK3KdaInProjReference"]


class KimiK3KdaInProjReference(OpReference):
    def reference(self, *, x, w_qkvg, w_bfa, w_fb, **_):
        """Float32 products; qkvg and bfa round to bf16 as each projection's output does, and the forget gate is
        f_b applied to the rounded f_a, rounded to bf16 in turn."""
        xf = x.float()
        bfa = rounded_to_bfloat16(xf @ w_bfa.float().T)
        return {
            "qkvg": (xf @ w_qkvg.float().T).to(x.dtype),
            "bfa": bfa.to(x.dtype),
            "forget_gate": (bfa[:, : w_fb.shape[1]] @ w_fb.float().T).to(x.dtype),
        }


class KimiK3KdaInProjFaReference(OpReference):
    def reference(self, *, x, w_qkvg, w_bfa, **_):
        """Float32 products, each projection rounded to bf16 as its output is."""
        xf = x.float()
        return {"qkvg": (xf @ w_qkvg.float().T).to(x.dtype), "bfa": (xf @ w_bfa.float().T).to(x.dtype)}
