# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""dflash_mlp_gate_up_silu from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["DflashMlpGateUpSiluReference"]


class DflashMlpGateUpSiluReference(OpReference):
    def reference(self, *, x, weight, **_):
        """float32 throughout: the gate and up projections, silu(gate) * up, rounded once to bf16."""
        inter = weight.shape[0] // 2
        gate_up = x.float() @ weight.float().T
        out = torch.nn.functional.silu(gate_up[:, :inter]) * gate_up[:, inter:]
        return {"out": out.to(x.dtype)}
