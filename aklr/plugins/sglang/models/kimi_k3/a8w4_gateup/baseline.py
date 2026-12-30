# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0's own gate-up of Kimi-K3's large batches, ``k3_a8w4_gfx950._gateup``: one launch."""

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.core.contract.semantics import GateUpInterleavedScales, GateUpInterleavedWeight

__all__ = ["KimiK3A8w4GateupBaseline"]


class KimiK3A8w4GateupBaseline(OpBaseline):
    def baseline(
        self, *, a, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_valid, inter=None, inter_scale=None
    ):
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import _gateup

        if not getattr(w13, "is_shuffled", False):
            # the row-major variant: SGLang holds the experts preshuffled, gate and up interleaved
            w13 = GateUpInterleavedWeight(gate_up=True).encode(w13)
            w13_scale = GateUpInterleavedScales(gate_up=True).encode(w13_scale)
        codes, scales = _gateup(
            a.view(torch.uint8),
            a_scale.view(torch.uint8),
            w13,
            w13_scale,
            sorted_ids,
            expert_ids,
            num_valid,
            block_m=64,
            beta=4.0,
            linear_beta=25.0,
        )
        return {"inter": codes.view(torch.float8_e4m3fn), "inter_scale": scales.view(torch.float8_e8m0fnu)}
