# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from typing import Any
from unittest.mock import patch

import torch

from aklr.core.operator import Baseline
from aklr.plugins.aiter.fused_moe.reference import Activation


class FusedMoEBaseline(Baseline):
    """Call the routed layer of aiter with its integer enums, a scale matrix spanning the experts in 2-D.

    It runs with what the servers set. DeepSeek-V4's set AITER_BF16_FP8_MOE_BOUND=0: without it aiter takes
    bf16 activations below 256 tokens of interleaved rows, and raises at most of those sizes. vLLM's recipe
    for Kimi-K3 (SiTUv2) sets AITER_FLYDSL_STAGE2_FP8=1, which is faster from 1025 tokens on.
    """

    def run(self, **call: Any) -> torch.Tensor:
        from aiter.fused_moe import fused_moe_

        for name in ("w1_scale", "w2_scale"):
            scale = call[name]
            if scale.shape[0] == 1:
                call[name] = scale[0]
        env = {"AITER_BF16_FP8_MOE_BOUND": "0"} if call["gate_mode"] == "interleave" else {}
        if call["activation"] == Activation.SITUV2:
            env["AITER_FLYDSL_STAGE2_FP8"] = "1"
        with patch.dict(os.environ, env):
            return fused_moe_(**call)
