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

    SiTUv2 runs with AITER_FLYDSL_STAGE2_FP8=1, as vLLM's recipe for Kimi-K3 has it: aiter is faster so from
    1025 tokens on.
    """

    def run(self, **call: Any) -> torch.Tensor:
        from aiter.fused_moe import fused_moe_

        for name in ("w1_scale", "w2_scale"):
            scale = call[name]
            if scale.shape[0] == 1:
                call[name] = scale[0]
        env = {"AITER_FLYDSL_STAGE2_FP8": "1"} if call["activation"] == Activation.SITUV2 else {}
        with patch.dict(os.environ, env):
            return fused_moe_(**call)
