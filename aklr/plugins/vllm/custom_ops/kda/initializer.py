# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Initializer, Workload


class GatedNormInitializer(Initializer):
    """x and g N(0, 1) and weight U(-1, 1), as vLLM v0.35.0's tests/kernels/core/test_fused_rms_norm_gated.py
    makes them (L85-L87 and L132-L134).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = super().generate(workload, seed)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed + 1)
        for inputs in groups:
            weight = inputs["weight"]
            if weight is not None:
                uniform = torch.rand(weight.shape, generator=generator) * 2 - 1
                inputs["weight"] = uniform.to(weight.dtype)
        return groups
