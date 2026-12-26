# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

from aklr.core.operator import Initializer, Workload


class RMSNormInitializer(Initializer):
    """Inputs as vLLM v0.35.0's tests/kernels/core/test_layernorm.py makes them. With weight, test_rms_norm
    (L56-L65): weight N(1, 0.1²), x N(0, 1) multiplied by 1 / (2 * hidden) in its dtype and residual
    N(0, (1 / (2 * hidden))²). Weightless, test_rms_norm_weightless (L109-L111): x and residual N(0, 1) and
    the ones a layer without weight holds.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = super().generate(workload, seed)
        for inputs in groups:
            residual = inputs["residual"]
            uses_weight = inputs["pass_weight"] if residual is None else inputs["pass_weight_add"]
            weight = inputs["weight"]
            if not uses_weight:
                inputs["weight"] = weight.new_ones(weight.shape)
                continue
            scale = 1 / (2 * inputs["x"].shape[-1])
            inputs["x"] = inputs["x"] * scale
            inputs["weight"] = (1 + 0.1 * weight.float()).to(weight.dtype)
            if residual is not None:
                inputs["residual"] = (residual.float() * scale).to(residual.dtype)
        return groups


class GemmaRMSNormInitializer(Initializer):
    """x and residual N(0, 1) and weight N(0, 0.1²), as vLLM v0.35.0's
    test_gemma_rms_norm_mixed_input_weight_dtype (tests/kernels/core/test_layernorm.py L244-L246) makes them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = super().generate(workload, seed)
        for inputs in groups:
            weight = inputs["weight"]
            inputs["weight"] = (0.1 * weight.float()).to(weight.dtype)
        return groups
