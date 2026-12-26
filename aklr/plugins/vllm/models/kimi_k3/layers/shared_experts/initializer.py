# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

from aklr.core.operator import Initializer, Workload


class KimiK3SharedExpertsInitializer(Initializer):
    """As Initializer's, x N(0, 1) in bf16, and each weight N(0, 1 / its columns), so a linear's outputs
    are about N(0, 1) as a trained layer's are, and the SiTU clips act on values of that size, not on
    saturated ones.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        inputs = super().generate(workload, seed)[0]
        for name in ("gate_up_weight", "down_weight"):
            weight = inputs[name]
            inputs[name] = (weight.float() / math.sqrt(weight.shape[1])).to(weight.dtype)
        return [inputs]
