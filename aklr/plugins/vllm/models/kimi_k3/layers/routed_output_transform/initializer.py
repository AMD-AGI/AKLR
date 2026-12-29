# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

from aklr.core.operator import Initializer, Workload


class KimiRoutedOutputTransformInitializer(Initializer):
    """hidden_states and norm_weight N(0, 1) in bf16, and up_weight N(0, 1 / its columns)."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        inputs = super().generate(workload, seed)[0]
        weight = inputs["up_weight"]
        inputs["up_weight"] = (weight.float() / math.sqrt(weight.shape[1])).to(weight.dtype)
        return [inputs]
