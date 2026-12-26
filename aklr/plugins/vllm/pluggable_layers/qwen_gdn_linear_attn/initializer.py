# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

from aklr.core.operator import Initializer, Workload


class GDNOutputProjectionInitializer(Initializer):
    """As Initializer's, core_attn_out, z and norm_weight N(0, 1), and out_weight N(0, 1 / its columns),
    so the projection's outputs are about N(0, 1) as a trained layer's are.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        inputs = super().generate(workload, seed)[0]
        weight = inputs["out_weight"]
        inputs["out_weight"] = (weight.float() / math.sqrt(weight.shape[1])).to(weight.dtype)
        return [inputs]
