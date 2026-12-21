# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Initializer, Workload


class PerGroupQuantInitializer(Initializer):
    """Exercise both dense and row-padded activations for each MXFP8 workload."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = super().generate(workload, seed)
        (inputs,) = groups
        if inputs["scale_type"] == torch.float8_e8m0fnu:
            x = inputs["x"]
            padded = torch.nn.functional.pad(x, (0, 128))[:, : x.size(1)]
            groups.append(inputs | {"x": padded})
        return groups
