# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class VitMropeSetupInitializer(Initializer):
    """For a workload fixed in full: each axis's inverse frequencies as MiniMax-M3's vision tower builds them,
    1 / 10000 ** (arange(0, 2n, 2) / 2n) in fp32 for the axis's n pairs (vision_config rope_theta 10000), and
    the grids and merge size as the workload has them. The same for every seed: the inputs hold no data.
    Any default dtype.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        inputs = {}
        for axis in "thw":
            channels = 2 * sizes[f"{axis}_pairs"]
            inputs[f"inv_freq_{axis}"] = 1.0 / 10000.0 ** (
                torch.arange(0, channels, 2, dtype=torch.float32) / channels
            )
        return [inputs | scalars]
