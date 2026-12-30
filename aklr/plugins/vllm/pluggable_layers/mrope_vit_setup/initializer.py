# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class VitMropeSetupInitializer(Initializer):
    """The inverse frequencies MiniMax-M3's vision tower builds, for a workload fixed in full."""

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
