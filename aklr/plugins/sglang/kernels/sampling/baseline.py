# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class ArgmaxBaseline(Baseline):
    """sglang's argmax, which is torch.argmax on AMD GPUs."""

    def run(self, logits: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.sampling import argmax  # on use: AKLR also loads without sglang

        return argmax(logits)
