# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch.distributed as dist

from aklr.core.operator import Initializer, Workload


class TPInitializer(Initializer):
    """Give each rank distinct activations and weights with deterministic replay."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        rank = dist.get_rank() if dist.is_initialized() else 0
        return super().generate(workload, seed + rank)
