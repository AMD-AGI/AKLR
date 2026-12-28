# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class InverseRopeGroupQuantBaseline(Baseline):
    """aiter's inverse_rope_group_quant, without the output buffers its op leaves out."""

    def run(
        self,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        num_groups: int,
        quant_group_size: int = 128,
        scale_layout: str = "row",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without aiter
        from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant

        return inverse_rope_group_quant(
            o, positions, cos_cache, sin_cache, num_groups, quant_group_size, scale_layout
        )
