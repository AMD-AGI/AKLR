# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class TopKPerRowDecodeBaseline(Baseline):
    """Run aiter's decode top-k with the caller's index and optional value buffers."""

    def run(
        self,
        logits: torch.Tensor,
        next_n: int,
        seqLens: torch.Tensor,
        indices: torch.Tensor,
        numRows: int,
        stride0: int,
        stride1: int,
        k: int = 2048,
        stable: bool = False,
        values: torch.Tensor | None = None,
        *,
        row_starts: torch.Tensor | None = None,
        plane_width: int | None = None,
    ) -> None:
        from aiter.ops.topk import top_k_per_row_decode

        top_k_per_row_decode(
            logits if row_starts is None else logits.view(-1),
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k,
            stable,
            values,
            row_starts=row_starts,
            plane_width=plane_width,
        )
