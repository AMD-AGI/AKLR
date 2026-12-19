# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import EqualCriterion

EXACT = EqualCriterion()  # integers: there is one right answer


class InitCompressionMetadataReference(Reference):
    """For each ratio r of 4 and 128, the four tensors of its cache: out_loc, raw_out_loc // r where
    seq_lens is a multiple of r, else 0; positions cleared below r; seq_lens // r; that at least 1. Then
    c128_page_indices[i, j] = page_table[i, j // p] * p + j % p for j < seq_lens[i] // 128, else -1,
    p = page_size // 128.
    """

    criteria = {
        "c4_out_loc": {torch.int64: EXACT},
        "c4_positions": {torch.int32: EXACT},
        "c4_seq_lens_raw": {torch.int32: EXACT},
        "c4_seq_lens_clamp1": {torch.int32: EXACT},
        "c128_out_loc": {torch.int64: EXACT},
        "c128_positions": {torch.int32: EXACT},
        "c128_seq_lens_raw": {torch.int32: EXACT},
        "c128_seq_lens_clamp1": {torch.int32: EXACT},
        "c128_page_indices": {torch.int32: EXACT},
    }

    def run(
        self,
        seq_lens: torch.Tensor,
        positions: torch.Tensor,
        raw_out_loc: torch.Tensor,
        page_table: torch.Tensor,
        page_size: int,
        **unread: Any,
    ) -> tuple[torch.Tensor, ...]:
        writes = raw_out_loc.shape[0]
        outputs = []
        for ratio in (4, 128):
            lengths = (seq_lens // ratio).int()
            outputs += [
                torch.where(seq_lens[:writes] % ratio == 0, raw_out_loc // ratio, 0).long(),
                (positions & ~(ratio - 1)).int(),
                lengths,
                lengths.clamp(min=1),
            ]
        per_page = page_size // 128
        slots = torch.arange(per_page * page_table.shape[1], device=page_table.device)
        indices = page_table[:, slots // per_page].long() * per_page + slots % per_page
        held = slots < (seq_lens // 128)[:, None]
        return (*outputs, torch.where(held, indices, -1).int())
