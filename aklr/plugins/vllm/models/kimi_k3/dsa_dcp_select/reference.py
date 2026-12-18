# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP selection of a decode step's candidates, row by row in torch: the scores' order keys, the topk-th largest
of a row, the ties at it shared out in rank-major position order, this rank's kept candidates as physical KV slots."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3DsaDcpSelectReference"]


def score_keys(scores: torch.Tensor) -> torch.Tensor:
    """Each float32 score's order-preserving int32 key (int64 here); NaN sorts below -inf."""
    bits = scores.contiguous().view(torch.int32).to(torch.int64)
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return torch.where((bits & 0x7FFFFFFF) > 0x7F800000, -(2**31), keys)


class KimiK3DsaDcpSelectReference(OpReference):
    def reference(self, *, scores, local_indices, page_table, rank, block_stride_rows, page_size, **_):
        rows, topk = local_indices.shape
        keys = score_keys(scores.reshape(rows, -1))
        staging = torch.full((rows, topk), -1, dtype=torch.int32, device=scores.device)
        counts = torch.zeros(rows, dtype=torch.int32, device=scores.device)
        for r in range(rows):
            top = torch.topk(keys[r], topk).values
            threshold = top.min()
            room = topk - int((top > threshold).sum())
            mine = keys[r, rank * topk : (rank + 1) * topk]
            local = local_indices[r].to(torch.int64)
            live = local >= 0
            tied = live & (mine == threshold)
            if bool(tied.any()):
                room -= int((keys[r, : rank * topk] == threshold).sum())
            ahead = torch.cumsum(tied.to(torch.int64), 0) - tied.to(torch.int64)
            keep = (live & (mine > threshold)) | (tied & (ahead < room))
            kept = local[keep]
            pages = page_table[r].to(torch.int64)[kept // page_size]
            slots = pages * block_stride_rows + kept % page_size
            staging[r, : slots.numel()] = slots.to(torch.int32)
            counts[r] = slots.numel()
        return {"staging": staging, "counts": counts}
