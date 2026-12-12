# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP top-k merge from the math: the ranks' score planes side by side in rank order, each score as an int key
that orders as the float does (NaN below every score, -0.0 below +0.0), the row's topk-th largest key its threshold.
Keys above it are taken; keys equal to it fill the room left, in rank-major position order, every lower rank's equal
candidates counted whether or not they are live. This rank keeps its taken live candidates in position order, each
local index j as the KV row block_table[row, j // page_size] * block_stride + j % page_size: the rows' slots packed
one after another, and their row pointer."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3DcpTopkMergeReference", "score_key"]


def score_key(scores: torch.Tensor) -> torch.Tensor:
    """The int64 key of each float32 score: ordered as the scores, NaN below -inf."""
    bits = scores.contiguous().view(torch.int32).to(torch.int64)
    key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return torch.where(scores.isnan(), torch.iinfo(torch.int64).min, key)


class KimiK3DcpTopkMergeReference(DistOpReference):
    def reference(self, calls, rank):
        """slots [n_rows, topk] (the rows' taken slots packed from the start, zeros after them) and indptr
        [n_rows + 1] of ``rank``'s call."""
        call = calls[rank]
        device = call["scores"].device
        planes = torch.stack([score_key(c["scores"].to(device)) for c in calls])  # [ranks, rows, topk]
        ranks, rows, topk = planes.shape
        keys = planes.permute(1, 0, 2).reshape(rows, ranks * topk)
        threshold = keys.topk(topk, dim=1).values[:, -1:]
        room = topk - (keys > threshold).sum(1, keepdim=True)
        prior = (planes[:rank] == threshold[None]).sum((0, 2)).unsqueeze(1)
        own = planes[rank]
        local = call["local_idx"].to(torch.int64)
        live = local >= 0
        tied = (live & (own == threshold)).to(torch.int64)
        keep = (live & (own > threshold)) | ((tied.cumsum(1) - tied < room - prior) & (tied != 0))
        page_size = call["page_size"]
        j = local.clamp(min=0)
        page = call["block_table"].to(torch.int64).gather(1, j // page_size)
        slot = (page * call["block_stride"] + j % page_size).to(torch.int32)
        counts = keep.sum(1)
        packed = slot[keep]
        slots = torch.zeros(rows * topk, dtype=torch.int32, device=device)
        slots[: packed.numel()] = packed
        indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
        indptr[1:] = counts.cumsum(0)
        return {"slots": slots.view(rows, topk), "indptr": indptr}

    def check(self, outputs, expected, schema):
        """indptr exactly; slots exactly up to indptr's last entry, the elements after it unspecified."""
        failures = {}
        indptr, want = outputs["indptr"].cpu(), expected["indptr"].cpu()
        if not torch.equal(indptr, want):
            bad = int((indptr != want).nonzero()[0, 0])
            failures["indptr"] = f"indptr[{bad}] is {int(indptr[bad])}, not {int(want[bad])}"
            return failures
        total = int(want[-1])
        slots = outputs["slots"].cpu().reshape(-1)[:total]
        if not torch.equal(slots, expected["slots"].cpu().reshape(-1)[:total]):
            bad = int((slots != expected["slots"].cpu().reshape(-1)[:total]).nonzero()[0, 0])
            row = int(torch.searchsorted(want, torch.tensor(bad), right=True)) - 1
            failures["slots"] = (
                f"slots[{bad}] (row {row}) is {int(slots[bad])}, not {int(expected['slots'].reshape(-1)[bad])}"
            )
        return failures
