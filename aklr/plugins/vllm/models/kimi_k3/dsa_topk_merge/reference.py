# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35.0's merge in torch, bit for bit: each rank's candidates packed as ``_pack_candidates_kernel`` packs them,
the ranks' keys side by side in rank order (the all-gather along dim 1), each row's topk largest (``topk``), decoded
as ``_decode_selected_candidates`` decodes them. The check compares each row's ids as a set: vLLM's order within a row
is its topk's, not part of the result."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3VllmDsaTopkMergeReference", "pack", "select"]

INT64_MIN = -(2**63)


def pack(logits, topk_indices, row_starts, rank, dcp_size, cp_interleave):
    """[n_rows, topk] int64: rank ``rank``'s keys, INT64_MIN for an invalid candidate."""
    local = topk_indices.long()
    width = logits.shape[1]
    if width == 0:
        return torch.full_like(local, INT64_MIN)
    column = local + row_starts.long()[:, None]
    valid = (local >= 0) & (column >= 0) & (column < width)
    score = logits.gather(1, column.clamp(0, width - 1))
    valid &= score.abs() < float("inf")
    bits = score.contiguous().view(torch.int32).long()
    bits = torch.where((bits & 0x7FFFFFFF) == 0, torch.zeros_like(bits), bits)
    ordered = torch.where(bits < 0, ~bits, bits ^ 0x80000000) - 0x80000000
    group = dcp_size * cp_interleave
    global_ids = local // cp_interleave * group + rank * cp_interleave + local % cp_interleave
    keys = (ordered << 32) | (0xFFFFFFFF - global_ids)
    return torch.where(valid, keys, torch.full_like(keys, INT64_MIN))


def select(gathered, topk):
    """[n_rows, topk] int32: the ids of each row's topk largest keys of ``gathered``, -1 for INT64_MIN."""
    count = min(topk, gathered.shape[1])
    keys = gathered.topk(count, dim=-1, sorted=False).values
    ids = torch.where(keys != INT64_MIN, 0xFFFFFFFF - (keys & 0xFFFFFFFF), torch.full_like(keys, -1))
    out = torch.full((gathered.shape[0], topk), -1, dtype=torch.int32, device=gathered.device)
    out[:, :count] = ids.to(torch.int32)
    return out


class KimiK3VllmDsaTopkMergeReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call: the ranks' calls in rank order (each on its rank's device, read on ``rank``'s)."""
        call = calls[rank]
        device = call["topk_indices"].device
        keys = [
            pack(
                c["logits"].to(device),
                c["topk_indices"].to(device),
                c["row_starts"].to(device),
                r,
                c["dcp_size"],
                c["cp_interleave"],
            )
            for r, c in enumerate(calls)
        ]
        ids = select(torch.cat(keys, dim=1), call["topk_indices"].shape[1])
        return {"topk_indices": ids, "counts": (ids >= 0).sum(dim=-1, dtype=torch.int32)}

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of each row's ids sorted: the same set, with as many -1, passes."""
        return super().check(
            {**outputs, "topk_indices": outputs["topk_indices"].sort(dim=-1).values},
            {**expected, "topk_indices": expected["topk_indices"].sort(dim=-1).values},
            schema,
        )
