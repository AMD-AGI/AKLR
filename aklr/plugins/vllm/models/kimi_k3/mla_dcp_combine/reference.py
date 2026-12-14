# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35.0's DCP merge on the ranks' partials: its empty-shard mask (``mask_dcp_empty_shards_``) on each rank's
LSE, then its CPU reference of the LSE-weighted merge (``_lse_weighted_combine``), on the heads ``rank`` owns."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3VllmDcpCombineReference"]


def empty_rows(rows: int, seq_lens, query_start_loc):
    """[rows] bool: the rows a rank's KV shard has no key for, as vLLM's ``mask_dcp_empty_shards_`` finds them."""
    if seq_lens.shape[0] == 0:
        return torch.ones(rows, dtype=torch.bool, device=seq_lens.device)
    row = torch.arange(rows, device=seq_lens.device, dtype=query_start_loc.dtype)
    seq = torch.searchsorted(query_start_loc[1:], row, right=True).clamp_max(seq_lens.shape[0] - 1)
    return (row >= query_start_loc[-1]) | (seq_lens[seq] == 0)


class KimiK3VllmDcpCombineReference(DistOpReference):
    def reference(self, calls, rank):
        """out: ``rank``'s heads of the merge of the ranks' partials by their LSE. The ranks' calls in rank order
        (each on its rank's device, read on ``rank``'s)."""
        call = calls[rank]
        device = call["partials"].device
        heads = call["lse"].shape[1]
        local = heads // len(calls)
        own = slice(rank * local, (rank + 1) * local)
        outputs = torch.stack([c["partials"][:, own].float().to(device) for c in calls])
        lses = []
        for c in calls:
            lse = c["lse"][:, own].float().to(device)
            empty = empty_rows(lse.shape[0], c["seq_lens"].to(device), c["query_start_loc"].to(device))
            lses.append(lse.masked_fill(empty[:, None], float("-inf")))
        lses = torch.stack(lses)
        # _lse_weighted_combine
        lses = torch.where(lses.isnan() | lses.isinf(), torch.full_like(lses, float("-inf")), lses)
        top = lses.amax(0)
        top = torch.where(top == float("-inf"), torch.zeros_like(top), top)
        weights = (lses - top).exp() if call.get("base_e", True) else (lses - top).exp2()
        weights = torch.where(weights.isnan(), torch.zeros_like(weights), weights)
        weights = weights / weights.sum(0, keepdim=True).clamp(min=1e-10)
        weights = weights[..., None]
        outputs = torch.where(weights == 0, torch.zeros_like(outputs), outputs)
        return {"out": (outputs * weights).sum(0).to(call["partials"].dtype)}
