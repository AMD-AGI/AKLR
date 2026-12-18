###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright contributors to the amd-kernels project
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from amd-kernels (https://github.com/Inferact/amd-kernels)
# Source: amd_kernels/attention/dcp8_lse_combine_vup_mla_h12_kv512/reference.py at v20261203.00+f439e0c
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/models/kimi_k3/dsa_combine: the ranks' calls of a ranks contract (every rank's
# operands, one rank's out), the heads and widths from the operands, the gate always taken
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""The DSA decode combine with the value projection and the gate in torch, every rank's partials read on one device:
v_s rounded to bf16 per rank, the LSE-weighted sum in float32 in rank order, rounded once, then the gate."""

import math

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3DsaDcpCombineVupGateReference"]


def _row_mask(rows: int, seq_lens, query_start_loc, device) -> torch.Tensor:
    """bool [rows]: the rows whose shard on a rank is not empty (vLLM's mask_dcp_empty_shards_)."""
    valid = torch.ones(rows, dtype=torch.bool, device=device)
    starts = query_start_loc.tolist()
    valid[starts[-1] :] = False
    for i, length in enumerate(seq_lens.tolist()):
        if length == 0:
            valid[starts[i] : starts[i + 1]] = False
    return valid


class KimiK3DsaDcpCombineVupGateReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call: its heads merged over every rank's partials, projected and gated."""
        call = calls[rank]
        part, w_uv = call["part"], call["w_uv"]
        device = part.device
        rows, heads, _ = part.shape
        per_rank = heads // len(calls)
        own = slice(rank * per_rank, (rank + 1) * per_rank)
        weight = w_uv.to(device)[own].float()
        exp = torch.exp if bool(call.get("base_e", True)) else torch.exp2
        values, lses = [], []
        for c in calls:
            x = c["part"].to(device)[:, own].float()
            values.append(torch.bmm(x.transpose(0, 1), weight).transpose(0, 1).to(torch.bfloat16).float())
            lse = c["lse"].to(device)[:, own].float()
            valid = _row_mask(rows, c["seq_lens"].to(device), c["query_start_loc"].to(device), device)
            lse = lse.masked_fill(~valid[:, None], -math.inf)
            lses.append(torch.where(lse.isnan() | (lse == math.inf), -math.inf, lse))
        lse = torch.stack(lses)
        top = lse.amax(0)
        top = torch.where(top == -math.inf, torch.zeros_like(top), top)
        e = exp(lse - top)
        w = e / e.sum(0)
        w = torch.where(w.isnan(), torch.zeros_like(w), w)
        acc = torch.zeros_like(values[0])
        for s, v in enumerate(values):
            acc = acc + torch.where(w[s][..., None] == 0, torch.zeros_like(v), v * w[s][..., None])
        merged = acc.to(torch.bfloat16).float().reshape(rows, -1)
        out = merged * torch.sigmoid(call["gate"].to(device).float())
        return {"out": out.to(torch.bfloat16)}
