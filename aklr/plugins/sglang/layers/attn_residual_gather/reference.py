# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op from its math, in float32: the stream's slices rounded once to bf16, the read as attn_res@1.0's."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["TailGatherAttnResReference"]


class TailGatherAttnResReference(DistOpReference):
    def reference(self, calls, rank):
        """normalized and stream of ``rank``'s call, and its bank (row n_valid_rows the stream where it writes):
        the stream's columns of rank q are bf16((part_q + shared_q) + prefix_q) over q's columns, every rank's
        call read for its own."""
        call = calls[rank]
        device = call["part"].device
        width = call["part"].shape[1]
        slices = []
        for q, c in enumerate(calls):
            cols = slice(q * width, (q + 1) * width)
            total = c["part"].to(device).float() + c["shared"].to(device)[:, cols].float()
            slices.append((total + c["prefix"].to(device)[:, cols].float()).to(torch.bfloat16))
        stream = torch.cat(slices, dim=1)
        nvb, bank = int(call["n_valid_rows"]), call["bank"].clone()
        rows = torch.cat((bank[:, :nvb].float(), stream.float()[:, None]), dim=1)
        scores = (rows * call["score_weight"].float()).sum(-1) * torch.rsqrt(
            rows.square().mean(-1) + float(call["score_eps"])
        )
        mix = (torch.softmax(scores, dim=1)[..., None] * rows).sum(1)
        normalized = mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + float(call["norm_eps"]))
        normalized = normalized * call["norm_weight"].float()
        if call["write_bank"]:
            bank[:, nvb] = stream
        return {"normalized": normalized.to(torch.bfloat16), "stream": stream, "bank": bank}
