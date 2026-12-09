# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention residual on the group's sum of the partials: every rank's partial in float32, added in rank order,
rounded to bf16 once (the all-reduce's output), then ``kimi_k3_attn_res@1.0``'s reference with that sum as the addend
to the prefix, or as the prefix itself without one."""

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import KimiK3AttnResReference

__all__ = ["KimiK3AttnResAllReduceReference"]


class KimiK3AttnResAllReduceReference(DistOpReference):
    def reference(self, calls, rank):
        """out, prefix and bank as ``rank``'s call leaves them, the same on every rank. The ranks' calls in rank order
        (each on its rank's device, read on ``rank``'s)."""
        call = calls[rank]
        device = call["partial"].device
        total = calls[0]["partial"].float().to(device)
        for c in calls[1:]:
            total = total + c["partial"].float().to(device)
        reduced = total.to(call["partial"].dtype)
        has_prefix = call.get("has_prefix", True)
        return KimiK3AttnResReference().reference(
            prefix=call["prefix"] if has_prefix else reduced,
            addend=reduced if has_prefix else None,
            bank=call["bank"],
            score_norm_weight=call["score_norm_weight"],
            score_proj_weight=call["score_proj_weight"],
            n_valid_rows=call.get("n_valid_rows", 8),
            write_bank=call.get("write_bank", False),
            score_eps=call.get("score_eps", 1e-5),
            norm_eps=call.get("norm_eps", 1e-5),
            norm_weight=call.get("norm_weight"),
        )
