# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE tail as vLLM composes it, in float32: each rank's finalize rounded to bf16 (its Triton kernel's
store), the all-reduce of the ranks' pooled rows rounded to bf16 once, and the unpooler rounded to bf16."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["MuseSparkMoeTailReference"]


def _bf16(x):
    """``x`` rounded to bf16 (to nearest even), in its own dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


class MuseSparkMoeTailReference(DistOpReference):
    def reference(self, calls, rank):
        """out, every rank's; the ranks' calls in rank order (each on its rank's device, read on ``rank``'s), sums
        in rank order."""
        call = calls[rank]
        device = call["routed"].device

        def read(c, name):
            return c[name].float().to(device)

        pooled = None
        for c in calls:
            routes = read(c, "routed") * (read(c, "norm_weight") + c["gain_center"])
            scale = (routes.square().mean(-1) + c["eps"]).rsqrt() * read(c, "topk_weights")
            partial = _bf16((routes * scale.unsqueeze(-1)).sum(1))
            pooled = partial if pooled is None else pooled + partial
        out = _bf16(pooled) @ read(call, "up_weight").T
        return {"out": out.to(call["routed"].dtype)}
