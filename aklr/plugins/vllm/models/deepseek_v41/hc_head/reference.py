# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft's head from its math, in float64, with the roundings vLLM's draft makes: each stream to bf16 before
the collapse reads it, and the collapse to bf16."""

from aklr.core.contract.reference import OpReference

__all__ = ["HC", "HcHeadReference"]

HC = 4  # the mHC streams


class HcHeadReference(OpReference):
    def reference(self, *, x, residual, post, comb, pre, **_):
        mixed = comb.double().transpose(-1, -2) @ residual.double()
        streams = (mixed + post.double() * x.double().unsqueeze(-2)).bfloat16().double()
        return {"out": (pre.double().unsqueeze(-1) * streams).sum(dim=-2).bfloat16()}
