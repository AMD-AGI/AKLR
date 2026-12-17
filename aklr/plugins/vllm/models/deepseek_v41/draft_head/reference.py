# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft's base logits from their math in float32, rounded once to bf16."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["DraftHeadReference"]


class DraftHeadReference(OpReference):
    def reference(self, *, hidden, rows, weight, scale, eps=1e-6, **_):
        x = hidden[rows].float()
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        return {"logits": (rstd * (x @ (weight.float() * scale[:, None]).T)).bfloat16()}
