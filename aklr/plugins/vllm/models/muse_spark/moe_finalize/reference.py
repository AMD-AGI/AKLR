# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE finalize on one rank in float32: the rank's routes alone, normalized weight first, weighted and
summed, rounded once to the output's dtype. The routes to other ranks' experts are selected out, not multiplied by
zero: whatever they hold, NaN and Inf included, leaves the result as it is."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MuseSparkMoeFinalizeReference"]


class MuseSparkMoeFinalizeReference(OpReference):
    def reference(
        self,
        *,
        routed,
        topk_weights,
        topk_ids,
        expert_mask,
        norm_weight,
        eps,
        gain_center,
        out_dtype=None,
        **_,
    ):
        """out [n_tokens, model_dim]."""
        mine = (expert_mask[topk_ids.long()] != 0).unsqueeze(-1)
        y = torch.where(mine, routed.float(), 0.0) * (norm_weight.float() + gain_center)
        scale = (y.square().mean(-1) + eps).rsqrt() * topk_weights.float()
        return {"out": torch.where(mine, y * scale.unsqueeze(-1), 0.0).sum(1).to(out_dtype or routed.dtype)}
