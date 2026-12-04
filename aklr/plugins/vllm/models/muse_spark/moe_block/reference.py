# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE block as vLLM composes it, in float32 with vLLM's roundings: the pooler rounded to bf16, the
router's logits and ``MuseSparkRouter``'s recipe, each rank's experts on the pooled rows (``muse_spark_moe``'s
reference: the pre-expert norm rounded to bf16, MXFP4 activations, the intermediate rounded to bf16), each rank's
finalize rounded to bf16, the all-reduce rounded to bf16 once, and the unpooler rounded to bf16."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.muse_spark.reference import MuseSparkMoeReference

__all__ = ["MuseSparkMoeBlockReference"]

# a row whose topk-th and next biased scores are closer than this (relative to 1 + their size) is one float32
# rounding of a logit away from other experts: a kernel that sums the logit in another order may route it otherwise
_TIE = 2e-6


def _bf16(x):
    """``x`` rounded to bf16 (to nearest even), in its own dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


class MuseSparkMoeBlockReference(DistOpReference):
    def reference(self, calls, rank):
        """out, every rank's; and for the check, the rows whose routes are a float32 rounding from others."""
        call = calls[rank]
        dtype, topk = call["x"].dtype, call["topk"]
        x = call["x"].float()
        pooled = (x @ call["pool_weight"].float().T).to(dtype)
        scores = (x @ call["router_weight"].float().T).sigmoid()
        biased = scores + call["expert_bias"].float()
        # torch.topk orders equal values as its algorithm happens to: a stable sort fixes them
        order = biased.sort(dim=-1, descending=True, stable=True)
        ids = order.indices[..., :topk]
        picked = scores.gather(-1, ids)
        weights = picked / (picked.sum(-1, keepdim=True) + call["division_eps"]) * call["route_scale"]
        gain = call["post_norm_weight"].float() + call["post_gain_center"]
        total = None
        for c in calls:  # in rank order: each rank's experts, then its finalize
            routed = MuseSparkMoeReference().reference(
                hidden_states=pooled,
                norm_weight=call["pre_norm_weight"],
                topk_ids=ids.to(torch.int32),
                expert_mask=c["expert_mask"],
                w1=c["w1"],
                w1_scale=c["w1_scale"],
                w2=c["w2"],
                w2_scale=c["w2_scale"],
                eps=call["pre_eps"],
                gain_center=call["pre_gain_center"],
            )["out"]
            y = routed.float() * gain
            scale = (y.square().mean(-1) + call["post_eps"]).rsqrt() * weights
            partial = _bf16((y * scale.unsqueeze(-1)).sum(1))
            total = partial if total is None else total + partial
        out = _bf16(total) @ call["up_weight"].float().T
        kth, after = order.values[..., topk - 1], order.values[..., min(topk, biased.shape[-1] - 1)]
        tied = (kth - after) <= _TIE * (1 + kth.abs())
        return {
            "out": out.to(dtype),
            "tied_rows": tied if topk < biased.shape[-1] else torch.zeros_like(tied),
        }

    def check(self, outputs, expected, schema):
        """``DistOpReference.check`` over the rows whose routes do not hang on a rounding of a logit (``_TIE``)."""
        tied = expected["tied_rows"]
        if bool(tied.any()):
            out = torch.where(tied.unsqueeze(-1), expected["out"], outputs["out"])
            outputs = {**outputs, "out": out}
        return super().check(outputs, expected, schema)
