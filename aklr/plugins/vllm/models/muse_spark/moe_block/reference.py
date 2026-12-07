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
        """out, every rank's; and for the check, the rows whose routes are a float32 rounding from others, with the
        out of their other routes (the topk-th expert swapped for the next)."""
        call = calls[rank]
        dtype, topk = call["x"].dtype, call["topk"]
        x = call["x"].float()
        pooled = (x @ call["pool_weight"].float().T).to(dtype)
        scores = (x @ call["router_weight"].float().T).sigmoid()
        biased = scores + call["expert_bias"].float()
        # torch.topk orders equal values as its algorithm happens to: a stable sort fixes them
        order = biased.sort(dim=-1, descending=True, stable=True)
        ids = order.indices[..., :topk]
        out = _routed_out(calls, call, pooled, scores, ids)
        if topk < biased.shape[-1]:
            kth, after = order.values[..., topk - 1], order.values[..., topk]
            tied = (kth - after) <= _TIE * (1 + kth.abs())
        else:
            tied = torch.zeros(biased.shape[:-1], dtype=torch.bool, device=biased.device)
        alternate = out.clone()
        if bool(tied.any()):
            swapped = ids[tied].clone()
            swapped[..., topk - 1] = order.indices[tied][..., topk]
            alternate[tied] = _routed_out(calls, call, pooled[tied], scores[tied], swapped)
        return {"out": out.to(dtype), "tied_rows": tied, "alternate_out": alternate.to(dtype)}

    def check(self, outputs, expected, schema):
        """``DistOpReference.check``, each row whose routes hang on a rounding of a logit (``_TIE``) against the out
        of whichever of its two routes it is closer to."""
        tied = expected["tied_rows"]
        if bool(tied.any()):
            ours = outputs["out"].double()

            def distance(out):
                return (ours - out.double()).square().sum(-1)

            out, alternate = expected["out"], expected["alternate_out"]
            other = tied & (distance(alternate) < distance(out))
            expected = {**expected, "out": torch.where(other.unsqueeze(-1), alternate, out)}
        return super().check(outputs, expected, schema)


def _routed_out(calls, call, pooled, scores, ids):
    """The block's out in float32 for the rows of ``pooled`` routed to ``ids``: every rank's experts and finalize, in
    rank order, the sum rounded to bf16 once, then the unpooler."""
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
    return _bf16(total) @ call["up_weight"].float().T
