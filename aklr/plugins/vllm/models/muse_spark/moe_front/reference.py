# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE front as vLLM composes it, in float32: the pooler rounded to bf16, the router's logits, and
``MuseSparkRouter``'s recipe (sigmoid, the bias for the selection only, the top-k with a tie to the lower expert, the
scores normalized to sum 1)."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["MuseSparkMoeFrontReference"]

# two biased scores closer than this (relative to 1 + their size) are one float32 rounding of the logit apart: a
# kernel that sums the logit in another order may rank them the other way
_TIE = 2e-6


def _weights(scores, ids, division_eps, route_scale):
    picked = scores.gather(-1, ids)
    return picked / (picked.sum(-1, keepdim=True) + division_eps) * route_scale


class MuseSparkMoeFrontReference(DistOpReference):
    def reference(self, calls, rank):
        """pooled, topk_weights and topk_ids, every rank's; and for the check, each row's scores, with and without
        the bias, and the scalars."""
        call = calls[rank]
        x = call["x"].float()
        scores = (x @ call["router_weight"].float().T).sigmoid()
        biased = scores + call["expert_bias"].float()
        topk = call["topk_ids"].shape[-1]
        # torch.topk orders equal values as its algorithm happens to: a stable sort fixes them
        ids = biased.sort(dim=-1, descending=True, stable=True).indices[..., :topk]
        return {
            "pooled": (x @ call["pool_weight"].float().T).to(call["x"].dtype),
            "topk_weights": _weights(scores, ids, call["division_eps"], call["route_scale"]),
            "topk_ids": ids.to(call["topk_ids"].dtype),
            "scores": scores,
            "biased_scores": biased,
            "scalars": (call["division_eps"], call["route_scale"]),
        }

    def check(self, outputs, expected, schema):
        """``DistOpReference.check``, but a row's experts may differ from the reference's where the biased scores
        of the ones it swaps are a rounding apart (``_TIE``): the experts a kernel picked must be distinct, their
        biased scores in falling order each within a rounding of the reference's at that place, and in falling
        order within a rounding as the kernel lists them; and its weights are compared with the recipe's on its own
        experts."""
        ids = outputs["topk_ids"].long()
        biased, scores = expected["biased_scores"], expected["scores"]
        failures = {}
        in_range = bool(((ids >= 0) & (ids < biased.shape[-1])).all())
        if not in_range:
            return {"topk_ids": "an expert id out of range"}
        picked = biased.gather(-1, ids)
        top = biased.gather(-1, expected["topk_ids"].long())
        slack = _TIE * (1 + top.abs())
        distinct = bool((ids.sort(-1).values.diff(dim=-1) != 0).all())
        chosen = bool(((picked.sort(-1, descending=True).values - top).abs() <= slack).all())
        ordered = bool((picked[..., :-1] >= picked[..., 1:] - slack[..., 1:]).all())
        if not (distinct and chosen and ordered):
            failures["topk_ids"] = f"distinct {distinct}, among the top {chosen}, in falling order {ordered}"
            return failures
        division_eps, route_scale = expected["scalars"]
        mine = {
            **expected,
            "topk_ids": outputs["topk_ids"],
            "topk_weights": _weights(scores, ids, division_eps, route_scale),
        }
        return super().check(outputs, mine, schema)
