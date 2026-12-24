# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""muse_spark_moe's reference on the rank's own routes; the other routes keep routed's values, bit for bit.
With ``rows`` 'mxfp4' the experts' half of that reference on the values ``a1`` and ``a1_scale`` stand for:
rounding them to MXFP4 again, as the experts' reference does to its input, gives the same values."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight
from aklr.plugins.vllm.models.muse_spark.reference import MuseSparkMoeReference, route_outputs

__all__ = ["MuseSparkMoeOwnedReference", "route_slots"]

_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def route_slots(topk_ids, expert_mask):
    """Each route's expert as its rank among the experts expert_mask gives this rank, -1 for another rank's."""
    owned = expert_mask != 0
    slots = torch.where(owned, owned.int().cumsum(0) - 1, -1)
    return slots[topk_ids.long()].to(torch.int32)


def _changed_routes(actual, expected):
    """Per route, whether any element's bits differ (a NaN equals itself, -0 differs from 0)."""
    as_bits = _BITS[actual.element_size()]
    return (actual.contiguous().view(as_bits) != expected.contiguous().view(as_bits)).any(-1)


class MuseSparkMoeOwnedReference(OpReference):
    def reference(self, *, routed, topk_ids, expert_mask, rows="pooled", a1=None, a1_scale=None, **call):
        """route_slots, and routed with each owned route's expert output."""
        if rows == "mxfp4":
            # an MXFP4 value is a bf16 value too: the rows in hidden_states' dtype, as the experts take them
            normalized = mxfp4_weight(a1, a1_scale).to(call["hidden_states"].dtype)
            weights = {name: call[name] for name in ("w1", "w1_scale", "w2", "w2_scale")}
            out = route_outputs(normalized, topk_ids=topk_ids, expert_mask=expert_mask, **weights)
        else:
            out = MuseSparkMoeReference().reference(topk_ids=topk_ids, expert_mask=expert_mask, **call)["out"]
        slots = route_slots(topk_ids, expert_mask)
        written = torch.where((slots >= 0).unsqueeze(-1), out.to(routed.dtype), routed)
        return {"route_slots": slots, "routed": written}

    def check(self, outputs, expected, schema):
        """route_slots equal; of routed, the routes the rank does not own (the reference's route_slots below 0)
        bit-equal to what routed held, and the owned routes alone within routed's bound: the kept routes, seven
        in eight, add neither signal nor noise to it."""
        tensors = schema.tensors()
        failures = {}
        slots = expected["route_slots"]
        is_equal, detail = tensors["route_slots"].error_bounds[0][1].compare(outputs["route_slots"], slots)
        if not is_equal:
            failures["route_slots"] = detail
        owned = slots >= 0
        actual, wanted = outputs["routed"], expected["routed"]
        changed = int((_changed_routes(actual, wanted) & ~owned).sum())
        is_within, detail = tensors["routed"].error_bounds[0][1].compare(actual[owned], wanted[owned])
        if changed or not is_within:
            kept = int((~owned).sum())
            failures["routed"] = f"owned routes: {detail}; {changed} of {kept} kept routes written"
        return failures
