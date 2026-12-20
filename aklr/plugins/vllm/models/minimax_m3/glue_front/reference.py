# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The decode glue's front from the arithmetic: the ranks' sum in rank order rounded to bf16 once, the residual added in
float32, Gemma's RMSNorm rounded to bf16, its MXFP8 copy, the float32 router in float64, sigmoid scores with the
correction bias for the selection, the top-k renormalized and scaled, and aiter's sorted layout of the routes.

What a correct kernel may do differently, ``check`` allows: the norm's sum of squares in its own order (a row's normed
values a bf16 step apart, rarely); a top-k set that differs from the reference's by experts whose selection values are
a rounding from the k-th; so the MXFP8 copy, the routes and the sort are checked against the kernel's own normed rows
and, for the routes, its own ids."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.minimax_m3.moe_layout import moe_sorted_layout
from aklr.plugins.vllm.models.minimax_m3.post_moe.reference import mx_scales

__all__ = ["MinimaxM3GlueFrontReference"]

# an expert whose selection value is within this of the k-th may be in the top-k or not
_TIE = 1e-5
# the contract's topk and block_size axes (MiniMax-M3's routes, the glue's sort): constant
TOPK, BLOCK = 4, 16


def _bf16(x):
    return x.to(torch.bfloat16).float()


def _selection(normed, router_weight, bias):
    """(the sigmoid scores of the float64 router, the selection values: the scores with the correction bias)."""
    scores = torch.sigmoid(normed.double() @ router_weight.double().T)
    return scores, scores + bias.double()


def _route(normed, router_weight, bias, topk, scale):
    """(ids, weights) from float64 logits, ties to the lower expert."""
    scores, selection = _selection(normed, router_weight, bias)
    ids = torch.sort(selection, dim=-1, descending=True, stable=True).indices[:, :topk]
    weights = scores.gather(1, ids)
    return ids, weights / weights.sum(-1, keepdim=True) * scale


def _route_failures(normed, router_weight, bias, ids, weights, topk, scale):
    """The rows (a bool each) whose ids are no top-k of the kernel's own normed rows, and whose weights are not the
    routes' formula for the ids the kernel chose. A row's ids are a top-k where they are in range and distinct, none
    is below the k-th selection value by more than ``_TIE`` and every expert above it by more than ``_TIE`` is among
    them: of experts within ``_TIE`` of the k-th either may be chosen, and nothing else may differ, whatever the row's
    gap to the next expert."""
    scores, selection = _selection(normed, router_weight, bias)
    experts = selection.shape[-1]
    ids = ids.long()
    in_range = ((ids >= 0) & (ids < experts)).all(-1)
    ordered = ids.sort(-1).values
    distinct = (ordered[:, 1:] != ordered[:, :-1]).all(-1)
    safe = ids.clamp(0, experts - 1)
    kth = selection.sort(-1, descending=True).values[:, topk - 1].unsqueeze(-1)
    chosen = torch.zeros_like(selection, dtype=torch.bool).scatter_(1, safe, True)
    top = (
        in_range
        & distinct
        & (selection.gather(1, safe) >= kth - _TIE).all(-1)
        & (chosen | (selection <= kth + _TIE)).all(-1)
    )
    picked = scores.gather(1, safe)
    wanted = picked / picked.sum(-1, keepdim=True) * scale
    close = ((weights.double() - wanted).abs() <= 1e-5 * wanted.abs() + 1e-7).all(-1)
    return ~top, top & ~close


def _mxfp8(rows):
    """``rows`` (bf16 values in float32) in MXFP8: E4M3 values and their E8M0 scales (``mx_scales``)."""
    scales = mx_scales(rows)
    values = rows.unflatten(-1, (-1, 32)) * torch.exp2(127.0 - scales.float()).unsqueeze(-1)
    return values.flatten(-2).to(torch.float8_e4m3fn), scales


def _steps(a, b):
    """Rounding steps between bf16 tensors (a non-finite value must have the reference's bits)."""
    ia, ib = (t.contiguous().view(torch.int16).int() & 0xFFFF for t in (a, b))
    ka, kb = (torch.where(i >> 15 == 1, -(i & 0x7FFF), i & 0x7FFF) for i in (ia, ib))
    finite = torch.isfinite(a.float()) & torch.isfinite(b.float())
    return torch.where(finite, (ka - kb).abs(), (ia != ib).int() << 16)


class MinimaxM3GlueFrontReference(DistOpReference):
    def reference(self, calls, rank):
        call = calls[rank]
        device = call["part"].device
        h = None
        for c in calls:
            part = c["part"].float().to(device)
            h = part if h is None else h + part
        s = _bf16(h) + call["residual"].float()
        rstd = torch.rsqrt(s.square().mean(-1, keepdim=True) + call["eps"])
        normed = _bf16(s * rstd * (1.0 + call["norm_weight"].float()))
        x_q, x_scale = _mxfp8(normed)
        topk, block = TOPK, BLOCK
        experts = call["router_weight"].shape[0]
        ids, weights = _route(
            normed, call["router_weight"], call["correction_bias"], topk, call["routed_scaling_factor"]
        )
        rows = normed.shape[0]
        length = -(-(rows * topk + experts * block - topk) // block) * block  # aiter's moe_sorting's buffers
        sorted_layout = moe_sorted_layout(ids.to(torch.int32), weights.float(), experts, block, length)
        return {
            "residual_out": s.to(torch.bfloat16),
            "normed": normed.to(torch.bfloat16),
            "x_q": x_q,
            "x_scale": x_scale,
            "topk_ids": ids.to(torch.int32),
            "topk_weights": weights.float(),
            **sorted_layout,
            "moe_buf": torch.zeros_like(call["part"]),
            # for check: the router and the routed scale (the routes of the kernel's own normed rows), the experts
            # and the sort's block
            "_router": call["router_weight"],
            "_bias": call["correction_bias"],
            "_layout": torch.tensor([experts, block, call["routed_scaling_factor"]], dtype=torch.float64),
        }

    def check(self, outputs, expected, schema):
        """residual_out and normed within a bf16 step of the reference's, in at most 1 of 10,000 values (8 at the
        least); the MXFP8 copy exactly the kernel's normed rows', every row's top-k ids a top-k of them through the
        float64 router (they may differ from the reference's only by experts within a rounding of the k-th selection
        value) with the weights within 1e-5 of the routes' formula for the ids it chose, the sort (up to
        ``num_valid_ids[0]`` entries and ``num_valid_ids[0] / block`` blocks, past which it is not written) exactly
        ``moe_sorted_layout`` of the kernel's own routes, moe_buf zero."""
        failures = {}
        for name in ("residual_out", "normed"):
            steps = _steps(outputs[name], expected[name])
            n, worst = int((steps > 0).sum()), int(steps.max()) if steps.numel() else 0
            if worst > 1 or n > max(8, steps.numel() // 10000):
                failures[name] = f"{n} values differ, by up to {worst} bf16 steps"
        normed = outputs["normed"].float()
        x_q, x_scale = _mxfp8(normed)
        if not torch.equal(outputs["x_scale"], x_scale):
            failures["x_scale"] = (
                f"{int((outputs['x_scale'] != x_scale).sum())} scales differ from the normed rows'"
            )
        if not torch.equal(outputs["x_q"].view(torch.uint8), x_q.view(torch.uint8)):
            failures["x_q"] = (
                f"{int((outputs['x_q'].view(torch.uint8) != x_q.view(torch.uint8)).sum())} values differ"
            )
        # the routes of the kernel's own normed rows: a row's normed values a bf16 step apart move its logits
        experts, block, scale = expected["_layout"].tolist()
        experts, block = int(experts), int(block)
        router, bias = (expected[k].to(normed.device) for k in ("_router", "_bias"))
        bad_ids, bad_weights = _route_failures(
            normed, router, bias, outputs["topk_ids"], outputs["topk_weights"], TOPK, scale
        )
        if bad_ids.any():
            failures["topk_ids"] = f"top-k ids are no top-k of the normed rows in {int(bad_ids.sum())} rows"
        if bad_weights.any():
            failures["topk_weights"] = (
                f"top-k weights are not the routes' formula's in {int(bad_weights.sum())} rows"
            )
        layout = moe_sorted_layout(
            outputs["topk_ids"], outputs["topk_weights"], experts, block, outputs["sorted_ids"].shape[0]
        )
        n = int(layout["num_valid_ids"][0])
        if not (
            torch.equal(layout["num_valid_ids"], outputs["num_valid_ids"])
            and torch.equal(layout["sorted_ids"][:n], outputs["sorted_ids"][:n])
            and torch.equal(layout["sorted_weights"][:n], outputs["sorted_weights"][:n])
            and torch.equal(
                layout["sorted_expert_ids"][: n // block], outputs["sorted_expert_ids"][: n // block]
            )
        ):
            failures["sorted_ids"] = "the sort is not moe_sorting's of the kernel's routes"
        if not bool((outputs["moe_buf"] == 0).all()):
            failures["moe_buf"] = "moe_buf is not zero"
        return failures
