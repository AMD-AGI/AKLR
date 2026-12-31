# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = ["GEMM_SLACK", "WEIGHT_TOLERANCE", "DeepseekV4RouterGateReference", "accepted_routing"]

# topk_weights' absolute and relative tolerance, deepseek_v4_router@1.0's
WEIGHT_TOLERANCE = 1e-4

# How far a kernel's float32 sum of a logit may lie from the exact one, relative to the sum of its terms' magnitudes:
# a bf16 product is exact in float32, and a float32 sum in k-blocks, split-K partials or a tree errs by a few 2**-24
# of it (4e-8 for 64-column blocks summed in turn at DeepSeek-V4.1's 5120 columns), 2**-20 with room to spare. Where
# the exact sum lies within this of a bf16 rounding boundary, the kernel's logit may round to either neighbour: about
# one logit in fifteen of DeepSeek-V4.1's, and a token's routing in a hundred or so follows.
GEMM_SLACK = 2.0**-20


def _bf16(x):
    """``x`` (float64) to bf16, nearest even, by way of float32."""
    return x.float().to(torch.bfloat16)


def _scores(logits):
    """sqrt(softplus(logits)) in float32 as deepseek_v4_router@1.0's reference has it."""
    x = logits.float().clamp(max=torch.finfo(torch.float32).max)
    softplus = torch.where(
        x > 20.0, x, torch.log2(1.0 + torch.exp2(x * 1.4426950408889634)) * 0.6931471805599453
    )
    return softplus.sqrt()


class DeepseekV4RouterGateReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        gate_weight,
        correction_bias,
        topk_ids,
        n_shared,
        renormalize,
        num_token_non_padded=None,
        routed_scaling_factor=1.0,
        shared_scale=1.0,
        **_,
    ):
        """topk_weights and topk_ids: deepseek_v4_router@1.0's routing of the logits hidden_states @
        gate_weight.T, summed exactly (float64, exact for these products and sums) and rounded to bf16, nearest
        even. And what the check reads: the logits each kernel's float32 sum may round to (``logits_low``,
        ``logits_high``: the bf16 roundings of the exact sum minus and plus GEMM_SLACK times its terms'
        magnitudes), the bias, and (renormalize, routed_scaling_factor, n_shared, the real rows)."""
        x, w = hidden_states.double(), gate_weight.double()
        exact = x @ w.t()
        slack = (x.abs() @ w.abs().t()) * GEMM_SLACK
        routing = DeepseekV4RouterReference().reference(
            router_logits=_bf16(exact),
            correction_bias=correction_bias,
            topk_ids=topk_ids,
            n_shared=n_shared,
            renormalize=renormalize,
            num_token_non_padded=num_token_non_padded,
            routed_scaling_factor=routed_scaling_factor,
            shared_scale=shared_scale,
        )
        n_real = -1 if num_token_non_padded is None else int(num_token_non_padded.reshape(-1)[0])
        return {
            **routing,
            "logits_low": _bf16(exact - slack).float(),
            "logits_high": _bf16(exact + slack).float(),
            "bias": correction_bias.float(),
            "routing": torch.tensor(
                [float(bool(renormalize)), float(routed_scaling_factor), float(n_shared), float(n_real)],
                dtype=torch.float64,
            ),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against the routing the reference allows of it
        (``accepted_routing``): a logit within a float32 sum's error of a bf16 rounding boundary rounds either
        way."""
        return super().check(outputs, accepted_routing(outputs, expected), schema)


def accepted_routing(outputs, expected):
    """``expected`` with, token by token, the kernel's routing in place of the reference's where some rounding of
    the logits the reference allows (each between its ``logits_low`` and ``logits_high``) explains it.

    Only real rows whose ids differ from the reference's, or whose weights lie past WEIGHT_TOLERANCE of them, are
    looked at. Their routed ids are accepted when they are distinct experts and, by biased score intervals over
    those logits, every expert can rank at or above each one in a later slot and each one not chosen; two
    experts whose scores are fixed (the logit rounds one way) and equal keep the reference's order, which is
    aiter's. Their shared columns stay the reference's. Their routed weights are then held to the interval the
    scores of those logits span: renormalized, a weight is least with its own score low and the others high."""
    renormalize, scale, n_shared, n_real = expected["routing"].tolist()
    ref_ids, ref_weights = expected["topk_ids"], expected["topk_weights"]
    device = ref_ids.device
    ids = outputs["topk_ids"].to(device=device, dtype=ref_ids.dtype)
    weights = outputs["topk_weights"].to(device=device, dtype=torch.float32)
    n_tokens, n_slots = ref_ids.shape
    topk = n_slots - int(n_shared)
    rows = n_tokens if n_real < 0 else max(0, min(n_tokens, int(n_real)))
    tolerance = WEIGHT_TOLERANCE + WEIGHT_TOLERANCE * ref_weights.abs()
    differ = (ids != ref_ids).any(dim=-1) | ((weights - ref_weights).abs() > tolerance).any(dim=-1)
    differ[rows:] = False
    flagged = differ.nonzero().flatten()
    if flagged.numel() == 0:
        return expected

    bias = expected["bias"].to(device)
    s_low, s_high = (_scores(expected[name].to(device)[flagged]) for name in ("logits_low", "logits_high"))
    low, high = s_low + bias, s_high + bias
    n_experts = low.shape[-1]
    picked = ids[flagged, :topk].long()
    are_experts = ((picked >= 0) & (picked < n_experts)).all(dim=-1)
    picked = picked.clamp(0, n_experts - 1)
    chosen = torch.zeros_like(low, dtype=torch.bool).scatter_(-1, picked, True)
    distinct = chosen.sum(dim=-1) == topk
    # each expert's slot in the reference's routing, topk past it for one it did not choose
    ref_slot = torch.full_like(low, topk, dtype=torch.long)
    ref_slot.scatter_(
        -1, ref_ids[flagged, :topk].long(), torch.arange(topk, device=device).expand(len(flagged), -1)
    )

    def may_precede(a_high, a_low, a_slot, b_high, b_low, b_slot):
        """Whether expert a may rank before expert b: above it for some rounding, or level with it, unless both
        are fixed and equal and the reference ranks b first."""
        level_fixed = (a_high == a_low) & (b_high == b_low) & (a_high == b_low)
        return (a_high > b_low) | ((a_high == b_low) & ~(level_fixed & (b_slot < a_slot)))

    c_high, c_low, c_slot = high.gather(-1, picked), low.gather(-1, picked), ref_slot.gather(-1, picked)
    later = torch.ones(topk, topk, dtype=torch.bool, device=device).triu(diagonal=1)
    in_order = (
        (
            may_precede(
                *(t.unsqueeze(-1) for t in (c_high, c_low, c_slot)),
                *(t.unsqueeze(-2) for t in (c_high, c_low, c_slot)),
            )
            | ~later
        )
        .flatten(1)
        .all(dim=-1)
    )
    above_rest = (
        (
            may_precede(
                *(t.unsqueeze(-1) for t in (c_high, c_low, c_slot)),
                *(t.unsqueeze(-2) for t in (high, low, ref_slot)),
            )
            | chosen.unsqueeze(-2)
        )
        .flatten(1)
        .all(dim=-1)
    )
    accepted = are_experts & distinct & in_order & above_rest
    if not bool(accepted.any()):
        return expected

    rows_ok = flagged[accepted]
    p = picked[accepted]
    lo_s, hi_s = s_low[accepted].gather(-1, p), s_high[accepted].gather(-1, p)
    if renormalize:
        tot_lo, tot_hi = lo_s.sum(dim=-1, keepdim=True), hi_s.sum(dim=-1, keepdim=True)
        w_min = lo_s / (lo_s + tot_hi - hi_s).clamp(min=1e-20)
        w_max = hi_s / (hi_s + tot_lo - lo_s).clamp(min=1e-20)
    else:
        w_min, w_max = lo_s, hi_s
    w_min, w_max = w_min * scale, w_max * scale
    w_min, w_max = torch.minimum(w_min, w_max), torch.maximum(w_min, w_max)

    accepted_ids, accepted_weights = ref_ids.clone(), ref_weights.clone()
    accepted_ids[rows_ok, :topk] = p.to(ref_ids.dtype)
    accepted_weights[rows_ok, :topk] = torch.minimum(torch.maximum(weights[rows_ok, :topk], w_min), w_max)
    return {**expected, "topk_ids": accepted_ids, "topk_weights": accepted_weights}
