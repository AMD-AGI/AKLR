# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A latent MoE layer's routed half and its shared experts of the same rows, from three references' steps: the
small front's choice and its quantized down projection (the logits as exact sums rounded to float32, aiter's
register top-k with its rank among equal choices, the weights s * (scale / sum) with the sum in slot order; the
exact sums of the down projection rounded to bf16 once, aiter's per-32 MXFP4 quantizer), without the experts' sort,
which aiter's fused MoE does itself; on those rounded rows and that choice situv2_a4w4_moe_prequant's (the SiTUv2
experts); and the shared experts as ``kimi_k3_latent_moe_front_shared``'s reference has them: vLLM's ``KimiMLP``
on one rank, each step rounded to bf16.

A kernel sums the gate's products in float32 in its own order, so where two experts' biased scores are closer than
a float32 sum can tell apart it may choose the other one, and the experts' output of that token is then another
tensor altogether: no noise around the reference's. The check therefore takes a token's choice exactly as the
small front's does (distinct experts, their biased scores, here, descending and the best within ``SCORE_SLACK``,
tied experts in aiter's rank; its weights then these scores of the kernel's experts), and holds ``out`` to the experts' output of the choice it
took: of the kernel's own experts and those weights for such a token, of the reference's for every other. A choice
it does not take fails as a choice, and its token's row of ``out`` is held to the reference's. So a wrong expert,
a wrong weight and a wrong output each still fail: the first two exactly, the last at situv2_a4w4_moe's bound on
the whole tensor. ``shared`` does not depend on the choice and is held to the contract's bound on the whole
tensor, as every output the check does not rewrite."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.situv2_a4w4_moe_prequant.reference import Situv2A4w4MoePrequantReference
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.reference import shared_partial
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.reference import (
    SCORE_SLACK,
    out_of_tie_order,
    quantized,
    renormalized,
    tie_rank,
)

__all__ = ["KimiK3LatentMoeRoutedSharedReference"]

_FP4, _E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
_WEIGHTS = {"w1": _FP4, "w2": _FP4, "w1_scale": _E8M0, "w2_scale": _E8M0}
_LOG2_E = 1.4426950408889634


def _front(x, gate_weight, correction_bias, down_weight, topk_ids, routed_scaling_factor):
    """The choice (``topk_weights``, ``topk_ids``) and the latent projection rounded to MXFP4 (``codes`` and
    ``scales``, as bytes), and for the check: each token's unbiased ``scores`` and ``biased`` scores of every
    expert, the float32 ``logits`` and ``routed_scaling_factor``."""
    rows = x.double()
    logits = (rows @ gate_weight.double().T).float()
    scores = 1.0 / (1.0 + torch.exp2((logits.double() * -_LOG2_E).float()))
    biased = scores + correction_bias.float()
    n_experts, topk = gate_weight.shape[0], topk_ids.shape[-1]
    # the biased scores' bits as integers that order as the floats do, then aiter's rank among equals
    raw = biased.contiguous().view(torch.int32).long()
    order = torch.where(raw >= 0, raw + 2**31, -1 - raw) * 2048
    order = order + 2047 - tie_rank(torch.arange(n_experts, device=x.device))
    chosen = order.sort(dim=-1, descending=True).indices[:, :topk]
    codes, scales = quantized((rows @ down_weight.double().T).to(torch.bfloat16))
    return {
        "topk_weights": renormalized(scores, chosen, routed_scaling_factor),
        "topk_ids": chosen.to(topk_ids.dtype),
        "codes": codes,
        "scales": scales,
        "scores": scores,
        "biased": biased,
        "logits": logits,
        "routed_scaling_factor": torch.tensor(float(routed_scaling_factor)),
    }


def _experts(codes, scales, weights, ids, call):
    """The experts' output of rounded rows (the front's codes and scales, as bytes) under a choice; the experts'
    weights and scales of ``call`` in their dtypes or as bytes."""
    return Situv2A4w4MoePrequantReference().reference(
        hidden_states=codes.view(_FP4),
        a1_scale=scales.view(_E8M0),
        topk_weights=weights,
        topk_ids=ids,
        **{name: call[name].view(dtype) for name, dtype in _WEIGHTS.items()},
        beta=float(call["beta"]),
        linear_beta=float(call["linear_beta"]),
    )["out"]


class KimiK3LatentMoeRoutedSharedReference(OpReference):
    def reference(
        self,
        *,
        x,
        gate_weight,
        correction_bias,
        down_weight,
        shared_gate_up_weight,
        shared_down_weight,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        beta,
        linear_beta,
        routed_scaling_factor=1.0,
        **_,
    ):
        """The four outputs, and for the check: each token's unbiased ``scores`` and ``biased`` scores of every
        expert, the float32 ``logits``, ``routed_scaling_factor``, and what the experts' output of another choice is computed from (the
        rounded rows' ``codes`` and ``scales``, the experts' weights and scales, the two betas). The MXFP4 and e8m0
        tensors among those are bytes: a caller may take every entry to float32, and torch converts neither."""
        front = _front(x, gate_weight, correction_bias, down_weight, topk_ids, routed_scaling_factor)
        call = {
            "w1": w1,
            "w2": w2,
            "w1_scale": w1_scale,
            "w2_scale": w2_scale,
            "beta": torch.tensor(float(beta)),
            "linear_beta": torch.tensor(float(linear_beta)),
        }
        out = _experts(front["codes"], front["scales"], front["topk_weights"], front["topk_ids"], call)
        kept = ("codes", "scales", "scores", "biased", "logits", "routed_scaling_factor")
        return {
            "topk_weights": front["topk_weights"],
            "topk_ids": front["topk_ids"],
            "out": out,
            "shared": shared_partial(x, shared_gate_up_weight, shared_down_weight).to(x.dtype),
            **{name: front[name] for name in kept},
            **call,
            **{name: call[name].view(torch.uint8) for name in _WEIGHTS},
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against what the reference allows of them: a token's choice
        where its experts are distinct and their biased scores, here, descend and are the best within
        ``SCORE_SLACK``, and where experts tie (equal logits, so equal biased scores in any engine) the one aiter
        ranks first comes first and is chosen before an unchosen one (its weights then these scores of the kernel's
        experts, its row of ``out`` the experts' output of that choice). Anything else is held to the reference's
        own output."""
        ids, biased, logits = outputs["topk_ids"].long(), expected["biased"], expected["logits"]
        n_experts = biased.shape[-1]
        are_experts = ((ids >= 0) & (ids < n_experts)).all(dim=-1)
        ids = ids.clamp(0, n_experts - 1)
        is_chosen = torch.zeros_like(biased, dtype=torch.bool).scatter_(-1, ids, True)
        picked = biased.gather(-1, ids)
        is_allowed = (
            are_experts
            & (is_chosen.sum(dim=-1) == ids.shape[-1])
            & (picked[:, :-1] >= picked[:, 1:] - SCORE_SLACK).all(dim=-1)
            & (
                picked.min(dim=-1).values
                >= biased.masked_fill(is_chosen, -torch.inf).max(dim=-1).values - SCORE_SLACK
            )
            & ~out_of_tie_order(ids, biased, logits, is_chosen)
        )
        accepted = dict(expected)
        weights = renormalized(expected["scores"], ids, expected["routed_scaling_factor"])
        accepted["topk_ids"] = torch.where(
            is_allowed.unsqueeze(-1), outputs["topk_ids"], expected["topk_ids"]
        )
        accepted["topk_weights"] = torch.where(is_allowed.unsqueeze(-1), weights, expected["topk_weights"])
        # the tokens whose accepted choice is not the reference's: their experts' output is of that choice
        own = (is_allowed & (ids != expected["topk_ids"].long()).any(dim=-1)).nonzero().squeeze(-1)
        if own.numel():
            accepted["out"] = expected["out"].clone()
            accepted["out"][own] = _experts(
                expected["codes"][own],
                expected["scales"][own],
                weights[own],
                ids[own].to(torch.int32),
                expected,
            ).to(expected["out"].dtype)
        return super().check(outputs, accepted, schema)
