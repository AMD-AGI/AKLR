# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The latent-MoE front in float32 on the inputs' device: the logits as float32 products of the bf16 rows and gate,
aiter's register top-k of them (s = 1 / (1 + 2^(float32(-log2(e) x))), the choice by s + bias with aiter's rank among
equal choices, weights s * (scale / sum) with the sum in slot order), the down projection's float32 product rounded
to bf16 (the one rounding every kernel makes).

A kernel sums each product in float32 in its own order, so its logits and with them its choice may round apart
from these: the check holds the choice to these scores within ``SCORE_SLACK`` (the weights then to these scores of
the kernel's experts) and to aiter's rank among experts whose logits and biased scores are equal (``tie_rank``),
and the logits and the latent rows to the contract's bounds."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "SCORE_SLACK",
    "KimiK3LatentMoeFrontFp8Reference",
    "KimiK3LatentMoeFrontReference",
    "renormalized",
    "tie_rank",
]

# what two biased scores may differ by and still rank either way: the order of a float32 sum moves a score by about
# 1e-6 at Kimi-K3's 7168 columns
SCORE_SLACK = 2.0**-13
_LOG2_E = 1.4426950408889634


def tie_rank(experts):
    """aiter's rank among equal choices, the lower first (its ``legacy_topk_tie_rank``): an expert sits in lane
    (expert // 4) % 64 of its register kernel, element expert % 4 of the lane's group expert // 256; the lanes rank
    by the priority of the kernel's reduction tree, then the position in the lane."""
    vec4 = experts >> 2
    lane = vec4 & 63
    low = (lane & 3) ^ (((lane >> 2) & 1) * 3)
    middle = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    lane_rank = (~lane & 0x38) | middle | low
    return (lane_rank << 5) | ((vec4 >> 6) << 2) | (experts & 3)


def renormalized(scores, chosen, routed_scaling_factor):
    """The chosen experts' unbiased scores times scale / sum, the sum in slot order; zeros where it is not positive."""
    picked = scores.gather(-1, chosen.long())
    total = picked[:, 0].clone()
    for slot in range(1, picked.shape[1]):
        total = total + picked[:, slot]
    factor = torch.as_tensor(routed_scaling_factor, dtype=torch.float32, device=scores.device) / total
    return torch.where((total > 0).unsqueeze(-1), picked * factor.unsqueeze(-1), torch.zeros_like(picked))


class KimiK3LatentMoeFrontReference(OpReference):
    def reference(
        self, *, x, gate_weight, correction_bias, down_weight, topk_ids, routed_scaling_factor=1.0, **_
    ):
        """The four outputs, and for the check: each token's unbiased ``scores`` and ``biased`` scores of every
        expert, and ``routed_scaling_factor``."""
        rows = x.float()
        logits = rows @ gate_weight.float().T
        scores = 1.0 / (1.0 + torch.exp2(logits * -_LOG2_E))
        biased = scores + correction_bias.float()
        n_experts, topk = gate_weight.shape[0], topk_ids.shape[-1]
        # the biased scores' bits as integers that order as the floats do, then aiter's rank among equals
        raw = biased.contiguous().view(torch.int32).long()
        order = torch.where(raw >= 0, raw + 2**31, -1 - raw) * 2048
        order = order + 2047 - tie_rank(torch.arange(n_experts, device=x.device))
        chosen = order.sort(dim=-1, descending=True).indices[:, :topk]
        return {
            "logits": logits,
            "topk_weights": renormalized(scores, chosen, routed_scaling_factor),
            "topk_ids": chosen.to(topk_ids.dtype),
            "latent": (rows @ down_weight.float().T).to(x.dtype),
            "scores": scores,
            "biased": biased,
            "routed_scaling_factor": torch.tensor(float(routed_scaling_factor)),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against what the reference allows of them: a token's choice
        where its experts are distinct and their biased scores, here, descend and are the best within
        ``SCORE_SLACK``, and where experts tie (equal logits, so equal biased scores in any engine) the one aiter
        ranks first comes first and is chosen before an unchosen one (its weights then these scores of the kernel's
        experts). Anything else is held to the reference's own output."""
        ids, biased, logits = outputs["topk_ids"].long(), expected["biased"], expected["logits"]
        n_experts = biased.shape[-1]
        are_experts = ((ids >= 0) & (ids < n_experts)).all(dim=-1)
        ids = ids.clamp(0, n_experts - 1)
        is_chosen = torch.zeros_like(biased, dtype=torch.bool).scatter_(-1, ids, True)
        picked, picked_logits, ranks = biased.gather(-1, ids), logits.gather(-1, ids), tie_rank(ids)
        is_allowed = (
            are_experts
            & (is_chosen.sum(dim=-1) == ids.shape[-1])
            & (picked[:, :-1] >= picked[:, 1:] - SCORE_SLACK).all(dim=-1)
            & (
                picked.min(dim=-1).values
                >= biased.masked_fill(is_chosen, -torch.inf).max(dim=-1).values - SCORE_SLACK
            )
            & ~_out_of_tie_order(picked, picked_logits, ranks, biased, logits, is_chosen)
        ).unsqueeze(-1)
        accepted = dict(expected)
        accepted["topk_ids"] = torch.where(is_allowed, outputs["topk_ids"], expected["topk_ids"])
        accepted["topk_weights"] = torch.where(
            is_allowed,
            renormalized(expected["scores"], ids, expected["routed_scaling_factor"]),
            expected["topk_weights"],
        )
        return super().check(outputs, accepted, schema)


def _out_of_tie_order(picked, picked_logits, ranks, biased, logits, is_chosen):
    """Per token, whether its choice breaks aiter's rank among tied experts (equal logits and biased scores): a
    later slot ranked before an earlier one, or an unchosen expert ranked before a chosen one."""
    ties = (picked.unsqueeze(-1) == picked.unsqueeze(-2)) & (
        picked_logits.unsqueeze(-1) == picked_logits.unsqueeze(-2)
    )
    later = torch.ones_like(ties[0], dtype=torch.bool).triu(diagonal=1)
    slots_out_of_order = (ties & later & (ranks.unsqueeze(-1) > ranks.unsqueeze(-2))).flatten(1).any(dim=-1)
    all_ranks = tie_rank(torch.arange(biased.shape[-1], device=biased.device))
    unchosen_ties = (
        (biased.unsqueeze(-2) == picked.unsqueeze(-1))
        & (logits.unsqueeze(-2) == picked_logits.unsqueeze(-1))
        & ~is_chosen.unsqueeze(-2)
    )
    passed_over = (unchosen_ties & (all_ranks < ranks.unsqueeze(-1))).flatten(1).any(dim=-1)
    return slots_out_of_order | passed_over


class KimiK3LatentMoeFrontFp8Reference(KimiK3LatentMoeFrontReference):
    def reference(self, *, down_weight, down_scale, **kwargs):
        """kimi_k3_latent_moe_front's, on the down weight's codes times their row scales in float32 (exactly)."""
        return super().reference(down_weight=down_weight.float() * down_scale.float(), **kwargs)
