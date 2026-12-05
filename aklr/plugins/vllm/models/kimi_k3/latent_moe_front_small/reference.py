# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The small latent-MoE front from amd_kernels' two contracts, written here from their text (amd_kernels is not
imported): the router's ``moe/router_sigmoid_bias_top16_e896_h7168/reference.py`` (the logits as exact sums rounded
to float32, aiter's register top-k: s = 1 / (1 + 2^(float32(-log2(e) x))), the choice by s + bias with aiter's rank
among equal choices, weights s * (scale / sum) with the sum in slot order, and the BM=16 sort in aiter's presorted
layout) and the down projection's ``gemm/bf16_latent_down_mxfp4_quant_k7168_n3584/reference.py`` (the exact sums
rounded to bf16 once, aiter's per-32 MXFP4 quantizer).

A kernel sums each product in float32 in its own order, so its choice and its bf16 projection may round apart from
these: the check holds the choice to these scores within ``SCORE_SLACK``, the sort bit for bit to the kernel's own
choice sorted, and the codes and scales element by element to those of a projection within one bf16 step of this
one."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "SCORE_SLACK",
    "KimiK3LatentMoeFrontSmallReference",
    "allowed_quantization",
    "quantized",
    "renormalized",
    "sorted_rows",
    "tie_rank",
]

# what two biased scores may differ by and still rank either way (the latent-MoE front's slack: the order of a
# float32 sum moves a score by about 1e-6 at Kimi-K3.1's 7168 columns)
SCORE_SLACK = 2.0**-13
_LOG2_E = 1.4426950408889634
_BLOCK = 16  # rows of a sorted block (aiter's BM)
_GROUP = 32  # columns sharing an MXFP4 scale
_SCALE_FLOOR = 92  # the least e8m0 exponent aiter's quantizer writes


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


def sorted_rows(topk_ids, topk_weights, *, n_experts, n_rows):
    """The BM=16 sort of a choice in aiter's presorted layout: the experts in order, each one's routes in (token,
    slot) order from a row that is a multiple of 16; a route's row holds token | slot << 24, its weight and its
    token; every other row is a padding row (token n_tokens, weight 0); sorted_expert_ids the expert of each block
    in use, 0 after; num_valid_ids (rows in use, n_tokens); reverse_sorted each route's row by token * topk + slot."""
    m, topk = topk_ids.shape
    device = topk_ids.device
    expert = topk_ids.reshape(-1).long()
    counts = torch.bincount(expert, minlength=n_experts)
    blocks = (counts + _BLOCK - 1) // _BLOCK
    first_row = (blocks.cumsum(0) - blocks) * _BLOCK
    # a route's place among its expert's: the routes of a lower (token, slot) with the same expert
    by_expert = torch.sort(expert * (m * topk) + torch.arange(m * topk, device=device)).indices
    place = torch.empty_like(expert)
    place[by_expert] = torch.arange(m * topk, device=device) - (counts.cumsum(0) - counts)[expert[by_expert]]
    row = first_row[expert] + place
    token = torch.arange(m * topk, device=device) // topk
    slot = torch.arange(m * topk, device=device) % topk
    tokens = torch.full((n_rows,), m, dtype=torch.int32, device=device)
    tokens[row] = (token | (slot << 24)).to(torch.int32)
    weights = torch.zeros(n_rows, dtype=torch.float32, device=device)
    weights[row] = topk_weights.reshape(-1).float()
    m_indices = torch.full((n_rows,), m, dtype=torch.int32, device=device)
    m_indices[row] = token.to(torch.int32)
    experts = torch.zeros(n_rows // _BLOCK, dtype=torch.int32, device=device)
    in_use = torch.repeat_interleave(torch.arange(n_experts, device=device), blocks)
    experts[: in_use.numel()] = in_use.to(torch.int32)
    return {
        "sorted_token_ids": tokens,
        "sorted_weights": weights,
        "sorted_expert_ids": experts,
        "num_valid_ids": torch.tensor([int(blocks.sum()) * _BLOCK, m], dtype=torch.int32, device=device),
        "m_indices": m_indices,
        "reverse_sorted": row.to(torch.int32),
    }


def _exponents(amax):
    """The e8m0 exponent of each group's largest magnitude: that of float32(amax * float32(1 / 6)) rounded up to a
    power of two, at least ``_SCALE_FLOOR``."""
    raw = (amax * torch.tensor(1 / 6, dtype=torch.float32, device=amax.device)).contiguous().view(torch.int32)
    return ((raw >> 23) + ((raw & 0x7FFFFF) != 0).to(torch.int32)).clamp(min=_SCALE_FLOOR)


def _codes(values, exponents):
    """The e2m1 code of each float32 value over its group's scale 2^(exponent - 127): the nearest of 0, 0.5, 1, 1.5,
    2, 3, 4, 6 (a tie to the even code, past 6 to 6) in bits 0..2, the sign (zero's too) in bit 3."""
    q = values / (exponents << 23).contiguous().view(torch.float32).unsqueeze(-1)
    a = q.abs()
    code = (a > 0.25).int() + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)
    return code + 8 * torch.signbit(q)


def _packed(codes):
    """Codes [rows, columns] as bytes: column 2i in the low nibble, 2i + 1 in the high one."""
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)


def quantized(latent):
    """(codes, scales) of a bf16 projection [rows, columns]: aiter's ``per_1x32_mx_quant_hip`` (fp4x2, unshuffled)."""
    rows, columns = latent.shape
    values = latent.float().view(rows, columns // _GROUP, _GROUP)
    exponents = _exponents(values.abs().amax(-1))
    return _packed(_codes(values, exponents).view(rows, columns)), exponents.to(torch.uint8)


def _steps(latent):
    """Each bf16 value's neighbours: (one step toward zero, one step away from zero), as float32; zero stays zero
    toward zero, the largest magnitude stays away from zero."""
    magnitude = latent.view(torch.int16).int() & 0x7FFF
    sign = latent.view(torch.int16).int() & 0x8000

    def bf16(words):  # 16-bit words as bf16 values
        return (
            torch.where(words >= 0x8000, words - 0x10000, words).to(torch.int16).view(torch.bfloat16).float()
        )

    return bf16((magnitude - 1).clamp(min=0) | sign), bf16((magnitude + 1).clamp(max=0x7F7F) | sign)


def _unpacked(codes):
    """Bytes [rows, columns / 2] as codes [rows, columns]."""
    return torch.stack((codes & 15, codes >> 4), dim=-1).view(codes.shape[0], -1).int()


class KimiK3LatentMoeFrontSmallReference(OpReference):
    quantized = staticmethod(quantized)

    def reference(
        self,
        *,
        x,
        gate_weight,
        correction_bias,
        down_weight,
        topk_ids,
        sorted_token_ids,
        routed_scaling_factor=1.0,
        **_,
    ):
        """The ten outputs, and for the check: each token's unbiased ``scores`` and ``biased`` scores of every expert,
        the bf16 ``latent`` projection the codes are of, and ``routed_scaling_factor``."""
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
        weights = renormalized(scores, chosen, routed_scaling_factor)
        latent = (rows @ down_weight.double().T).to(torch.bfloat16)
        codes, scales = quantized(latent)
        return {
            "topk_weights": weights,
            "topk_ids": chosen.to(topk_ids.dtype),
            **sorted_rows(chosen, weights, n_experts=n_experts, n_rows=sorted_token_ids.shape[0]),
            "codes": codes,
            "scales": scales,
            "scores": scores,
            "biased": biased,
            "latent": latent,
            "routed_scaling_factor": torch.tensor(float(routed_scaling_factor)),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against what the reference allows of them: a token's choice
        where its experts are distinct and their biased scores, here, descend and are the best within
        ``SCORE_SLACK`` (its weights then these scores of the kernel's experts); the sort of the kernel's own choice
        and weights, bit for bit; each group's scale where some projection within one bf16 step of this one gives
        it, and each code where one of the element's three values gives it under the kernel's scale. Anything else
        is held to the reference's own output."""
        ids, biased = outputs["topk_ids"].long(), expected["biased"]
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
        ).unsqueeze(-1)
        accepted = dict(expected)
        accepted["topk_ids"] = torch.where(is_allowed, outputs["topk_ids"], expected["topk_ids"])
        accepted["topk_weights"] = torch.where(
            is_allowed,
            renormalized(expected["scores"], ids, expected["routed_scaling_factor"]),
            expected["topk_weights"],
        )
        if bool(is_allowed.all()):
            accepted |= sorted_rows(
                outputs["topk_ids"],
                outputs["topk_weights"],
                n_experts=n_experts,
                n_rows=expected["sorted_token_ids"].shape[0],
            )
        accepted["scales"], accepted["codes"] = allowed_quantization(
            outputs["scales"], outputs["codes"], expected["latent"], expected["scales"], expected["codes"]
        )
        return super().check(outputs, accepted, schema)


def renormalized(scores, chosen, routed_scaling_factor):
    """The chosen experts' unbiased scores times scale / sum, the sum in slot order; zeros where it is not positive."""
    picked = scores.gather(-1, chosen.long())
    total = picked[:, 0].clone()
    for slot in range(1, picked.shape[1]):
        total = total + picked[:, slot]
    factor = torch.as_tensor(routed_scaling_factor, dtype=torch.float32, device=scores.device) / total
    return torch.where((total > 0).unsqueeze(-1), picked * factor.unsqueeze(-1), torch.zeros_like(picked))


def allowed_quantization(scales, codes, latent, reference_scales, reference_codes):
    """(scales, codes) a kernel is held to: its own where a projection within one bf16 step of ``latent`` gives
    them, the reference's elsewhere."""
    rows, columns = latent.shape
    grouped = (rows, columns // _GROUP, _GROUP)
    toward, away = (t.view(grouped) for t in _steps(latent))
    least, most = _exponents(toward.abs().amax(-1)), _exponents(away.abs().amax(-1))
    exponents = scales.int()
    scale_allowed = (exponents >= least) & (exponents <= most)
    used = torch.where(scale_allowed, exponents, reference_scales.int())
    given = _unpacked(codes).view(grouped)
    code_allowed = torch.zeros_like(given, dtype=torch.bool)
    for values in (toward, latent.float().view(grouped), away):
        code_allowed |= _codes(values, used) == given
    code_allowed &= scale_allowed.unsqueeze(-1)
    held = torch.where(code_allowed, given, _unpacked(reference_codes).view(grouped)).view(rows, columns)
    return torch.where(scale_allowed, scales, reference_scales), _packed(held)
