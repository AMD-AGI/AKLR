# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["DeepseekV4RouterReference", "KimiK3RouterReference", "kimi_k3_routing"]


class DeepseekV4RouterReference(OpReference):
    def reference(
        self,
        *,
        router_logits,
        correction_bias,
        topk_ids,
        n_shared,
        renormalize,
        num_token_non_padded=None,
        routed_scaling_factor=1.0,
        shared_scale=1.0,
        **_,
    ):
        """topk_weights and topk_ids: each token's topk routed experts by biased sqrtsoftplus score,
        then the shared experts; padded rows keep only the shared ids.

        Rounding points of the op: the score sqrt(softplus(x)) and the biased score are float32, as
        aiter's topk_gating computes them (+inf clamped to FLT_MAX, softplus(x) = x past 20), and equal
        biased scores rank as aiter's wave64 kernel ranks them. Lane l holds experts l, l + 64, ...;
        each lane orders its experts with aiter's sorting network (compare-and-swap only on a strictly
        smaller value, so equal values keep the network's order, not the ids'), and the lanes' lists
        merge by value, the lower lane first on equal values. Distinct bf16 logits can round to one
        float32 score, so the ranking is part of the op. The renormalization divides by the weights'
        sum floored at 1e-20, as the kernel does, in float32 like the kernel.
        """
        n_experts, topk = router_logits.shape[1], topk_ids.shape[-1] - n_shared
        x = router_logits.float().clamp(max=torch.finfo(torch.float32).max)
        softplus = torch.where(
            x > 20.0, x, torch.log2(1.0 + torch.exp2(x * 1.4426950408889634)) * 0.6931471805599453
        )
        scores = softplus.sqrt()
        chosen = _aiter_topk_order(scores + correction_bias.float(), topk)
        weights = scores.gather(-1, chosen)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        weights = weights * routed_scaling_factor

        n_tokens = x.shape[0]
        shared_ids = torch.arange(n_experts, n_experts + n_shared, dtype=chosen.dtype, device=x.device)
        ids = torch.cat([chosen, shared_ids.expand(n_tokens, n_shared)], dim=-1)
        shared_weights = torch.full((n_tokens, n_shared), shared_scale, dtype=torch.float32, device=x.device)
        weights = torch.cat([weights, shared_weights], dim=-1)

        if num_token_non_padded is not None:
            n_real = int(num_token_non_padded.reshape(-1)[0])
            padded = torch.arange(n_tokens, device=x.device) >= n_real
            ids[padded, :topk] = 0
            weights[padded] = 0
        return {"topk_weights": weights, "topk_ids": ids.to(topk_ids.dtype)}


# aiter's sort_network_desc<EPT> comparator pairs, by experts per lane (64, 128, 256, 384 experts)
_SORT_NETWORK = {
    1: (),
    2: ((0, 1),),
    4: ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)),
    6: ((0, 1), (2, 3), (4, 5), (0, 2), (1, 4), (3, 5), (0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (2, 3)),
}


def _aiter_topk_order(biased, topk):
    """The ids of each row's topk largest biased scores, in aiter's order (the reference's docstring)."""
    n_rows, n_experts = biased.shape
    per_lane = n_experts // 64
    # [rows, lane, slot]: lane l, slot j holds expert l + 64 * j
    values = biased.view(n_rows, per_lane, 64).transpose(1, 2).clone()
    ids = (
        torch.arange(n_experts, device=biased.device)
        .view(per_lane, 64)
        .t()
        .expand(n_rows, 64, per_lane)
        .clone()
    )
    for i, j in _SORT_NETWORK[per_lane]:
        swap = values[..., i] < values[..., j]
        vi, vj = values[..., i].clone(), values[..., j].clone()
        ii, ij = ids[..., i].clone(), ids[..., j].clone()
        values[..., i], values[..., j] = torch.where(swap, vj, vi), torch.where(swap, vi, vj)
        ids[..., i], ids[..., j] = torch.where(swap, ij, ii), torch.where(swap, ii, ij)
    # flattened lane-major: a stable descending sort by value keeps the lower lane, then the
    # earlier slot of its sorted list, first on equal values
    order = values.reshape(n_rows, -1).sort(dim=-1, descending=True, stable=True).indices[:, :topk]
    return ids.reshape(n_rows, -1).gather(-1, order)


# aiter's wave64 traversal rank of a lane (route_radix4's kAiterTieLaneRank)
_AITER_TIE_LANE_RANK = (
    56, 57, 58, 59, 63, 62, 61, 60, 52, 53, 54, 55, 51, 50, 49, 48, 40, 41, 42, 43, 47, 46,
    45, 44, 36, 37, 38, 39, 35, 34, 33, 32, 24, 25, 26, 27, 31, 30, 29, 28, 20, 21, 22, 23,
    19, 18, 17, 16, 8, 9, 10, 11, 15, 14, 13, 12, 4, 5, 6, 7, 3, 2, 1, 0,
)  # fmt: skip


def _tie_priority(n_experts, device):
    """route_radix4's tie_priority: where each expert falls in aiter's traversal (groups of four experts on a
    lane, 224 groups cyclically over 64 lanes)."""
    expert = torch.arange(n_experts, device=device)
    group, sub = expert // 4, expert % 4
    lane, bank = group % 64, group // 64
    rank = torch.tensor(_AITER_TIE_LANE_RANK, device=device)[lane]
    group_rank = torch.where(rank < 32, rank * 3 + bank, 96 + (rank - 32) * 4 + bank)
    return group_rank * 4 + sub


def _sortable(x):
    """route_radix4's ranking key as an int64: float order, -0 as +0, a NaN below everything."""
    u = x.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    u = torch.where(u == 0x80000000, torch.zeros_like(u), u)
    key = torch.where(u >= 0x80000000, 0xFFFFFFFF - u, u + 0x80000000)
    return torch.where(x.isnan(), torch.zeros_like(key), key)


def kimi_k3_routing(logits, correction_bias, topk, renormalize, routed_scaling_factor):
    """(weights, ids) of Kimi-K3's router as route_radix4 ranks: the sigmoid and the ranking value
    sigmoid + bias in float32, experts of equal ranking value by aiter's traversal (the tie
    priority, lower first), a NaN below every number; the weights the winners' sigmoids times
    routed_scaling_factor, divided by their float32 sum when renormalize and the sum is positive."""
    logits = logits.float()
    n_tokens, n_experts = logits.shape
    sig = torch.sigmoid(logits)
    key = _sortable(sig + correction_bias.float())
    # descending by key, then ascending by tie priority: priorities are distinct below 2**20
    priority = _tie_priority(n_experts, logits.device)
    order = (key * (1 << 20) + ((1 << 20) - 1 - priority)).argsort(dim=-1, descending=True)
    ids = order[:, :topk]
    weights = sig.gather(-1, ids)
    scale = torch.full((n_tokens, 1), float(routed_scaling_factor), dtype=torch.float32, device=logits.device)
    if renormalize:
        total = weights.sum(dim=-1, keepdim=True)
        scale = scale / torch.where(total > 0, total, torch.ones_like(total))
    return weights * scale, ids


class KimiK3RouterReference(OpReference):
    def reference(
        self, *, router_logits, correction_bias, topk_ids, renormalize, routed_scaling_factor=1.0, **_
    ):
        """topk_weights and topk_ids (kimi_k3_routing). Rounding points of the op: the sigmoid and
        the ranking value sigmoid + bias are float32; the weights' sum is float32, its order the
        kernel's."""
        weights, ids = kimi_k3_routing(
            router_logits.reshape(router_logits.shape[0], -1),
            correction_bias,
            topk_ids.shape[-1],
            renormalize,
            routed_scaling_factor,
        )
        return {"topk_weights": weights, "topk_ids": ids.to(topk_ids.dtype)}
