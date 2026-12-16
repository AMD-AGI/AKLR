# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What kimi_k3_latent_moe's contract says, in torch, in fp32: every input decoded to fp32 and
nothing rounded or quantized in between but what the contract rounds."""

import math

import torch

from aklr.core.contract.reference import DistOpReference, OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16, to_float32
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8

__all__ = [
    "KimiK3DcpVerifyExchangeReference",
    "KimiK3LatentMoeReference",
    "KimiK3MlaPrefillGateReference",
    "KimiK3MlaVcOutputGateReference",
    "KimiK3MlaVerifyQReference",
    "KimiK3MoeFrontGemmReference",
    "KimiK3MoeFrontSharedReference",
    "KimiK3MoeFusedFrontReference",
    "KimiK3MoeFusedFrontSortedReference",
    "KimiK3RoutedMoeMxfp8Reference",
]

_BLOCK = 32


def _situ(gate, up, beta=4.0, linear_beta=25.0):
    return beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * (linear_beta * torch.tanh(up / linear_beta))


class KimiK3LatentMoeReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        front_weight,
        correction_bias,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w2,
        topk,
        **_,
    ):
        """latent and shared. Rounding points: the front projection rounds to
        bf16; each routed linear's input goes to MXFP8 per 1 x 32 and the routed SiTU product to
        bf16, as aiter's a8w4 experts take them."""
        front = rounded_to_bfloat16(hidden_states.float() @ front_weight.float().T)
        si, routed = shared_w2.shape[1], correction_bias.shape[0]
        gate, up, logits, z = front.split((si, si, routed, front.shape[-1] - 2 * si - routed), dim=-1)

        shared = rounded_to_bfloat16(_situ(gate, up)) @ shared_w2.float().T

        scores = logits.sigmoid()
        ids = (scores + correction_bias.float()).topk(topk, dim=-1, sorted=True).indices
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        x = mxfp8(z)
        latent = torch.zeros_like(z)
        for e in ids.unique().tolist():
            tokens, slots = (ids == e).nonzero(as_tuple=True)
            g, u = (x[tokens] @ mxfp4_weight(w1[e], w1_scale[e]).T).chunk(2, dim=-1)
            h = rounded_to_bfloat16(_situ(g, u))
            latent.index_add_(
                0, tokens, weights[tokens, slots, None] * (mxfp8(h) @ mxfp4_weight(w2[e], w2_scale[e]).T)
            )
        return {"latent": latent.to(hidden_states.dtype), "shared": shared.to(hidden_states.dtype)}


class KimiK3MoeFrontGemmReference(OpReference):
    def reference(self, *, x, weight, **_):
        """out = x @ weight.T, the bf16 values decoded exactly and each dot product summed in float32."""
        return {"out": x.float() @ weight.float().T}


class KimiK3RoutedMoeMxfp8Reference(OpReference):
    def reference(
        self, *, a, a_scale, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale, beta, linear_beta, **_
    ):
        """out, the routed experts' weighed sum. Rounding points: the input is the MXFP8 it is given; each
        expert's SiTUv2 product to bf16, then to MXFP8 per 1 x 32 for the down projection, as sglang's
        k3_a8w4 experts take it."""
        beta, linear_beta = float(beta), float(linear_beta)
        x = a.float() * to_float32(a_scale, "float8_e8m0").repeat_interleave(_BLOCK, dim=-1)
        ids, weights = topk_ids.long(), topk_weights.float()
        out = torch.zeros_like(x)
        for e in ids.unique().tolist():
            tokens, slots = (ids == e).nonzero(as_tuple=True)
            g, u = (x[tokens] @ mxfp4_weight(w1[e], w1_scale[e]).T).chunk(2, dim=-1)
            h = rounded_to_bfloat16(_situ(g, u, beta, linear_beta))
            out.index_add_(
                0, tokens, weights[tokens, slots, None] * (mxfp8(h) @ mxfp4_weight(w2[e], w2_scale[e]).T)
            )
        return {"out": out.to(torch.bfloat16)}


class KimiK3MlaVcOutputGateReference(OpReference):
    def reference(self, *, latent, vc_weight, gate, **_):
        """Rounding points: the value projection and the sigmoid each round to bf16 before
        their product."""
        values = rounded_to_bfloat16(torch.einsum("thk,hvk->thv", latent.float(), vc_weight.float())).flatten(
            1
        )
        return {"output": (values * rounded_to_bfloat16(torch.sigmoid(gate.float()))).to(latent.dtype)}


class KimiK3MlaPrefillGateReference(OpReference):
    def reference(self, *, q, k, v, gate, qo_indptr, sm_scale, **_):
        """Rounding points: the attention output and the sigmoid each round to bf16 before
        their product."""
        dtype, q, k, v = q.dtype, q.float(), k.float(), v.float()
        attention = torch.empty_like(v)
        bounds = qo_indptr.long().tolist()
        for start, end in zip(bounds[:-1], bounds[1:]):
            scores = torch.einsum("qhd,khd->hqk", q[start:end], k[start:end]) * float(sm_scale)
            causal = torch.ones(end - start, end - start, dtype=torch.bool, device=q.device).tril()
            weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
            attention[start:end] = torch.einsum("hqk,khd->qhd", weights, v[start:end])
        output = rounded_to_bfloat16(attention).flatten(1) * rounded_to_bfloat16(torch.sigmoid(gate.float()))
        return {"output": output.to(dtype)}


class KimiK3MlaVerifyQReference(OpReference):
    def reference(self, *, q_nope, q_pe, q, **_):  # storage among the rest: the operands arrive dense
        """torch's cast: each value to the nearest float8_e4m3fn, ties to even; the heads past
        the operands' repeat them."""
        tokens, kernel_heads = q.shape[0], q.shape[1]
        rows = torch.cat([q_nope, q_pe], dim=-1).to(torch.float8_e4m3fn).view(tokens, -1, q.shape[2])
        return {"q": rows[:, torch.arange(kernel_heads, device=rows.device) % rows.shape[1]]}

    def check(self, outputs, expected, schema):
        """q byte for byte, as the contract promises: a numeric bound takes -0 for +0 and one NaN
        code for another."""
        got, want = (t.contiguous().view(torch.uint8) for t in (outputs["q"], expected["q"]))
        if got.shape != want.shape:
            return {"q": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        differ = got != want
        if not bool(differ.any()):
            return {}
        first = tuple(int(i) for i in differ.nonzero()[0])
        return {
            "q": f"{int(differ.sum())} of {differ.numel()} bytes differ, the first at {first}: "
            f"{int(got[first]):#04x}, expected {int(want[first]):#04x}"
        }


class KimiK3MoeFrontSharedReference(OpReference):
    def reference(
        self,
        *,
        front,
        correction_bias,
        shared_w2,
        routed_input,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        **_,
    ):
        """shared_out, routed_input, topk_weights and topk_ids. Rounding points: the SiTU in float32 to bf16,
        times shared_w2's rows summed in float32 to bf16; the latent to bf16; the routing as kimi_k3_routing. And
        what the check reads (``kimi_k3_routing_operands``)."""
        from aklr.plugins.sglang.layers.moe_topk.reference import kimi_k3_routing, kimi_k3_routing_operands

        si, latent_dim = shared_w2.shape[1], routed_input.shape[-1]
        n_routed = correction_bias.shape[0]
        gate, up, logits, latent = front.float().split((si, si, n_routed, latent_dim), dim=-1)
        act = _situ(gate, up, float(beta), float(linear_beta))
        down = act.to(shared_w2.dtype).float() @ shared_w2.float().t()
        weights, ids = kimi_k3_routing(
            logits, correction_bias, topk_ids.shape[-1], renormalize, routed_scaling_factor
        )
        return {
            "shared_out": down.to(shared_w2.dtype),
            "routed_input": latent.to(routed_input.dtype),
            "topk_weights": weights,
            "topk_ids": ids.to(topk_ids.dtype),
            **kimi_k3_routing_operands(logits, correction_bias, renormalize, routed_scaling_factor),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against the routing the reference allows of it
        (``kimi_k3_accepted_routing``): experts whose ranking values are within the sigmoid's error of each other
        rank either way."""
        from aklr.plugins.sglang.layers.moe_topk.reference import kimi_k3_accepted_routing

        return super().check(outputs, kimi_k3_accepted_routing(outputs, expected), schema)


# what two ranking values may differ by and still rank either way: the order of a float32 sum moves a score by
# about 1e-6 at Kimi-K3.1's 7168 columns (the slack of vLLM's latent-MoE front, whose sums the fused front's are)
SCORE_SLACK = 2.0**-13


class KimiK3MoeFusedFrontReference(OpReference):
    def reference(
        self,
        *,
        x,
        front_weight,
        correction_bias,
        shared_w2,
        routed_input,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        **_,
    ):
        """shared_out, routed_input, topk_weights and topk_ids: kimi_k3_moe_front_shared's of the front x @
        front_weight.T, summed in float64 and rounded to float32, and what its check reads."""
        return KimiK3MoeFrontSharedReference().reference(
            front=(x.double() @ front_weight.double().t()).float(),
            correction_bias=correction_bias,
            shared_w2=shared_w2,
            routed_input=routed_input,
            topk_ids=topk_ids,
            renormalize=renormalize,
            beta=beta,
            linear_beta=linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )

    def check(self, outputs, expected, schema):
        """``OpReference.check`` of the kernel's outputs against the routing the reference allows of it
        (``kimi_k3_accepted_routing``, its order of exact ties among it), within ``SCORE_SLACK``: a kernel sums
        the front in float32 in its own order, so a ranking value may round apart from the reference's."""
        from aklr.plugins.sglang.layers.moe_topk.reference import kimi_k3_accepted_routing

        return super().check(outputs, kimi_k3_accepted_routing(outputs, expected, SCORE_SLACK), schema)


# aiter's BM = 16 sort of the routes: the arrays a caller registers with aiter.presorted_moe, and their block
_SORTED = (
    "sorted_token_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "m_indices",
    "reverse_sorted",
)
_SORT_BLOCK = 16


def _bm16_sort(topk_ids, topk_weights, n_experts: int):
    """aiter's BM = 16 sort of a routing, each expert's routes in token order, in arrays of aiter's capacity
    (aux_sort_capacity): the experts in use ascending, each from a row that is a multiple of 16 on; a row's
    sorted_token_ids is token | slot << 24, its sorted_weights the route's weight and its m_indices the token; a
    padding row has token n_tokens and weight 0, as every row past those in use here; sorted_expert_ids has each
    block's expert (0 past those in use), reverse_sorted each route's row, num_valid_ids the rows in use and
    n_tokens."""
    n_tokens, topk = topk_ids.shape
    routes = n_tokens * topk
    capacity = (
        (routes + min(n_experts, routes) * (_SORT_BLOCK - 1) + _SORT_BLOCK - 1) // _SORT_BLOCK * _SORT_BLOCK
    )
    experts = topk_ids.reshape(-1).long()
    counts = torch.bincount(experts, minlength=n_experts)
    blocks = (counts + _SORT_BLOCK - 1) // _SORT_BLOCK
    first_row = (torch.cumsum(blocks, 0) - blocks) * _SORT_BLOCK
    # a stable sort by expert keeps the routes of one in token order; a route's place among its expert's
    order = torch.argsort(experts, stable=True)
    place = torch.arange(routes, device=experts.device) - (torch.cumsum(counts, 0) - counts)[experts[order]]
    rows = first_row[experts[order]] + place
    token = order // topk
    ids = torch.full((capacity,), n_tokens, dtype=torch.int32, device=experts.device)
    ids[rows] = (token | (order % topk) << 24).int()
    weights = torch.zeros(capacity, dtype=torch.float32, device=experts.device)
    weights[rows] = topk_weights.reshape(-1).float()[order]
    m_indices = torch.full_like(ids, n_tokens)
    m_indices[rows] = token.int()
    reverse = torch.empty(routes, dtype=torch.int32, device=experts.device)
    reverse[order] = rows.int()
    block_experts = torch.zeros(capacity // _SORT_BLOCK, dtype=torch.int32, device=experts.device)
    in_use = int(blocks.sum())
    block_experts[:in_use] = torch.repeat_interleave(
        torch.arange(n_experts, device=experts.device), blocks
    ).int()
    num_valid = torch.tensor([in_use * _SORT_BLOCK, n_tokens], dtype=torch.int32, device=experts.device)
    return dict(zip(_SORTED, (ids, weights, block_experts, num_valid, m_indices, reverse), strict=True))


def _is_bm16_sort(outputs, n_experts: int) -> bool:
    """Whether ``outputs``' six sorted arrays are a BM = 16 sort of its topk_ids and topk_weights that aiter's
    stages read as aiter's own: ``_bm16_sort``'s up to the order of an expert's routes among its rows, and to
    what lies past the rows in use."""
    topk_ids, topk_weights = outputs["topk_ids"], outputs["topk_weights"]
    ids, weights, block_experts, num_valid, m_indices, reverse = (outputs[name] for name in _SORTED)
    n_tokens, topk = topk_ids.shape
    experts = topk_ids.reshape(-1).long()
    if bool(((experts < 0) | (experts >= n_experts)).any()):
        return False
    counts = torch.bincount(experts, minlength=n_experts)
    blocks = (counts + _SORT_BLOCK - 1) // _SORT_BLOCK
    in_use = int(blocks.sum()) * _SORT_BLOCK
    if num_valid.tolist() != [in_use, n_tokens] or in_use > ids.numel():
        return False
    wanted_blocks = torch.repeat_interleave(torch.arange(n_experts, device=experts.device), blocks)
    if not torch.equal(block_experts[: in_use // _SORT_BLOCK].long(), wanted_blocks):
        return False
    # every route's row: one of its expert's first rows, as many as the expert has routes, and its own
    rows = reverse.long()
    first_row = (torch.cumsum(blocks, 0) - blocks) * _SORT_BLOCK
    place = rows - first_row[experts]
    if bool(((place < 0) | (place >= counts[experts])).any()) or torch.unique(rows).numel() != rows.numel():
        return False
    route = torch.arange(rows.numel(), device=experts.device)
    token = route // topk
    is_padding = torch.ones(in_use, dtype=torch.bool, device=experts.device)
    is_padding[rows] = False
    return bool(
        torch.equal(ids[rows].long(), token | (route % topk) << 24)
        # to the bit: the second stage scales by the weight the top-k stored
        and torch.equal(weights[rows].view(torch.int32), topk_weights.reshape(-1).view(torch.int32))
        and torch.equal(m_indices[rows].long(), token)
        and (ids[:in_use][is_padding] == n_tokens).all()
        and (weights[:in_use][is_padding] == 0).all()
        and (m_indices[:in_use][is_padding] == n_tokens).all()
    )


class KimiK3MoeFusedFrontSortedReference(KimiK3MoeFusedFrontReference):
    def reference(self, *, moe_out, correction_bias, **call):
        """kimi_k3_moe_fused_front's outputs and what its check reads; moe_out zero; and aiter's BM = 16 sort of
        the reference's own routing (``_bm16_sort``)."""
        out = super().reference(correction_bias=correction_bias, **call)
        sort = _bm16_sort(out["topk_ids"], out["topk_weights"], correction_bias.shape[0])
        return {**out, "moe_out": torch.zeros_like(moe_out), **sort}

    def check(self, outputs, expected, schema):
        """kimi_k3_moe_fused_front's check of the front and the routing, and the sort against the routing the
        kernel itself wrote, since the experts read both: the six arrays pass as they are where they are a BM =
        16 sort of the kernel's topk_ids and topk_weights (``_is_bm16_sort``: the order of an expert's routes and
        what lies past the rows in use are the kernel's), and are held to ``_bm16_sort`` of them otherwise."""
        n_experts = expected["bias"].shape[-1]
        if _is_bm16_sort(outputs, n_experts):
            sort = {name: outputs[name] for name in _SORTED}
        else:
            ids = outputs["topk_ids"].clamp(0, n_experts - 1)
            sort = _bm16_sort(ids, outputs["topk_weights"], n_experts)
        return super().check(outputs, {**expected, **sort}, schema)


class KimiK3DcpVerifyExchangeReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call: its heads merged over every rank's partials, each source's rows under its own
        empty-shard mask, in float32 in rank order. Rounding points: the merged value; with a gate also the
        sigmoid, and their product."""
        call = calls[rank]
        part = call["part"]
        device = part.device
        heads = part.shape[1]
        per_rank = heads // len(calls)
        own = slice(rank * per_rank, (rank + 1) * per_rank)
        exp = torch.exp if bool(call.get("base_e", True)) else torch.exp2
        lses, parts = [], []
        for c in calls:
            empty = c["empty"].to(device)[:, None]
            lse = torch.where(empty, -1e30, c["lse"].float().to(device)[:, own])
            lses.append(torch.where(lse.isnan() | (lse == math.inf), -math.inf, lse))
            parts.append(torch.where(empty[..., None], 0.0, c["part"].float().to(device)[:, own]))
        top = torch.stack(lses).amax(0)
        top = torch.where(top == -math.inf, 0.0, top)
        total = torch.zeros_like(top)
        acc = torch.zeros_like(parts[0])
        for lse, p in zip(lses, parts):
            weight = exp(lse - top)
            total = total + weight
            acc = acc + weight[..., None] * p
        merged = acc / total.clamp_min(1.0)[..., None]
        gate = call.get("gate")
        if gate is not None:
            merged = rounded_to_bfloat16(merged) * rounded_to_bfloat16(torch.sigmoid(gate.float().to(device)))
        return {"out": merged.to(part.dtype)}
