# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What kimi_k3_latent_moe's contract says, in torch, in fp32: every input decoded to fp32 and
nothing rounded or quantized in between but what the contract rounds."""

import math

import torch

from aklr.core.contract.reference import DistOpReference, OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8

__all__ = [
    "KimiK3DcpVerifyExchangeReference",
    "KimiK3LatentMoeReference",
    "KimiK3MlaPrefillGateReference",
    "KimiK3MlaVcOutputGateReference",
    "KimiK3MlaVerifyQReference",
]


def _situ(gate, up):
    return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))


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
