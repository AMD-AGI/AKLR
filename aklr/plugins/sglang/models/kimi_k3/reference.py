# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What kimi_k3_latent_moe's contract says, in torch, in fp32: every input decoded to fp32 and
nothing rounded or quantized in between but what the contract rounds."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8

__all__ = [
    "KimiK3LatentMoeReference",
    "KimiK3MlaPrefillGateReference",
    "KimiK3MlaVcOutputGateReference",
    "KimiK3MlaVerifyQReference",
    "KimiK3MoeFrontGemmReference",
    "KimiK3MoeFrontSplitReference",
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
        front_fp32=False,
        **_,
    ):
        """latent and shared. Rounding points: the front projection rounds to
        bf16, or with front_fp32 only its latent input z does; each routed linear's input goes to
        MXFP8 per 1 x 32 and the routed SiTU product to bf16, as aiter's a8w4 experts take them."""
        front = hidden_states.float() @ front_weight.float().T
        if not front_fp32:
            front = rounded_to_bfloat16(front)
        si, routed = shared_w2.shape[1], correction_bias.shape[0]
        gate, up, logits, z = front.split((si, si, routed, front.shape[-1] - 2 * si - routed), dim=-1)
        z = rounded_to_bfloat16(z)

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


class KimiK3MoeFrontSplitReference(OpReference):
    def reference(
        self,
        *,
        front,
        correction_bias,
        shared_act,
        routed_input,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        **_,
    ):
        """shared_act, routed_input, topk_weights and topk_ids. Rounding points: the SiTU in float32 to
        bf16, the latent to bf16, the routing as kimi_k3_routing."""
        from aklr.plugins.sglang.layers.moe_topk.reference import kimi_k3_routing

        si, latent_dim = shared_act.shape[-1], routed_input.shape[-1]
        n_routed = correction_bias.shape[0]
        gate, up, logits, latent = front.float().split((si, si, n_routed, latent_dim), dim=-1)
        beta, linear_beta = float(beta), float(linear_beta)
        act = (
            beta
            * torch.tanh(gate / beta)
            * torch.sigmoid(gate)
            * (linear_beta * torch.tanh(up / linear_beta))
        )
        weights, ids = kimi_k3_routing(
            logits, correction_bias, topk_ids.shape[-1], renormalize, routed_scaling_factor
        )
        return {
            "shared_act": act.to(shared_act.dtype),
            "routed_input": latent.to(routed_input.dtype),
            "topk_weights": weights,
            "topk_ids": ids.to(topk_ids.dtype),
        }


class KimiK3MoeFrontSharedReference(OpReference):
    def reference(
        self,
        *,
        front,
        correction_bias,
        shared_w2,
        shared_out,
        routed_input,
        topk_ids,
        renormalize,
        beta=4.0,
        linear_beta=25.0,
        routed_scaling_factor=1.0,
        **_,
    ):
        """kimi_k3_moe_front_split's outputs with shared_out in place of the SiTU product: the product
        rounded to bf16, times shared_w2's rows summed in float32, rounded to bf16."""
        split = KimiK3MoeFrontSplitReference().reference(
            front=front,
            correction_bias=correction_bias,
            shared_act=shared_w2.new_empty((front.shape[0], shared_w2.shape[1])),
            routed_input=routed_input,
            topk_ids=topk_ids,
            renormalize=renormalize,
            beta=beta,
            linear_beta=linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )
        down = split.pop("shared_act").float() @ shared_w2.float().t()
        return {"shared_out": down.to(shared_w2.dtype), **split}
