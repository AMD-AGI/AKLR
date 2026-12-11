# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: the router's choice and weights from the float32 logits, then the
routed experts and the shared one as ``fused_moe``'s reference computes aiter's swiglu experts (``FusedMoeReference``):
the activations of both projections in MXFP4 from ``SWIGLU_BF16_ROWS`` rows, as aiter quantizes them, unrounded
below; the SwiGLU's output in bf16.

A kernel sums the router's products in float32 in its own order, so a token whose topk-th and next biased scores are
that close may choose either: the check holds such a row to whichever of its two outs the kernel's is closer to."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference

__all__ = ["MinimaxM3Mxfp4MoeReference"]

# what the topk-th and the next biased score may differ by and still rank either way: the order of a float32 sum of
# 6144 products moves a logit, and with it its sigmoid, by about 1e-6
_TIE = 2.0**-13


class MinimaxM3Mxfp4MoeReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk,
        routed_scaling_factor,
        swiglu_limit,
        **_,
    ):
        """out; and for the check, the rows whose choice hangs on a rounding of a logit, with the out of their other
        choice (the topk-th expert swapped for the next)."""
        scores = (hidden_states.float() @ router_weight.float().T).sigmoid()
        biased = scores + correction_bias.float()
        # torch.topk orders equal values as its algorithm happens to: a stable sort puts the lower expert first
        order = biased.sort(dim=-1, descending=True, stable=True)
        ids = order.indices[..., :topk]

        def out_of(routes):
            # every row at once: aiter's quantization of the activations depends on the row count
            return _experts(
                hidden_states, scores, routes, w1, w1_scale, w2, w2_scale, routed_scaling_factor, swiglu_limit
            )

        out = out_of(ids)
        if topk < biased.shape[-1]:
            kth, after = order.values[..., topk - 1], order.values[..., topk]
            tied = (kth - after) <= _TIE
        else:
            tied = torch.zeros(biased.shape[:-1], dtype=torch.bool, device=biased.device)
        alternate = out
        if bool(tied.any()):
            swapped = ids.clone()
            swapped[tied, topk - 1] = order.indices[tied][..., topk]
            alternate = torch.where(tied.unsqueeze(-1), out_of(swapped), out)
        return {"out": out, "tied_rows": tied, "alternate_out": alternate}

    def check(self, outputs, expected, schema):
        """``OpReference.check``, each row whose choice hangs on a rounding of a logit (``_TIE``) against the out of
        whichever of its two choices it is closer to."""
        tied = expected["tied_rows"]
        if bool(tied.any()):
            ours = outputs["out"].double()

            def distance(out):
                return (ours - out.double()).square().sum(-1)

            out, alternate = expected["out"], expected["alternate_out"]
            other = tied & (distance(alternate) < distance(out))
            expected = {**expected, "out": torch.where(other.unsqueeze(-1), alternate, out)}
        return super().check(outputs, expected, schema)


def _experts(hidden_states, scores, ids, w1, w1_scale, w2, w2_scale, routed_scaling_factor, swiglu_limit):
    """The rows' out for their routed experts ``ids``: the routed weights, their scores over the sum of the row's
    chosen ones times routed_scaling_factor, the shared expert (w1's last) appended at weight 1, and the experts as
    aiter's fused MoE computes gpt-oss's clamped SwiGLU on MXFP4 weights, gate and up rows apart."""
    picked = scores.gather(-1, ids)
    weights = picked / picked.sum(-1, keepdim=True) * routed_scaling_factor
    shared = torch.full_like(ids[:, :1], w1.shape[0] - 1)
    return FusedMoeReference().reference(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=torch.cat([weights, torch.ones_like(weights[:, :1])], dim=-1),
        topk_ids=torch.cat([ids, shared], dim=-1).to(torch.int32),
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        activation="swiglu",
        doweight_stage1=False,
        gate_mode="separated",
        act_quant=4,
        swiglu_limit=swiglu_limit,
    )["out"]
