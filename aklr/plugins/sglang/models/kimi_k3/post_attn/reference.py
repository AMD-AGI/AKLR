# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The contract in torch: the monokernel reference of kimik3_post_attn, the shared gate and up not rounded."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference
from aklr.plugins.sglang.layers.attn_residual.reference import AddAttnResReference

# the routed experts' linears take their inputs in MXFP8 per 1 x 32, aiter's a8w4 arithmetic, as sglang's own
# experts under AITER_SITUV2_A8W4
ACT_BITS = 8


_SITU_BETA, _SITU_LINEAR_BETA = 4.0, 25.0


def share(rank: int, tp_size: int, rows: int) -> slice:
    """Rank ``rank``'s rows of a projection of ``rows`` rows that the group splits."""
    return slice(rank * rows // tp_size, (rank + 1) * rows // tp_size)


def _rms_norm(x, weight, eps):
    return x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.float()


def _seam(call, attention):
    """(p, x): the rank's stream with the attention's output on it, rounded to bf16, and the MoE's
    input, the bank's rows and p mixed and normalized (add_attn_res; a new block's prefix is empty)."""
    prefix = torch.zeros_like(call["prefix"]) if call["new_block"] else call["prefix"]
    seam = AddAttnResReference().reference(
        prefix=prefix,
        addend=attention.to(prefix.dtype),
        bank=call["bank"],
        score_weight=call["res_proj_weight"].float() * call["res_norm_weight"].float(),
        norm_weight=call["post_norm_weight"],
        score_eps=call["eps"],
        norm_eps=call["eps"],
        n_valid_rows=call["n_blocks"],
        write_bank=False,
    )
    return seam["prefix_out"].float(), seam["normalized"].float()


def _group_front(calls, xs):
    """The router's logits, in float32, and the latent input, rounded to bf16: each rank's share of their
    rows from its own x and weights."""
    ranks = range(len(calls))
    logits = torch.cat(
        [
            xs[q] @ c["router_weight"].float()[share(q, len(calls), c["router_weight"].shape[0])].T
            for q, c in zip(ranks, calls)
        ],
        dim=-1,
    )
    latent_in = torch.cat(
        [
            xs[q] @ c["latent_down_weight"].float()[share(q, len(calls), c["latent_down_weight"].shape[0])].T
            for q, c in zip(ranks, calls)
        ],
        dim=-1,
    )
    return logits, rounded_to_bfloat16(latent_in)


def _situ(gate, up):
    return (
        _SITU_BETA
        * torch.tanh(gate / _SITU_BETA)
        * torch.sigmoid(gate)
        * (_SITU_LINEAR_BETA * torch.tanh(up / _SITU_LINEAR_BETA))
    )


def _partials(call, x, logits, latent_in):
    """The rank's (latent, shared) partial sums, rounded to bf16 (the shared gate and up stay float32): its experts' slice on the group's
    logits and latent input by its own correction_bias (aiter's fused_moe, SiTUv2, gate and up rows
    apart), its shared experts' on its own x."""
    gate, up = (x @ call["shared_gate_up_weight"].float().T).chunk(2, dim=-1)
    shared = rounded_to_bfloat16(_situ(gate, up)) @ call["shared_down_weight"].float().T
    scores = logits.sigmoid()
    ids = (scores + call["correction_bias"].float()).topk(call["topk"], dim=-1, sorted=True).indices
    weights = scores.gather(-1, ids)
    latent = FusedMoeReference().reference(
        hidden_states=latent_in.to(call["prefix"].dtype),
        w1=call["w1"],
        w2=call["w2"],
        topk_weights=weights / weights.sum(dim=-1, keepdim=True),
        topk_ids=ids,
        w1_scale=call["w1_scale"],
        w2_scale=call["w2_scale"],
        activation="situv2",
        doweight_stage1=False,
        gate_mode="separated",
        act_quant=ACT_BITS,
        beta=_SITU_BETA,
        linear_beta=_SITU_LINEAR_BETA,
    )["out"]
    return latent.float(), rounded_to_bfloat16(shared)


class KimiK3PostAttnReference(DistOpReference):
    def reference(self, calls, rank):
        """out: ``rank``'s stream after the attention's output, plus the MoE's output."""
        attention = rounded_to_bfloat16(
            sum(rounded_to_bfloat16(c["core"].float() @ c["o_weight"].float().T) for c in calls)
        )
        seams = [_seam(c, attention) for c in calls]
        xs = [x for _, x in seams]
        logits, latent_in = _group_front(calls, xs)
        partials = [_partials(c, x, logits, latent_in) for c, x in zip(calls, xs)]
        latent = rounded_to_bfloat16(sum(latent for latent, _ in partials))
        shared = rounded_to_bfloat16(sum(shared for _, shared in partials))
        up = torch.cat(
            [
                rounded_to_bfloat16(_rms_norm(latent, c["latent_norm_weight"], c["eps"]))
                @ c["latent_up_weight"].float()[share(q, len(calls), c["latent_up_weight"].shape[0])].T
                for q, c in enumerate(calls)
            ],
            dim=-1,
        )
        out = rounded_to_bfloat16(up) + shared + seams[rank][0]
        return {"out": out.to(calls[rank]["prefix"].dtype)}


__all__ = ["KimiK3PostAttnReference"]
