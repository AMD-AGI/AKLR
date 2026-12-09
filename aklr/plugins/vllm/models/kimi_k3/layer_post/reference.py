# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: nothing rounded in between but what the contract rounds. Every
rank's call is on the calling rank's device; the group's sums run in rank order, as the kernel's reductions leave
them on every rank.

It is vLLM's layer from o_proj on, composed of the references of the ops vLLM runs there: the attention residual
(``kimi_k3_attn_res``), aiter's SiTUv2 experts with MXFP4 activations (``situv2_a4w4_moe``) and the latent-MoE
tail's arithmetic (``kimi_k3_latent_moe_tail``).

A TP group holds the stream, the bank and the router and latent-down weights alike on every rank, and the launch
has each rank compute its 1 / tp_size of those projections' rows and take the rest from the ranks that computed
them. So the reference takes each share from its rank's call: on ranks that hold them alike it is vLLM's layer,
where every rank computes them whole."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import KimiK3AttnResReference

__all__ = ["KimiK3LayerPostFp8Reference", "KimiK3LayerPostReference", "dequantized", "share"]

_SITU_BETA, _SITU_LINEAR_BETA = 4.0, 25.0


def share(rank: int, tp_size: int, rows: int) -> slice:
    """Rank ``rank``'s rows of a projection of ``rows`` rows that the group splits."""
    return slice(rank * rows // tp_size, (rank + 1) * rows // tp_size)


def _rms_norm(x, weight, eps):
    return x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.float()


def _seam(call, attention):
    """(p, x): the rank's stream with the attention's output on it, rounded to bf16, and the MoE's input, the bank's
    rows and p mixed and normalized, rounded to bf16 (kimi_k3_attn_res; a new block's prefix is the attention's
    output alone)."""
    new_block = call["new_block"]
    seam = KimiK3AttnResReference().reference(
        prefix=attention.to(call["prefix"].dtype) if new_block else call["prefix"],
        addend=None if new_block else attention.to(call["prefix"].dtype),
        bank=call["bank"],
        score_norm_weight=call["res_norm_weight"],
        score_proj_weight=call["res_proj_weight"],
        norm_weight=call["post_norm_weight"],
        n_valid_rows=call["n_blocks"],
        write_bank=False,
        score_eps=call["eps"],
        norm_eps=call["eps"],
    )
    return seam["prefix"].float(), seam["out"].float()


def _group_front(calls, xs):
    """The router's logits, in float32, and the latent input, rounded to bf16: each rank's share of their rows from
    its own x and weights."""
    tp_size = len(calls)
    logits = torch.cat(
        [
            x @ c["router_weight"].float()[share(q, tp_size, c["router_weight"].shape[0])].T
            for q, (c, x) in enumerate(zip(calls, xs))
        ],
        dim=-1,
    )
    latent_in = torch.cat(
        [
            x @ c["latent_down_weight"].float()[share(q, tp_size, c["latent_down_weight"].shape[0])].T
            for q, (c, x) in enumerate(zip(calls, xs))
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
    """The rank's (routed, shared) partials, rounded to bf16: its experts' slice on the group's logits and latent
    input by its own correction_bias (aiter's fused_moe, SiTUv2 with MXFP4 activations, gate and up rows apart), its
    shared experts' on its own x."""
    gate, up = rounded_to_bfloat16(x @ call["shared_gate_up_weight"].float().T).chunk(2, dim=-1)
    shared = rounded_to_bfloat16(_situ(gate, up)) @ call["shared_down_weight"].float().T
    scores = logits.sigmoid()
    ids = (scores + call["correction_bias"].float()).topk(call["topk"], dim=-1, sorted=True).indices
    weights = scores.gather(-1, ids)
    routed = FusedMoeReference().reference(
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
        act_quant=4,
        beta=_SITU_BETA,
        linear_beta=_SITU_LINEAR_BETA,
    )["out"]
    return routed.float(), rounded_to_bfloat16(shared)


class KimiK3LayerPostReference(DistOpReference):
    def reference(self, calls, rank):
        """out, the same on every rank, and prefix as ``rank``'s call leaves it."""
        tp_size = len(calls)
        attention = rounded_to_bfloat16(
            sum(rounded_to_bfloat16(c["core"].float() @ c["o_weight"].float().T) for c in calls)
        )
        seams = [_seam(c, attention) for c in calls]
        xs = [x for _, x in seams]
        logits, latent_in = _group_front(calls, xs)
        partials = [_partials(c, x, logits, latent_in) for c, x in zip(calls, xs)]
        latent = rounded_to_bfloat16(sum(routed for routed, _ in partials))
        out = None
        for q, (c, (_, shared)) in enumerate(zip(calls, partials)):
            normed = rounded_to_bfloat16(_rms_norm(latent, c["latent_norm_weight"], c["eps"]))
            own = share(q, tp_size, shared.shape[-1])
            shared = shared.clone()
            shared[:, own] = rounded_to_bfloat16(shared[:, own] + normed @ c["latent_up_weight"].float().T)
            out = shared if out is None else out + shared
        dtype = calls[rank]["prefix"].dtype
        return {"out": rounded_to_bfloat16(out).to(dtype), "prefix": seams[rank][0].to(dtype)}


def dequantized(call: dict) -> dict:
    """``call`` of kimi_k3_layer_post_fp8 with o_weight and shared_gate_up_weight their codes times their row
    scales, in float32 (exactly: a code times a scale is one rounding of the product), and without the scales."""
    out = {name: value for name, value in call.items() if name not in ("o_scale", "shared_gate_up_scale")}
    out["o_weight"] = call["o_weight"].float() * call["o_scale"].float()
    out["shared_gate_up_weight"] = (
        call["shared_gate_up_weight"].float() * call["shared_gate_up_scale"].float()
    )
    return out


class KimiK3LayerPostFp8Reference(KimiK3LayerPostReference):
    def reference(self, calls, rank):
        """kimi_k3_layer_post's, on the float8_e4m3fn projections' dequantized weights."""
        return super().reference([dequantized(c) for c in calls], rank)
