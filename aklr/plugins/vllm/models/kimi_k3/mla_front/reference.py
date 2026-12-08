# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_mla_front (vLLM): the attention residual as kimi_k3_attn_res's reference computes it (the delta added into
the stream and stored back), each projection and norm rounded to bf16, every packed value rounded to bf16 and clamped
to +-448 before its float8 cast; the packed query's heads come from the ranks that own them, each from its own call,
as the launch takes them."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import KimiK3AttnResReference

__all__ = ["FP8_MAX", "KimiK3MlaFrontReference"]

FP8_MAX = 448.0


def _rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()


def _front(call):
    """One rank's call: (its heads' packed query [n_tokens, n_heads, packed_dim] at bf16 values, k_nope, k_pe, the
    gate, the prefix and the bank as the call leaves them), in float32."""
    heads, kv_lora, nope = call["kc_weight"].shape
    q_lora = call["q_a_norm_weight"].shape[0]
    seam = KimiK3AttnResReference().reference(
        prefix=call["prefix"],
        bank=call["bank"],
        score_norm_weight=call["res_norm_weight"],
        score_proj_weight=call["res_proj_weight"],
        n_valid_rows=call["n_blocks"],
        write_bank=call["write_bank"],
        score_eps=call["eps"],
        norm_eps=call["eps"],
        addend=call["delta"],
        norm_weight=call["in_norm_weight"],
    )
    x = seam["out"].float()
    latent = rounded_to_bfloat16(x @ call["qkv_a_weight"].float().T)
    q_lat = rounded_to_bfloat16(_rms_norm(latent[:, :q_lora], call["q_a_norm_weight"], call["eps"]))
    k_nope = rounded_to_bfloat16(
        _rms_norm(latent[:, q_lora : q_lora + kv_lora], call["kv_a_norm_weight"], call["eps"])
    )
    q = rounded_to_bfloat16(q_lat @ call["q_b_weight"].float().T).view(x.shape[0], heads, -1)
    absorbed = rounded_to_bfloat16(torch.einsum("thn,hkn->thk", q[..., :nope], call["kc_weight"].float()))
    packed = torch.cat([absorbed, q[..., nope:]], dim=-1)
    gate = rounded_to_bfloat16(x @ call["g_weight"].float().T)
    return packed, k_nope, latent[:, q_lora + kv_lora :], gate, seam["prefix"], seam["bank"]


class KimiK3MlaFrontReference(DistOpReference):
    def reference(self, calls, rank):
        """q_packed (every rank's heads, each from its own call), then ``rank``'s k_nope, k_pe, gate, prefix and
        bank."""
        fronts = [_front(c) for c in calls]
        group = torch.cat([packed for packed, *_ in fronts], dim=1)
        call = calls[rank]
        kernel_heads = call["q_packed"].shape[1]
        heads = torch.arange(kernel_heads, device=group.device) % group.shape[1]
        _, k_nope, k_pe, gate, prefix, bank = fronts[rank]
        dtype = call["prefix"].dtype
        return {
            "q_packed": group[:, heads].clamp(-FP8_MAX, FP8_MAX).to(call["q_packed"].dtype),
            "k_nope": k_nope.to(dtype),
            "k_pe": k_pe.to(dtype),
            "gate": gate.to(dtype),
            "prefix": prefix,
            "bank": bank,
        }
