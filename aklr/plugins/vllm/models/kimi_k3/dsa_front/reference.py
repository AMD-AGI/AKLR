# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_dsa_front (vLLM): the attention residual as kimi_k3_attn_res's reference computes it (the delta added into
the stream and stored back), each projection, norm and absorb rounded to bf16; the query's heads come from the ranks
that own them, each from its own call."""

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import KimiK3AttnResReference

__all__ = ["KimiK3DsaFrontReference"]


def _rms_norm(x, weight, eps):
    return rounded_to_bfloat16(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float())


def _front(call) -> dict:
    """One rank's call: its heads' query [n_tokens, n_heads, packed_dim], q_c, x, k_nope, k_pe, the gate, the prefix
    and the bank as the call leaves them; float32 at bf16 values."""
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
    q_c = _rms_norm(latent[:, :q_lora], call["q_a_norm_weight"], call["eps"])
    q_b = rounded_to_bfloat16(q_c @ call["q_b_weight"].float().T).view(x.shape[0], heads, -1)
    absorbed = rounded_to_bfloat16(torch.einsum("thn,hkn->thk", q_b[..., :nope], call["kc_weight"].float()))
    return {
        "q": torch.cat([absorbed, q_b[..., nope:]], dim=-1),
        "q_c": q_c,
        "x": x,
        "k_nope": _rms_norm(latent[:, q_lora : q_lora + kv_lora], call["kv_a_norm_weight"], call["eps"]),
        "k_pe": latent[:, q_lora + kv_lora :],
        "gate": rounded_to_bfloat16(x @ call["g_weight"].float().T),
        "prefix": seam["prefix"],
        "bank": seam["bank"],
    }


class KimiK3DsaFrontReference(DistOpReference):
    def reference(self, calls, rank):
        """q (every rank's heads, each from its own call), then ``rank``'s q_c, x, k_nope, k_pe, gate, prefix and
        bank."""
        fronts = [_front(c) for c in calls]
        own = fronts[rank]
        dtype = calls[rank]["prefix"].dtype
        rows = {name: own[name].to(dtype) for name in ("q_c", "x", "k_nope", "k_pe", "gate")}
        return {
            "q": torch.cat([f["q"] for f in fronts], dim=1).to(dtype),
            **rows,
            "prefix": own["prefix"],
            "bank": own["bank"],
        }
