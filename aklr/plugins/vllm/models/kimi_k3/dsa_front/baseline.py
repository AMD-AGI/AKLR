# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for a Kimi-K3.1 DSA layer's front in a verify step under DCP8 on ROCm, as kimi_k3_mla_front's
baseline runs Kimi-K3's (AKLR among aiter's providers, as in a served process): its attention-residual kernel, the
fused_qkv_a GEMM, the q_a and kv_a norms (one AITER launch: vLLM's DSA wrapper runs them as two), q_b, the absorb's
bmm by W_UK_T, the query's concatenation, the DCP all-gather of every rank's heads (RCCL over the group) and g_proj's
GEMM."""

import torch
import torch.distributed as dist

from aklr.plugins.vllm.models.kimi_k3.mla_front.baseline import (
    KimiK3MlaFrontBaseline,
    _fused_qk_rmsnorm,
    _gemm,
)

__all__ = ["KimiK3DsaFrontBaseline"]


class KimiK3DsaFrontBaseline(KimiK3MlaFrontBaseline):
    def baseline(
        self,
        *,
        prefix,
        delta,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        qkv_a_weight,
        q_a_norm_weight,
        kv_a_norm_weight,
        q_b_weight,
        kc_weight,
        g_weight,
        n_blocks=8,
        write_bank=False,
        tp_size=8,
        eps=1e-5,
        q=None,
        q_c=None,
        x=None,
        k_nope=None,
        k_pe=None,
        gate=None,
    ):
        """vLLM's ops; the prefix (with the delta) and a starting block's bank row written in place."""
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        rows = prefix.shape[0]
        heads, kv_lora, nope = kc_weight.shape
        q_lora = q_a_norm_weight.shape[0]
        mixed = attn_res(
            prefix,
            delta,
            bank,
            res_norm_weight,
            res_proj_weight,
            in_norm_weight,
            n_blocks,
            n_blocks if write_bank else -1,
            eps,
            eps,
        )
        latent = _gemm(mixed, qkv_a_weight)
        q_lat, kv_normed = _fused_qk_rmsnorm(
            latent[:, :q_lora], q_a_norm_weight, latent[:, q_lora : q_lora + kv_lora], kv_a_norm_weight, eps
        )
        q_b = _gemm(q_lat, q_b_weight).view(rows, heads, -1)
        absorbed = q_b.new_empty(rows, heads, kv_lora)
        # W_UK_T [heads, nope, kv_lora]: (heads, rows, nope) x (heads, nope, kv_lora) into the token-major rows
        torch.bmm(q_b[..., :nope].transpose(0, 1), kc_weight.transpose(1, 2), out=absorbed.transpose(0, 1))
        mine = torch.cat([absorbed, q_b[..., nope:]], dim=-1)
        if tp_size > 1:
            group = mine.new_empty(tp_size, *mine.shape)
            dist.all_gather_into_tensor(group, mine)
            every = group.permute(1, 0, 2, 3).reshape(rows, tp_size * heads, -1)
        else:
            every = mine
        return {
            "q": every,
            "q_c": q_lat,
            "x": mixed,
            "k_nope": kv_normed,
            "k_pe": latent[:, q_lora + kv_lora :],
            "gate": _gemm(mixed, g_weight),
        }
