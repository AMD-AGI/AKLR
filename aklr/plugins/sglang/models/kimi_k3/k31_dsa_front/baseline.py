# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0's calls for a Kimi-K3.1 DSA layer's front in a verify step under DCP8 with the query replicated, as its
decode CUDA graph holds them on gfx950: the attention boundary's read (attn_res_hip), fused_qkv_a, the fused q_a /
kv_a norm, q_b over every head and the absorb's bmm over every head (the query is replicated: no exchange), the
indexer's merged [wk | weights_proj] GEMM and wq_b, its NoPE tail (dsa_indexer_nope_tail's baseline: sglang's three
launches) and g_proj."""

import torch

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.sglang.layers.dsa_indexer.baseline import DsaIndexerNopeTailBaseline, replicated_linear
from aklr.plugins.sglang.monokernels.kimik3.baseline import (
    _fused_qk_rmsnorm,
    _held,
    _qrep_linear,
    _replicated,
)

__all__ = ["KimiK3DsaFrontBaseline"]


class KimiK3DsaFrontBaseline(DistOpBaseline):
    _tail = DsaIndexerNopeTailBaseline()

    def baseline(
        self,
        *,
        prefix,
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
        k_gate_weight,
        wq_b_weight,
        k_norm_weight,
        k_norm_bias,
        out_cache_loc,
        index_k_cache,
        n_blocks=8,
        write_bank=False,
        tp_size=8,
        eps=1e-5,
        k_norm_eps=1e-6,
        **outputs,
    ):
        import torch.distributed as dist
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

        rows = prefix.shape[0]
        heads, kv_lora, nope = kc_weight.shape
        q_lora = q_a_norm_weight.shape[0]
        score_weight = _held(
            res_proj_weight, "_aklr_score_weight", lambda: res_norm_weight.float() * res_proj_weight.float()
        )
        q_b_qrep = _replicated(q_b_weight, "_aklr_q_b_qrep", tp_size)
        kc_qrep = _held(
            kc_weight,
            "_aklr_w_kc_qrep",
            lambda: _replicated(kc_weight, "_aklr_kc_group", tp_size).transpose(1, 2),
        )
        x = torch.empty_like(prefix)
        attn_res_hip(
            prefix, bank, score_weight, in_norm_weight, x, n_blocks, eps, eps, write_prefix=write_bank
        )
        latent = replicated_linear(x, qkv_a_weight)
        q_latent, k_nope = _fused_qk_rmsnorm(
            latent[:, :q_lora], q_a_norm_weight, latent[:, q_lora : q_lora + kv_lora], kv_a_norm_weight, eps
        )
        q = _qrep_linear(q_latent, q_b_qrep).view(rows, heads * tp_size, -1)
        q_nope, q_pe = q[..., :nope], q[..., nope:]
        absorbed = q_nope.new_empty(rows, q_nope.shape[1], kv_lora)
        torch.bmm(q_nope.transpose(0, 1), kc_qrep, out=absorbed.transpose(0, 1))
        key_gate = replicated_linear(x, k_gate_weight)
        query = replicated_linear(q_latent, wq_b_weight).view(rows, -1, 128)
        tail = self._tail.baseline(
            key_gate=key_gate, query=query, k_norm_weight=k_norm_weight, k_norm_bias=k_norm_bias,
            out_cache_loc=out_cache_loc, index_k_cache=index_k_cache, rank=dist.get_rank(), cp_world_size=tp_size,
            k_norm_eps=k_norm_eps,
        )  # fmt: skip
        return {
            "q_nope": absorbed,
            "q_pe": q_pe,
            "q_latent": q_latent,
            "x": x,
            "k_nope": k_nope,
            "k_pe": latent[:, q_lora + kv_lora :],
            "gate": replicated_linear(x, g_weight),
            **tail,
        }
