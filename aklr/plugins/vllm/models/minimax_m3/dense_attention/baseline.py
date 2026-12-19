# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

"""What vLLM 0.35.0 runs for a MiniMax-M3 dense attention layer on ROCm (``models/minimax_m3/amd``,
``MiniMaxM3Attention.forward`` from the fused op to ``self.attn``): ``fused_minimax_m3_qknorm_rope_kv_insert`` in place
on qkv (its norm and RoPE; vLLM passes kv_cache_dtype "auto", so the op writes no cache), the query's static fp8
quantization ``Attention.forward`` applies when the backend takes an fp8 query (``QuantFP8``'s native path), then the
backend's cache insert and attention at the max_seq_len vLLM captures its decode graphs with (its max_model_len: the
table's width in tokens). ``rocm_aiter_unified_attn``: ``reshape_and_cache_flash`` and AITER's Triton
``unified_attention`` (``RocmAiterUnifiedAttentionImpl``, the unshuffled cache vLLM keeps on gfx950); ``triton_attn``:
``triton_reshape_and_cache_flash`` and vLLM's Triton ``unified_attention`` with its metadata builder's split-K
threshold, segments and scratch (``TritonAttentionImpl``)."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MiniMaxM3DenseAttentionBaseline"]

_HEAD_DIM = 128
_ROTARY_DIM = 64
_FP8_MAX = 448.0
# TritonAttentionMetadataBuilder: MIN_LAUNCH_GRID_SIZE_2D // n_kv_heads requests, NUM_PAR_SOFTMAX_SEGMENTS
_MIN_LAUNCH_GRID_SIZE_2D = 128
_SEGMENTS = 16


class MiniMaxM3DenseAttentionBaseline(OpBaseline):
    framework_call = True

    def baseline(self, *, qkv, q_norm_weight, k_norm_weight, cos_sin_cache, positions, kv_cache, slot_mapping,
                 query_start_loc, seq_lens, block_table, k_scale, v_scale, q_scale=None, max_query_len=1,
                 backend="rocm_aiter_unified_attn", eps=1e-6, sm_scale=_HEAD_DIM**-0.5, out=None):  # fmt: skip
        from vllm import _custom_ops as ops

        n_rows = qkv.shape[0]
        n_heads = qkv.shape[1] // _HEAD_DIM - 2
        ops.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv, q_norm_weight, k_norm_weight, cos_sin_cache, positions[:n_rows], n_heads, 1, _ROTARY_DIM, eps,
            kv_cache_dtype="auto",
        )  # fmt: skip
        query, key, value = qkv.split([n_heads * _HEAD_DIM, _HEAD_DIM, _HEAD_DIM], dim=-1)
        if q_scale is not None:
            query = (query.to(torch.float32) * q_scale.reciprocal()).clamp(-_FP8_MAX, _FP8_MAX)
            query = query.to(torch.float8_e4m3fn)
        query = query.view(n_rows, n_heads, _HEAD_DIM)
        key, value = key.view(n_rows, 1, _HEAD_DIM), value.view(n_rows, 1, _HEAD_DIM)
        key_cache, value_cache = kv_cache.transpose(1, 2).split(_HEAD_DIM, dim=-1)
        if out is None:
            out = torch.empty((n_rows, n_heads, _HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        common = {
            "q": query,
            "k": key_cache,
            "v": value_cache,
            "out": out,
            "cu_seqlens_q": query_start_loc,
            "max_seqlen_q": int(max_query_len),
            "seqused_k": seq_lens,
            "max_seqlen_k": block_table.shape[1] * kv_cache.shape[2],
            "softmax_scale": sm_scale,
            "causal": True,
            "window_size": (-1, -1),
            "block_table": block_table,
            "softcap": 0,
            "q_descale": q_scale,
        }
        if backend == "triton_attn":
            from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash
            from vllm.v1.attention.ops.triton_unified_attention import unified_attention
            from vllm.v1.kv_cache_interface import KVQuantMode

            triton_reshape_and_cache_flash(
                key, value, key_cache, value_cache, slot_mapping, "fp8", k_scale, v_scale
            )
            descale_shape = (seq_lens.shape[0], 1)
            rows = max(n_rows, 1)
            segm = (rows, n_heads, _SEGMENTS)
            unified_attention(
                **common,
                k_descale=k_scale.expand(descale_shape),
                v_descale=v_scale.expand(descale_shape),
                seq_threshold_3D=_MIN_LAUNCH_GRID_SIZE_2D,
                num_par_softmax_segments=_SEGMENTS,
                softmax_segm_output=torch.empty((*segm, _HEAD_DIM), dtype=torch.float32, device=qkv.device),
                softmax_segm_max=torch.empty(segm, dtype=torch.float32, device=qkv.device),
                softmax_segm_expsum=torch.empty(segm, dtype=torch.float32, device=qkv.device),
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        else:
            from aiter.ops.triton.unified_attention import unified_attention

            ops.reshape_and_cache_flash(
                key, value, key_cache, value_cache, slot_mapping, "fp8", k_scale, v_scale
            )
            unified_attention(
                **common,
                k_descale=k_scale,
                v_descale=v_scale,
                alibi_slopes=None,
                sinks=None,
                output_scale=None,
                shuffled_kv_cache=False,
            )
        return {"out": out, "kv_cache": kv_cache}
