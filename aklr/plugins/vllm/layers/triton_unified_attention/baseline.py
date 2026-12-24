# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0's TRITON_ATTN backend runs (``TritonAttentionImpl.forward``,
``v1/attention/backends/triton_attn.py``): its own Triton ``unified_attention``
(``v1/attention/ops/triton_unified_attention.py``) with the split-K threshold, segment count and scratch its
metadata builder hands every call, and the cache's quantization mode by its dtype. vLLM picks the split-K (3D)
launch only for causal masking, up to 8 new tokens a request and at most the threshold's requests; a non-causal
call (a draft block's queries) always runs the one-program-per-query-block (2D) launch."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["TritonUnifiedAttentionBaseline"]

# TritonAttentionMetadataBuilder: MIN_LAUNCH_GRID_SIZE_2D // n_kv_heads requests, NUM_PAR_SOFTMAX_SEGMENTS
_MIN_LAUNCH_GRID_SIZE_2D = 128
_SEGMENTS = 16


class TritonUnifiedAttentionBaseline(OpBaseline):
    # marks the framework's own call: opcheck and the forge tooling hold a candidate to the bounds against it too (31-35 dB
    # measured against vLLM's launch); `aklr validate` compares a candidate with the reference only, the contract's 20 dB
    framework_call = True

    def baseline(
        self,
        *,
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        block_table,
        softmax_scale,
        max_seqlen_q,
        window_size=(-1, -1),
        causal=True,
        kv_cache_storage="row_major",
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        out_dtype=None,
        out=None,
    ):
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention
        from vllm.v1.kv_cache_interface import KVQuantMode

        if out is None:
            out = torch.empty(q.shape, dtype=out_dtype or torch.bfloat16, device=q.device)
        n_heads, head_dim = q.shape[1], q.shape[2]
        threshold = _MIN_LAUNCH_GRID_SIZE_2D // k.shape[2]
        rows = max(q.shape[0], 1)
        padded = triton_next_power_of_2(head_dim)
        segm_output = torch.empty(rows, n_heads, _SEGMENTS, padded, dtype=torch.float32, device=q.device)
        segm_max = torch.empty(rows, n_heads, _SEGMENTS, dtype=torch.float32, device=q.device)
        segm_expsum = torch.empty(rows, n_heads, _SEGMENTS, dtype=torch.float32, device=q.device)
        fp8_cache = k.element_size() == 1
        unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            # what vLLM passes when it captures a graph: the table's width
            max_seqlen_k=block_table.shape[1] * k.shape[1],
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            block_table=block_table,
            softcap=softcap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=threshold,
            num_par_softmax_segments=_SEGMENTS,
            softmax_segm_output=segm_output,
            softmax_segm_max=segm_max,
            softmax_segm_expsum=segm_expsum,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if fp8_cache else KVQuantMode.NONE,
        )
        return {"out": out}


def triton_next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()
