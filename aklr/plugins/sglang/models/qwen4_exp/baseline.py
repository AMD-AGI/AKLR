# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs for a Qwen3.8 QSA layer's prologue on HIP: forward_prepare_fused_gate's fused Gemma QK
norm and gate split, the rotary module's Triton mRoPE with three position rows (MRotaryEmbedding.forward_triton)
or its torch RoPE with one (forward_native, the MTP draft layer's), and, for the KV-store op, the hybrid pool's
set_kv_buffer as QwenSparseAttnBackend calls it: K and V divided in place by the unit scales, cast to the pool's
dtype and stored by sglang's store kernel."""

from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.qwen4_exp.reference import MROPE_SECTION, ROTARY_DIM

__all__ = ["QsaPrologueBaseline", "QsaPrologueKvStoreBaseline"]


def _prepare(
    projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
):
    """The rotated query and key rows, as sglang hands them to the attention."""
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    rows, heads, _ = projected_query_gate.shape
    head_dim = projected_key.shape[2]
    query, key, _ = fused_qk_gemma_rmsnorm_with_gate(
        projected_query_gate.flatten(1),
        projected_key.flatten(1),
        q_norm_weight,
        k_norm_weight,
        eps,
        head_dim,
        heads,
    )
    query, key = query.view(rows, -1), key.view(rows, -1)
    if positions.shape[0] == 3:
        triton_mrope_fused(
            query,
            key,
            cos_sin_cache,
            positions,
            list(MROPE_SECTION),
            head_dim,
            ROTARY_DIM,
            True,
            False,
            True,
            None,
        )
    else:
        rope = SimpleNamespace(
            cos_sin_cache=cos_sin_cache,
            mrope_section=list(MROPE_SECTION),
            mrope_interleaved=True,
            head_size=head_dim,
            rotary_dim=ROTARY_DIM,
            is_neox_style=True,
        )
        query, key = MRotaryEmbedding.forward_native(rope, positions[0], query, key)
    return query, key


class QsaPrologueBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_query_gate,
        projected_key,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        eps=1e-6,
        input_storage="row_major",
        rotated_query=None,
        rotated_key=None,
    ):
        """_prepare: the rotated Q and K sglang hands to RadixAttention."""
        query_rows, key_rows = _prepare(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        return {"rotated_query": query_rows, "rotated_key": key_rows}


class QsaPrologueKvStoreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_query_gate,
        projected_key,
        projected_value,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        eps=1e-6,
        input_storage="row_major",
        rotated_query=None,
    ):
        """_prepare, then set_kv_buffer's write at unit scales (HybridLinearKVPool's default): the rotated Q, and
        both pools as the call leaves them."""
        from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

        rows, kv_heads, head_dim = projected_key.shape
        query_rows, key_rows = _prepare(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        key_rows = key_rows.view(rows, kv_heads, head_dim)
        value_rows = projected_value
        store_dtype = key_cache.dtype
        if key_rows.dtype != key_cache.dtype:
            # in place, as sglang does: dividing by 1 leaves the values as they came
            key_rows.div_(1.0)
            value_rows.div_(1.0)
            key_rows, value_rows = key_rows.to(key_cache.dtype), value_rows.to(key_cache.dtype)
            # sglang's pools store FP8 as bytes
            store_dtype = torch.uint8
            key_rows, value_rows = key_rows.view(store_dtype), value_rows.view(store_dtype)
        _set_kv_buffer_impl(
            key_rows,
            value_rows,
            key_cache.view(store_dtype),
            value_cache.view(store_dtype),
            cache_locations,
            row_dim=kv_heads * head_dim,
            store_dtype=store_dtype,
            device_module=torch.cuda,
            size_limit=key_cache.shape[0],
            v_row_dim=kv_heads * head_dim,
        )
        return {"rotated_query": query_rows, "key_cache": key_cache, "value_cache": value_cache}
