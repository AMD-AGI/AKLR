# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.dspark_ctx_kv.contract import MINIMAX_M3_DSPARK_CTX_KV

__all__ = ["minimax_m3_dspark_ctx_kv"]

_MODULE = "vllm.models.minimax_m3.common.dspark"
# the cache dtypes stored as fp8 e4m3 of the values at a per-layer scale (not the per-token-head modes)
_FP8_CACHES = ("fp8", "fp8_e4m3")


@api(MINIMAX_M3_DSPARK_CTX_KV)
def minimax_m3_dspark_ctx_kv(
    all_kv, k_norm_weight, cos_sin_cache, positions, slot_mapping, kv_cache, eps=1e-6, no_values=None
): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed. The draft's
# FULL graph holds this call (DFlashSpeculator's context step), with rows of the graph's width, -1 slots past the batch.
@vllm_route(
    "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM.precompute_and_store_context_kv",
    f"{_MODULE}.MiniMaxM3DSparkModel.precompute_and_store_context_kv",
    versions=("0.35.0",),
)
def _precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
    """vLLM's fused projection, then the op in place of the rest of its ROCm path (DFlashQwen3Model's: the permute,
    the K-norms, the RoPE, the cache writes). Asked before the projection runs, so that a call the op does not take is
    vLLM's whole, its projection made once."""
    slot_mapping = _one_slot_mapping(context_slot_mapping)
    kv_cache = (
        None if slot_mapping is None or _falls_back(self, context_states) else _draft_cache(self._attn_layers)
    )
    if kv_cache is None:
        return FallbackReason.OUT_OF_CONTRACT
    n_ctx, n_layers, n_kv_heads, head_dim = (
        context_states.shape[0],
        self._num_attn_layers,
        self._num_kv_heads,
        self._head_dim,
    )
    rest = (self._k_norm_weights, self._rope_cos_sin_cache, context_positions, slot_mapping, kv_cache)
    # the projection's output to come, allocated and not written: what the op is asked about
    planned = context_states.new_empty((n_ctx, n_layers, 2, n_kv_heads, head_dim))
    reason = minimax_m3_dspark_ctx_kv.fallback_reason(planned, *rest, self._rms_norm_eps)
    if reason is not None:
        return reason
    all_kv = self._project_context_kv_token_major(context_states, n_ctx, n_layers, n_kv_heads, head_dim)
    result = minimax_m3_dspark_ctx_kv(all_kv, *rest, self._rms_norm_eps)
    return result if isinstance(result, FallbackReason) else None


def _one_slot_mapping(slot_mapping):
    """The context slots, where every draft layer takes the same tensor (vLLM's _shared_slot_mapping); None for a
    dummy run (no slots: vLLM computes and stores nothing) and for layers in several KV cache groups."""
    if slot_mapping is None or isinstance(slot_mapping, torch.Tensor):
        return slot_mapping
    first = slot_mapping[0]
    if first is None or any(s is None or s.data_ptr() != first.data_ptr() for s in slot_mapping):
        return None
    return first


def _falls_back(self, context_states) -> bool:
    """Whether MiniMaxM3DSparkModel's call takes a branch of the ROCm path the op does not cover: its fused buffers
    not built yet, a hidden state not bf16 (vLLM's one-launch writer's condition too), RoPE not NeoX over the head,
    V scaled (v_scale), a K-norm epsilon apart from the one the op takes."""
    if not hasattr(self, "_num_attn_layers") or context_states.dtype != torch.bfloat16:
        return True
    return (
        not self._rope_is_neox
        or self._rope_head_size != self._head_dim
        or getattr(self.layers[0].self_attn, "v_scale", None) is not None
        or any(layer.self_attn.k_norm.variance_epsilon != self._rms_norm_eps for layer in self.layers)
    )


def _draft_cache(attn_layers):
    """The draft layers' caches as the op's one [layers, blocks, heads, block_size, 2 * head_dim] fp8 tensor: where
    each is TRITON_ATTN's fp8 cache at unit K and V scales, a contiguous [blocks, heads, block_size, 2 * head_dim]
    byte view, and the layers follow one another in one allocation (vLLM's layer-outermost layouts); else None."""
    first = attn_layers[0].kv_cache
    if first.dtype != torch.uint8 or first.dim() != 4 or not first.is_contiguous():
        return None
    storage, step = first.untyped_storage().data_ptr(), first.numel()
    for i, attn in enumerate(attn_layers):
        cache = attn.kv_cache
        if (
            attn.kv_cache_dtype not in _FP8_CACHES
            or attn.attn_backend.get_name() != "TRITON_ATTN"
            or attn._k_scale_float != 1.0
            or attn._v_scale_float != 1.0
            or cache.dtype != first.dtype
            or cache.shape != first.shape
            or cache.stride() != first.stride()
            or cache.untyped_storage().data_ptr() != storage
            or cache.data_ptr() != first.data_ptr() + i * step
        ):
            return None
    return first.as_strided((len(attn_layers), *first.shape), (step, *first.stride())).view(
        torch.float8_e4m3fn
    )
