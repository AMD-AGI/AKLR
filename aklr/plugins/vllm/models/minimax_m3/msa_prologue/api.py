# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.msa_prologue.contract import MINIMAX_M3_MSA_PROLOGUE

__all__ = ["minimax_m3_msa_prologue"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_FP8_KV = ("fp8", "fp8_e4m3")


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a forward back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr minimax_m3 msa prologue route falls back: %s", reason)


@api(MINIMAX_M3_MSA_PROLOGUE)
def minimax_m3_msa_prologue(
    qkv,
    q_norm_weight,
    k_norm_weight,
    index_q_norm_weight,
    index_k_norm_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_k_cache,
    k_scale,
    v_scale,
    eps=1e-6,
    q=None,
    index_q=None,
): ...


def _blocks(k_cache, v_cache):
    """vLLM's KV cache as [blocks, 2, 128, 128] when its key and value views are one buffer's (a block's 8 key pages,
    then its 8 value pages, the value view 8 pages in), else None."""
    page = k_cache[0].numel()
    one_buffer = (
        k_cache.is_contiguous()
        and k_cache.shape[1:] == (1, 8, 16, 16)
        and k_cache.shape[0] % 16 == 0
        and v_cache.shape == (k_cache.shape[0] - 8, 1, 1, 128, 16)
        and v_cache.dtype == k_cache.dtype
        and v_cache.data_ptr() == k_cache.data_ptr() + 8 * page
    )
    return k_cache.view(-1, 2, 128, 128) if one_buffer else None


def _vllms_layer(self) -> str | None:
    """Why the layer's forward stays vLLM's whole, else None: what the op does not state."""
    paths = (
        ("the NVFP4 KV cache", self.use_nvfp4_kv),
        ("not the AITER sparse attend", not self.use_aiter_sparse_pa),
        (
            "a layer reusing another's selection (no index branch)",
            self.skip_index_topk or self.indexer is None,
        ),
        ("the context-parallel indexer", self.indexer_cp),
    )
    failed = [name for name, bad in paths if bad]
    if not failed:
        rotary = self.rotary_emb
        heads = (self.num_kv_heads, self.num_idx_heads, self.head_dim, self.idx_head_dim)
        shapes = (
            ("no fp8 KV cache", self.kv_cache_dtype not in _FP8_KV),
            ("no fp8 index cache", self.indexer.index_cache.dtype != torch.float8_e4m3fn),
            ("heads", heads != (1, 1, 128, 128)),
            ("rotary", (rotary.rotary_dim, getattr(rotary, "is_neox_style", True)) != (64, True)),
        )
        failed = [name for name, bad in shapes if bad]
    return f"out of contract ({', '.join(failed)})" if failed else None


@vllm_route(
    "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward",
    "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward",
    versions=("0.35.0",),
)
def _forward(self, positions, hidden_states):
    """MiniMax-M3's sparse attention layer on ROCm with the AITER sparse attend (fp8 KV in the shuffled page-16
    layout, fp8 index cache), as vLLM's forward runs it: the fused qkv projection, the prologue (minimax_m3_msa_prologue
    in place of AITER's fused_qknorm_idxrqknorm, which runs where the op declines the step), the attention
    (_run_attention, itself routed to the MSA ops) and o_proj.

    vLLM's whole: the NVFP4 KV cache, a layer reusing another's selection (no index branch), the context-parallel
    indexer, a bf16 KV or index cache, any head or rotary shape but MiniMax-M3's at TP4 or more (one KV head and one
    index head a rank, 64 NeoX-rotated features), a layer vLLM runs without AITER's fused prologue, and the
    memory-profiling run (no slot mapping)."""
    why = _vllms_layer(self)
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.forward_context import get_forward_context

    slots = get_forward_context().slot_mapping
    if not isinstance(slots, dict) or self.layer_name not in slots:
        return FallbackReason.OUT_OF_CONTRACT
    k_scale, v_scale = getattr(self, "_k_scale", None), getattr(self, "_v_scale", None)
    if not rocm_aiter_ops.fused_qknorm_idxrqknorm_enabled(self.kv_cache_dtype, k_scale, v_scale):
        _once("vLLM runs this layer without AITER's fused prologue")
        return FallbackReason.OUT_OF_CONTRACT
    qkv, _ = self.qkv_proj(hidden_states)
    n_tokens = qkv.shape[0]
    k_cache, v_cache = self.get_aiter_sparse_pa_kv_cache()
    page16 = self._get_aiter_sparse_pa_slot_mapping(slots[self.layer_name], k_cache, v_cache)
    kv_cache = _blocks(k_cache, v_cache)
    index_cache = self.indexer.index_cache
    index_slots = slots[index_cache.prefix]
    q = qkv.new_empty((n_tokens, self.q_size))
    index_q = qkv.new_empty((n_tokens, self.index_q_size), dtype=index_cache.dtype)
    cos_sin_cache, eps = self.rotary_emb.cos_sin_cache, self.q_norm.variance_epsilon
    result = FallbackReason.OUT_OF_CONTRACT
    if kv_cache is None:
        _once("the KV cache's keys and values are not one block's halves")
    else:
        result = minimax_m3_msa_prologue(
            qkv=qkv,
            q_norm_weight=self.q_norm.weight,
            k_norm_weight=self.k_norm.weight,
            index_q_norm_weight=self.index_q_norm.weight,
            index_k_norm_weight=self.index_k_norm.weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            slot_mapping=page16,
            index_slot_mapping=index_slots,
            kv_cache=kv_cache,
            index_k_cache=index_cache.kv_cache,
            k_scale=k_scale.reshape(1),
            v_scale=v_scale.reshape(1),
            eps=eps,
            q=q.view(n_tokens, self.num_heads, self.head_dim),
            index_q=index_q,
        )
    if isinstance(result, FallbackReason):
        rocm_aiter_ops.fused_qknorm_idxrqknorm(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            positions,
            self.num_heads,
            self.num_kv_heads,
            self.rotary_emb.rotary_dim,
            eps,
            page16,
            k_cache,
            v_cache,
            q,
            self.kv_cache_dtype,
            k_scale,
            v_scale,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            self.num_idx_heads,
            index_cache.kv_cache,
            index_q,
            index_slots,
        )
    output = torch.empty_like(q)
    attn_output = self._run_attention(q, index_q, output)
    output, _ = self.o_proj(attn_output)
    return output
