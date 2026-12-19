# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI
# Applies to the route that hands a dense layer's step, from the fused QK norm / RoPE to the attention output, to the
# op, and the operands it hands over, adapted from kernels created by OpenAI.

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.dense_attention.contract import MINIMAX_M3_DENSE_ATTENTION

__all__ = ["minimax_m3_dense_attention"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_HEAD_DIM = 128
_ROTARY_DIM = 64
# vLLM's attention implementations the op stands for, by the backend the baseline runs
_BACKENDS = {"RocmAiterUnifiedAttentionImpl": "rocm_aiter_unified_attn", "TritonAttentionImpl": "triton_attn"}


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr minimax_m3 dense attention route falls back: %s", reason)


@api(MINIMAX_M3_DENSE_ATTENTION)
def minimax_m3_dense_attention(
    qkv,
    q_norm_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    kv_cache,
    slot_mapping,
    query_start_loc,
    seq_lens,
    block_table,
    k_scale,
    v_scale,
    q_scale=None,
    max_query_len=1,
    backend="rocm_aiter_unified_attn",
    eps=1e-6,
    sm_scale=128**-0.5,
    out=None,
): ...


def _vllms_layer(self) -> str | None:
    """Why the layer stays vLLM's whole, else None: what the op does not state, read off the layer alone."""
    attn, rope = self.attn, self.rotary_emb
    impl = attn.impl
    window = getattr(impl, "sliding_window", None)
    paths = (
        ("not the AITER unified or Triton attention", type(impl).__name__ not in _BACKENDS),
        ("heads", (self.num_kv_heads, self.head_dim, attn.head_size) != (1, _HEAD_DIM, _HEAD_DIM)),
        ("not NeoX RoPE on 64 features", rope.rotary_dim != _ROTARY_DIM or not rope.is_neox_style),
        ("no bf16 RoPE cache", rope.cos_sin_cache.dtype != torch.bfloat16),
        ("no fp8 KV cache", attn.kv_cache_dtype not in ("fp8", "fp8_e4m3")),
        ("a sliding window", window not in (None, (-1, -1))),
        (
            "sinks or ALiBi",
            getattr(impl, "sinks", None) is not None or getattr(impl, "alibi_slopes", None) is not None,
        ),
        ("a logit softcap", getattr(impl, "logits_soft_cap", None) not in (None, 0, 0.0)),
        ("a shared KV cache", attn.kv_sharing_target_layer_name is not None),
        ("the shuffled KV layout", getattr(impl, "_shuffle_kv_layout", False)),
        ("a per-token-head quantized cache", getattr(impl, "_is_per_token_head_quant", False)),
        ("a per-head query scale", attn.query_quant is not None and attn._q_scale.numel() != 1),
        ("unequal norm epsilons", self.q_norm.variance_epsilon != self.k_norm.variance_epsilon),
    )
    failed = [name for name, bad in paths if bad]
    return f"out of contract ({', '.join(failed)})" if failed else None


def _step(attn):
    """(metadata, kv_cache, slot_mapping) of the step for the layer, or the reason it stays vLLM's."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import get_attention_context

    context = get_forward_context()
    if getattr(context.cudagraph_runtime_mode, "name", None) == "PIECEWISE":
        return "a PIECEWISE graph: vLLM's capture runs its attention eagerly at every replay"
    if context.attn_metadata is None:
        return "no metadata (the memory-profiling run)"
    metadata, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
    if metadata is None:
        return "no metadata (the memory-profiling run)"
    if not getattr(metadata, "causal", True) or getattr(metadata, "use_cascade", False):
        return "a non-causal or cascade step"
    if slot_mapping is None or slot_mapping.shape[0] < metadata.num_actual_tokens:
        return "no slot for a row"
    return metadata, kv_cache, slot_mapping


def _call(self, metadata, kv_cache, slot_mapping, positions, qkv, out):
    """The op's operands: vLLM's tensors for the step's rows, as views."""
    attn, n = self.attn, metadata.num_actual_tokens
    return {
        "qkv": qkv[:n],
        "q_norm_weight": self.q_norm.weight,
        "k_norm_weight": self.k_norm.weight,
        "cos_sin_cache": self.rotary_emb.cos_sin_cache,
        "positions": positions[:n],
        "kv_cache": kv_cache.view(torch.float8_e4m3fn),
        "slot_mapping": slot_mapping[:n],
        "query_start_loc": metadata.query_start_loc,
        "seq_lens": metadata.seq_lens,
        "block_table": metadata.block_table,
        "k_scale": attn._k_scale.reshape(1),
        "v_scale": attn._v_scale.reshape(1),
        "q_scale": attn._q_scale.reshape(1) if attn.query_quant is not None else None,
        "max_query_len": metadata.max_query_len,
        "backend": _BACKENDS[type(attn.impl).__name__],
        "eps": self.q_norm.variance_epsilon,
        "sm_scale": attn.impl.scale,
        "out": out[:n],
    }


@vllm_route(
    "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward",
    "vllm.models.minimax_m3.amd.model.MiniMaxM3Attention.forward",
    versions=("0.35.0",),
)
def _forward(self, positions, hidden_states):
    """MiniMax-M3's dense attention layer on ROCm with the AITER unified or the Triton attention (fp8 KV, unshuffled,
    one KV head a rank): qkv_proj, then the fused QK norm / RoPE, the cache insert and the attention in one op
    (minimax_m3_dense_attention), then o_proj. A step the op declines runs vLLM's own calls after qkv_proj. Also
    vLLM's: a quantized activation for qkv_proj, any other backend, head shape, RoPE or cache quantization, a sliding
    window, sinks, ALiBi or softcap, a shared or shuffled KV cache, the memory-profiling run (no metadata), a
    non-causal or cascade step and a PIECEWISE graph, whose capture breaks out to vLLM's eager attention."""
    why = None if isinstance(hidden_states, torch.Tensor) else "a quantized activation"
    why = why or _vllms_layer(self)
    step = why or _step(self.attn)
    if isinstance(step, str):
        _once(step)
        return FallbackReason.OUT_OF_CONTRACT
    metadata, kv_cache, slot_mapping = step
    qkv, _ = self.qkv_proj(hidden_states)
    n_heads = self.num_heads
    out = torch.empty((qkv.shape[0], n_heads, _HEAD_DIM), dtype=qkv.dtype, device=qkv.device)
    call = _call(self, metadata, kv_cache, slot_mapping, positions, qkv, out)
    reason = minimax_m3_dense_attention.fallback_reason(**call)
    result = reason if reason is not None else minimax_m3_dense_attention(**call)
    if isinstance(result, FallbackReason):
        from vllm import _custom_ops as ops

        ops.fused_minimax_m3_qknorm_rope_kv_insert(
            qkv, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions, n_heads,
            self.num_kv_heads, self.rotary_emb.rotary_dim, self.q_norm.variance_epsilon, kv_cache_dtype="auto",
        )  # fmt: skip
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output
    output, _ = self.o_proj(out.view(qkv.shape[0], n_heads * _HEAD_DIM))
    return output
