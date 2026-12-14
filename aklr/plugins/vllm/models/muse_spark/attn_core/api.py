# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from typing import Any, NamedTuple

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.muse_spark.attn_core.contract import MUSE_SPARK_ATTN_CORE

__all__ = ["DecodeStep", "attend", "decode_step", "muse_spark_attn_core"]

_VERSIONS = ("0.35.0",)


@api(MUSE_SPARK_ATTN_CORE)
def muse_spark_attn_core(
    qkv,
    kv_cache,
    cu_seqlens_q,
    seqused_k,
    block_table,
    slot_mapping,
    positions,
    cos_sin,
    softmax_scale,
    max_seqlen_q,
    window_size=(-1, -1),
    rope=True,
    eps=1e-5,
    out_dtype=None,
    out=None,
): ...


class DecodeStep(NamedTuple):
    """What the op takes of vLLM's state besides the layer's input: the layer's cache and the step's
    attention metadata, as vLLM's ROCM_AITER_FA backend hands them to aiter for a multi-token decode."""

    kv_cache: Any
    cu_seqlens_q: Any
    seqused_k: Any
    block_table: Any
    slot_mapping: Any
    cos_sin: Any
    softmax_scale: float
    max_seqlen_q: int
    window_size: tuple[int, int]
    rope: bool
    eps: float


# a layer without RoPE has no rotary table: the op's cos_sin operand is then one row of the layer's head_dim, never
# read; one a (device, head_dim)
_NO_TABLE: dict = {}

# the layer's attribute for vLLM's speculative_config.enable_adaptive_verification, read on the layer's first
# call under vLLM's config (its profiling run): vLLM sets no config while it captures graphs
_ADAPTIVE = "_aklr_adaptive_verification"


def decode_step(attention, hidden_states) -> DecodeStep | None:
    """The step's operands when ``attention`` (a MuseSparkAttention) is about to run a multi-token decode
    of nothing else, every request the same number of new tokens, on a bf16 cache it inserts into with
    vLLM's fused op; else None: vLLM's own two calls run. ``hidden_states`` is read for the step's rows
    alone (the layer's input, or its projection).

    None also inside a piecewise CUDA graph capture: there vLLM runs the attention outside the graph at
    every step, on that step's batch, while the insert in front of it is captured; one op for both would
    be captured with the capture's batch.

    None also where a KV connector is configured (P/D disaggregation, layer-wise loading, offloading):
    vLLM's attention call waits for the layer's KV and saves it around the kernel, and the op runs no
    such hook.

    None also inside any graph capture with adaptive verification on, or not yet known to be off: vLLM's
    full graphs of it replay any mix of 1 to k+1 new tokens a request, and the op takes the captured
    batch's count of new tokens for every replay's."""
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
    from vllm.distributed.kv_transfer import has_kv_transfer_group
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.attention.attention import get_attention_context

    adaptive = getattr(attention, _ADAPTIVE, None)
    if adaptive is None and (config := get_current_vllm_config_or_none()) is not None:
        adaptive = bool(getattr(config.speculative_config, "enable_adaptive_verification", False))
        setattr(attention, _ADAPTIVE, adaptive)
    if adaptive is not False and torch.cuda.is_current_stream_capturing():
        return None
    if (
        not (attention.fused_qk_norm_rope_kv_insert and attention.use_o_gate)
        or not is_forward_context_available()
        or has_kv_transfer_group()
    ):
        return None
    capture = BreakableCUDAGraphCapture.current()
    # the test vLLM's eager_break_during_capture makes for the attention op
    if (
        capture is not None
        and capture._capturing
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
    ):
        return None
    layer = attention.attn
    impl = layer.impl
    metadata, _, kv_cache, slot_mapping = get_attention_context(layer.layer_name)
    if metadata is None or slot_mapping is None or kv_cache.numel() == 0:
        return None
    rows = hidden_states.shape[0]
    decode = getattr(metadata, "decode_metadata", None)
    if (
        decode is None
        or metadata.num_prefills
        or metadata.num_extends
        or not metadata.causal
        or metadata.num_actual_tokens != rows
        or metadata.num_decode_tokens != rows
        or decode.max_query_len < 2
        or metadata.num_decodes * decode.max_query_len != rows
        or layer.kv_cache_dtype not in ("auto", "bfloat16")
        or kv_cache.dtype != torch.bfloat16
        or impl.sinks is not None
        or impl.alibi_slopes is not None
        or impl.logits_soft_cap not in (None, 0.0)
        or layer.kv_sharing_target_layer_name is not None
        or slot_mapping.shape[0] != rows
    ):
        return None
    rope = bool(attention.use_rope)
    if rope:
        cos_sin = attention.rotary_emb.cos_sin_cache
        if cos_sin.dtype != torch.float32 or attention.rotary_emb.rotary_dim != attention.head_dim:
            return None
    else:
        key = (kv_cache.device, attention.head_dim)
        cos_sin = _NO_TABLE.get(key)
        if cos_sin is None:
            cos_sin = _NO_TABLE[key] = torch.zeros(
                (1, attention.head_dim), dtype=torch.float32, device=kv_cache.device
            )
    n_requests = metadata.num_decodes
    return DecodeStep(
        kv_cache=kv_cache,
        cu_seqlens_q=metadata.query_start_loc[: n_requests + 1],
        seqused_k=metadata.seq_lens[:n_requests],
        block_table=metadata.block_table[:n_requests],
        slot_mapping=slot_mapping,
        cos_sin=cos_sin,
        softmax_scale=float(impl.scale),
        max_seqlen_q=int(decode.max_query_len),
        window_size=tuple(impl.sliding_window),
        rope=rope,
        eps=float(attention.rms_norm_eps),
    )


def _vllm(attention, positions, qkv):
    """vLLM's two calls on the projection, as ``MuseSparkAttention.forward`` makes them: where the layer
    inserts with its fused op the attention is handed no key or value, so that it does not write the
    cache again."""
    q, k, v, gate = attention._qk_norm_rope_kv_insert(qkv, positions)
    if attention.fused_qk_norm_rope_kv_insert:
        return attention.attn(q, None, None), gate
    return attention.attn(q, k, v), gate


def _core(attention, positions, qkv, step):
    if step is None:
        return _vllm(attention, positions, qkv)
    out = muse_spark_attn_core(
        qkv,
        step.kv_cache,
        step.cu_seqlens_q,
        step.seqused_k,
        step.block_table,
        step.slot_mapping,
        positions,
        step.cos_sin,
        step.softmax_scale,
        step.max_seqlen_q,
        window_size=step.window_size,
        rope=step.rope,
        eps=step.eps,
        out_dtype=qkv.dtype,  # the contract takes no call that leaves it out
    )
    if isinstance(out, FallbackReason):
        return _vllm(attention, positions, qkv)
    # the output gate's columns, as _qk_norm_rope_kv_insert splits them off
    return out.view(out.shape[0], -1), qkv[:, attention.q_size + 2 * attention.kv_size :]


def attend(attention, positions, qkv):
    """``(attn_output, gate)`` of ``attention`` (a MuseSparkAttention) for its QKV projection ``qkv``: what
    ``MuseSparkAttention.forward`` computes between the projection and ``back``. The op's where the step
    is one it states (``decode_step``) and it serves the call, else vLLM's two calls on ``qkv``. For a
    route that runs the layer's attention itself instead of calling ``MuseSparkAttention.forward``, which
    this module's own route replaces."""
    return _core(attention, positions, qkv, decode_step(attention, qkv))


@vllm_route(
    "vllm.models.muse_spark.amd.model.MuseSparkDecoderLayer.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkAttention.forward",
    versions=_VERSIONS,
)
def _attention(self, positions, hidden_states, shard=None):
    """MuseSparkAttention.forward with the stretch between its QKV projection and its output gate as one
    op: vLLM's own QK-norm + RoPE + KV-cache insert (one launch) and the attention aiter runs after it,
    whose kernel reads the keys and values it has just made. A call the op does not state or does not
    serve runs vLLM's two, on the projection already made. A step whose stream vLLM 0.35.0 keeps by token
    (``shard``: its attention gathers the step's rows before the projection and reduce-scatters its
    output) is vLLM's forward."""
    if shard is not None:
        return FallbackReason.OUT_OF_CONTRACT
    step = decode_step(self, hidden_states)
    if step is None:
        return FallbackReason.OUT_OF_CONTRACT
    qkv, _ = self.qkv_proj(hidden_states)
    return self.back(*_core(self, positions, qkv, step))
