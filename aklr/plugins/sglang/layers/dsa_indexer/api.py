# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import weakref

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_indexer.contract import (
    DSA_INDEXER_KEY_PREPARE,
    DSA_INDEXER_NOPE_TAIL,
    DSA_INDEXER_PREPARE,
    DSA_INDEXER_PREPARE_FP8,
    DSA_KPOOL_INDEXER_PREPARE,
)
from aklr.plugins.sglang.layers.dsa_indexer.reference import HEAD_DIM, PAGE_SIZE, ROPE_DIM

__all__ = [
    "dsa_indexer_key_prepare",
    "dsa_indexer_nope_tail",
    "dsa_indexer_prepare",
    "dsa_indexer_prepare_fp8",
    "dsa_kpool_indexer_prepare",
]

# Indexer's quantization, as deepseek_v2 builds it: one scale per 128 values, rounded up to a
# power of two
_QUANT_BLOCK = 128
_SCALE_FMT = "ue8m0"


@api(DSA_INDEXER_PREPARE)
def dsa_indexer_prepare(
    x,
    q_lora,
    wq_b,
    wk,
    weights_proj,
    k_norm_weight,
    k_norm_bias,
    cos_cache,
    sin_cache,
    positions,
    out_cache_loc,
    index_k_cache,
    k_norm_eps=1e-6,
    q_fp8=None,
    head_weights=None,
): ...


@api(DSA_INDEXER_PREPARE_FP8)
def dsa_indexer_prepare_fp8(
    x,
    q_lora,
    wq_b,
    wk,
    weights_proj,
    k_norm_weight,
    k_norm_bias,
    cos_cache,
    sin_cache,
    positions,
    out_cache_loc,
    index_k_cache,
    wq_b_scale,
    wk_scale,
    k_norm_eps=1e-6,
    q_fp8=None,
    head_weights=None,
): ...


@api(DSA_INDEXER_KEY_PREPARE)
def dsa_indexer_key_prepare(
    x,
    wk,
    k_norm_weight,
    k_norm_bias,
    cos_cache,
    sin_cache,
    positions,
    out_cache_loc,
    index_k_cache,
    k_norm_eps=1e-6,
    no_values=None,
): ...


@api(DSA_INDEXER_NOPE_TAIL)
def dsa_indexer_nope_tail(
    key_gate,
    query,
    k_norm_weight,
    k_norm_bias,
    out_cache_loc,
    index_k_cache,
    rank=0,
    cp_world_size=8,
    k_norm_eps=1e-6,
    q_fp8=None,
    head_weights=None,
): ...


@api(DSA_KPOOL_INDEXER_PREPARE)
def dsa_kpool_indexer_prepare(
    x,
    q_lora,
    wq_b,
    wk,
    compress_gate,
    weights_proj,
    k_norm_weight,
    k_norm_bias,
    k_norm_eps=1e-6,
    q_fp8=None,
    head_weights=None,
    index_key=None,
    gate_score=None,
): ...


@sglang_route("sglang.srt.layers.attention.dsa.dsa_indexer.Indexer.forward_cuda", versions=("1.0.0",))
def _forward_cuda(
    self, x, q_lora, positions, forward_batch, layer_id, return_indices=True, use_cuda_graph=True
):
    """forward_cuda's standard path with its preparation (_get_q_k_bf16, act_quant,
    _store_index_k_cache, _get_logits_head_gate) as the op (dsa_indexer_prepare_fp8 with
    block-fp8 wq_b and wk), then sglang's scores and top-k. sglang keeps every other branch: the
    key-only one (routed on _forward_cuda_k_only), its gfx950 fused decode, the graph split ops,
    the fused writers, dual streams and CP; and the index keys and head gates it prepares other
    than the op (sglang 1.0.0's _keys_elsewhere, a bf16 head gate)."""
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner import get_is_capture_mode

    hidden = _hidden_bf16(x)
    mode = forward_batch.forward_mode
    if (
        hidden is None
        or not isinstance(q_lora, torch.Tensor)
        or _keys_elsewhere(self, indexer)
        # the model's index_bf16_head_gate: the head gate projected in bf16, the op's in fp32
        or self.bf16_head_gate
        or _module_falls_back(self, ("wq_b", "wk", "weights_proj"))
        or _batch_falls_back(indexer, forward_batch)
        or indexer.is_graph_dsa_split_op_surface(forward_batch)
        or self.dsa_enable_prefill_cp
        # the key-only branch, whose route is _forward_cuda_k_only's
        or self._should_skip_logits_computation(forward_batch)
        or _gfx950_fused_decode_may_serve(self, mode, hidden)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    enable_dual_stream = (
        self.alt_stream is not None
        and get_is_capture_mode()
        and 0 < q_lora.shape[0] <= indexer.DUAL_STREAM_TOKEN_THRESHOLD
    )
    if enable_dual_stream:
        return FallbackReason.OUT_OF_CONTRACT
    metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
    pool, index_k_cache = _index_k_cache(layer_id)
    if metadata is None or index_k_cache is None:
        return FallbackReason.OUT_OF_CONTRACT
    linears = _linears(self)
    if linears is None:
        return FallbackReason.OUT_OF_CONTRACT
    op, scales = linears
    arguments = (
        _key_arguments(self, hidden, positions, forward_batch, index_k_cache)
        | scales
        | {
            "q_lora": q_lora,
            "wq_b": self.wq_b.weight,
            "weights_proj": self.weights_proj.weight,
        }
    )
    reason = op.fallback_reason(**arguments)
    if reason is not None:
        return reason
    _invalidate(pool, layer_id)
    result = op(**arguments)
    if isinstance(result, FallbackReason):
        return result
    q_fp8, head_weights = result
    # [tokens, heads, 1], as _get_logits_head_gate returns them
    weights = head_weights.unsqueeze(-1)
    if forward_batch.seq_lens.numel() == 0:
        topk_result = torch.full(
            (hidden.shape[0], self.index_topk), -1, dtype=torch.int, device=hidden.device
        )
    elif mode.is_decode_or_idle() or mode.is_target_verify() or mode.is_draft_extend_v2():
        topk_result = self._get_topk_paged(forward_batch, layer_id, q_fp8, weights, metadata)
    else:
        topk_result = self._get_topk_ragged(False, forward_batch, layer_id, q_fp8, weights, metadata)
    topk_result = indexer._broadcast_indexer_topk_from_rank0(topk_result)
    return indexer.maybe_capture_indexer_topk(layer_id, topk_result)


@sglang_route(
    "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._forward_cuda_k_only",
    versions=("1.0.0",),
)
def _forward_cuda_k_only(
    self,
    x,
    positions,
    forward_batch,
    layer_id,
    act_quant,
    metadata,
    return_indices=True,
    *,
    num_tokens=None,
    topk_result=None,
):
    """_forward_cuda_k_only's standard branch with its keys (_get_k_bf16,
    _store_index_k_cache) as the op, then sglang's select-all top-k on zero logits. The graph
    split ops' calls (num_tokens), the fused writers' branches and the keys sglang 1.0.0 prepares or
    stores other than the op (_keys_elsewhere) stay on sglang."""
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer

    hidden = _hidden_bf16(x)
    mode = forward_batch.forward_mode
    if (
        num_tokens is not None
        or hidden is None
        or not (mode.is_extend_without_speculative() or mode.is_decode_or_idle())
        or _keys_elsewhere(self, indexer)
        or _module_falls_back(self, ("wk",))
        or _batch_falls_back(indexer, forward_batch)
        # sglang would make it contiguous on the batch itself
        or not forward_batch.out_cache_loc.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    pool, index_k_cache = _index_k_cache(layer_id)
    if index_k_cache is None:
        return FallbackReason.OUT_OF_CONTRACT
    arguments = _key_arguments(self, hidden, positions, forward_batch, index_k_cache)
    reason = dsa_indexer_key_prepare.fallback_reason(**arguments)
    if reason is not None:
        return reason
    _invalidate(pool, layer_id)
    result = dsa_indexer_key_prepare(**arguments)
    if isinstance(result, FallbackReason):
        return result
    if not return_indices:
        return None
    # the select-all top-k: with every length within index_topk, zero logits pick each slot
    seq_lens_expanded = metadata.get_seqlens_expanded()
    dummy_logits = torch.zeros(
        seq_lens_expanded.shape[0], self.index_topk, dtype=torch.float32, device=hidden.device
    )
    raw_topk_result = metadata.topk_transform(dummy_logits, self.index_topk)
    if topk_result is not None:
        topk_result[: raw_topk_result.shape[0]] = raw_topk_result
        return None
    return raw_topk_result


def _keys_elsewhere(module, indexer) -> bool:
    """Whether sglang 1.0.0 prepares or stores the layer's index keys other than the ops: not
    Hadamard-rotated (the model's index_apply_hadamard off), MXFP4 (--enable-dsa-fp4-indexer), or
    each DCP rank's shard of them (index-K sharded over the DCP ranks)."""
    return not module.apply_hadamard or module.fp4_index_k or indexer.dsa_shards_index_k()


# a layer's front launch that did the prologue's work hands its results to the indexer's next call
_HANDED_NOPE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def hand_nope_result(indexer, q_fp8, head_weights) -> None:
    """The quantized query heads [tokens, heads, 128] and head weights [tokens, heads] of a launch that also stored
    this call's keys in the index-K cache: the indexer's next NoPE prologue returns them and computes nothing."""
    _HANDED_NOPE[indexer] = (q_fp8, head_weights.unsqueeze(-1))


def take_nope_result(indexer):
    """The handed (q_fp8, head_weights [tokens, heads, 1]) of ``indexer``, once; None where nothing is handed."""
    return _HANDED_NOPE.pop(indexer, None) if _HANDED_NOPE else None


def index_k_pages(layer_id):
    """(the layer's index-K pages as the NoPE tail writes them, what to call before storing into them), or
    (None, None) where sglang would store elsewhere."""
    pool, index_k_cache = _index_k_cache(layer_id)
    if index_k_cache is None:
        return None, None
    return index_k_cache, lambda: _invalidate(pool, layer_id)


def nope_prologue_takes(indexer, x, forward_batch) -> str | None:
    """Why ``indexer``'s call in this step would not reach its NoPE prologue with a handed result; else None. Reads
    the step's state alone, which every rank reads alike."""
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer_module
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

    prologue = indexer.rocm_nope_prologue
    # forward_cuda's own flag (use_cuda_graph is True on the layers' calls)
    in_graph = indexer_module._is_in_piecewise_or_breakable_cuda_graph()
    if prologue is None or not prologue.applies(x, forward_batch, in_graph, False):
        return "the NoPE prologue does not apply"
    if prologue.mono_k_norm and dsa_indexer_hip.fuse_index_k_norm(indexer, forward_batch):
        return "the key's norm is fused into its store"
    if indexer.__dict__.get("_mono_pre") is not None or indexer.fp4_index_k:
        return "a monokernel hand-over or an FP4 index-K cache"
    if _batch_falls_back(indexer_module, forward_batch):
        return "a batch the indexer serves another way"
    return None


def _hidden_bf16(x):
    """The bf16 hidden states _get_q_k_bf16 and _get_k_bf16 project: x, or the third of
    fused_rms_fp8_group_quant's (fp8, scale, bf16); None for anything else."""
    import torch

    if isinstance(x, tuple):
        x = x[2] if len(x) == 3 else None
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        return None
    return x


def _linears(module):
    """(the op, wq_b's and wk's scales) for the layer's projections: dsa_indexer_prepare_fp8 and
    their weight_scale_inv for block-fp8 wq_b and wk beside an unquantized bf16 weights_proj
    (None beside another), else dsa_indexer_prepare and none, whose contract takes bf16."""
    if _block_fp8(module.wq_b) and _block_fp8(module.wk):
        if not _unquantized_bf16(module.weights_proj):
            return None
        scales = {"wq_b_scale": module.wq_b.weight_scale_inv, "wk_scale": module.wk.weight_scale_inv}
        return dsa_indexer_prepare_fp8, scales
    return dsa_indexer_prepare, {}


def _unquantized_bf16(layer) -> bool:
    """Whether a linear is unquantized, bf16 and unbiased: what replicated_linear replays."""
    import torch

    return _unquantized(layer, torch.bfloat16)


def _block_fp8(layer) -> bool:
    """Whether a linear is block-fp8 through aiter_w8a8_block_fp8_linear (128 x 128
    weight_scale_inv; no Marlin, mxfp8, e8m0 or row-wise copy) and unbiased."""
    import torch
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = getattr(layer, "quant_method", None)
    scale = getattr(layer, "weight_scale_inv", None)
    return (
        type(method) is Fp8LinearMethod
        and method.block_quant
        and list(method.weight_block_size) == [128, 128]
        and not method.use_marlin
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and method.w8a8_block_fp8_linear is fp8_utils.aiter_w8a8_block_fp8_linear
        and layer.weight.dtype == torch.float8_e4m3fn
        and getattr(layer.weight, "_ptpc_weight", None) is None
        and getattr(layer.weight, "_mxscale_w_scale", None) is None
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and getattr(layer, "bias", None) is None
    )


def _module_falls_back(module, linears) -> bool:
    """Whether the layer prepares its index keys other than the op: keys not Hadamard-rotated
    (a fused writer), an RMSNorm k_norm, NeoX RoPE or rotary tables the op cannot read, another
    quantization, or a LoRA adapter on one of ``linears``."""
    import torch
    from sglang.srt.layers.layernorm import LayerNorm

    rotary = module.rotary_emb
    tables = [getattr(rotary, name, None) for name in ("cos_cache", "sin_cache")]
    k_norm = module.k_norm
    return (
        module.use_dsa_indexer_fusion
        or module.use_aiter_fused_fp8_writer
        or not isinstance(k_norm, LayerNorm)
        or not (k_norm.elementwise_affine and k_norm.use_bias)
        or module.is_neox_style
        or (module.head_dim, module.rope_head_dim) != (HEAD_DIM, ROPE_DIM)
        or (module.block_size, module.scale_fmt) != (_QUANT_BLOCK, _SCALE_FMT)
        or not all(
            isinstance(t, torch.Tensor)
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.device == k_norm.weight.device
            and t.shape[-1] == ROPE_DIM // 2
            for t in tables
        )
        or any(getattr(getattr(module, name, None), "set_lora", False) for name in linears)
    )


def _batch_falls_back(indexer, forward_batch) -> bool:
    """Whether the call is one the op's branch does not reach in sglang: inside a piecewise or
    breakable CUDA graph (sglang's split ops), or with context parallelism (CP gathers the
    keys); and whether sglang stores the keys elsewhere than aiter's preshuffled fp8 pages."""
    return (
        indexer._is_in_piecewise_or_breakable_cuda_graph()
        or forward_batch.attn_cp_metadata is not None
        or indexer.is_cp_active(forward_batch)
        or not (indexer._use_aiter and indexer._use_aiter_preshuffle)
        or indexer._is_fp8_fnuz
    )


def _gfx950_fused_decode_may_serve(module, mode, hidden) -> bool:
    """Whether sglang's gfx950 fused decode indexer (four kernels, logits and top-k included)
    may take the call: it is left to sglang, which falls through to its standard path when it
    declines."""
    if not module.use_gfx950_fused_indexer or not (mode.is_decode_or_idle() or mode.is_target_verify()):
        return False
    from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import MAX_ROWS

    return hidden.shape[0] <= MAX_ROWS


def _index_k_cache(layer_id):
    """(pool, the layer's index-K pages [pages, PAGE_SIZE, HEAD_DIM + 4] in fp8), as
    _store_index_k_cache views them; (pool, None) where sglang would store elsewhere (another
    page size, a layer-split pool that owns only some layers)."""
    import torch
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    if pool.index_page_size != PAGE_SIZE or hasattr(pool, "_is_layer_owned"):
        return pool, None
    buffer = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
    if not buffer.is_contiguous() or buffer.numel() % (PAGE_SIZE * (HEAD_DIM + 4)):
        return pool, None
    return pool, buffer.view(-1, PAGE_SIZE, HEAD_DIM + 4).view(torch.float8_e4m3fn)


def _invalidate(pool, layer_id) -> None:
    """As _store_index_k_cache does before its store."""
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)


def _key_arguments(module, hidden, positions, forward_batch, index_k_cache):
    """The key's arguments of both ops: the layer's wk, k_norm and rotary tables, the batch's
    positions and slots (aiter stores the first of them, one a key row)."""
    rotary = module.rotary_emb
    out_cache_loc = forward_batch.out_cache_loc
    if out_cache_loc.shape[0] > hidden.shape[0]:
        out_cache_loc = out_cache_loc[: hidden.shape[0]]
    return {
        "x": hidden,
        "wk": module.wk.weight,
        "k_norm_weight": module.k_norm.weight,
        "k_norm_bias": module.k_norm.bias,
        "cos_cache": rotary.cos_cache.view(-1, ROPE_DIM // 2),
        "sin_cache": rotary.sin_cache.view(-1, ROPE_DIM // 2),
        "positions": positions,
        "out_cache_loc": out_cache_loc,
        "index_k_cache": index_k_cache,
        "k_norm_eps": module.k_norm.variance_epsilon,
    }


@sglang_route(
    "sglang.srt.layers.attention.dsa.indexer_prologue_hip.RocmNoPEPrologue.forward", versions=("1.0.0",)
)
def _nope_prologue_forward(self, indexer, x, q_lora, forward_batch, layer_id, act_quant):
    """RocmNoPEPrologue.forward (Kimi-K3.1's NoPE indexer in decode and target verify) with what follows its
    GEMMs as the op: sglang's merged [wk | weights_proj] GEMM and wq_b, then k_norm, the index-K store at this
    rank's slots and the query heads' quantization and head gate in one call. sglang keeps the monokernel's
    hand-over, an unmerged wk, the store that applies k_norm itself (the monokernel's, fuse_index_k_norm), the FP4
    index-K format and any other store."""
    if (handed := take_nope_result(indexer)) is not None:
        return handed
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer_module
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip
    from sglang.srt.layers.layernorm import LayerNorm

    hidden = _hidden_bf16(x)
    k_norm = indexer.k_norm
    if (
        hidden is None
        or not isinstance(q_lora, torch.Tensor)
        or (self.mono_k_norm and dsa_indexer_hip.fuse_index_k_norm(indexer, forward_batch))
        or indexer.__dict__.get("_mono_pre") is not None
        or self.k_gate_weight is None
        or indexer.fp4_index_k
        or not isinstance(k_norm, LayerNorm)
        or not (k_norm.elementwise_affine and k_norm.use_bias)
        or indexer.head_dim != HEAD_DIM
        or (indexer.block_size, indexer.scale_fmt) != (_QUANT_BLOCK, _SCALE_FMT)
        or indexer.softmax_scale != HEAD_DIM**-0.5
        or _batch_falls_back(indexer_module, forward_batch)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    pool, index_k_cache = _index_k_cache(layer_id)
    if index_k_cache is None:
        return FallbackReason.OUT_OF_CONTRACT
    n_tokens, n_heads = hidden.shape[0], indexer.n_heads
    cp_world_size, rank = indexer_module._index_k_dcp()
    out_cache_loc = forward_batch.out_cache_loc[:n_tokens]
    arguments = {
        "k_norm_weight": k_norm.weight,
        "k_norm_bias": k_norm.bias,
        "out_cache_loc": out_cache_loc,
        "index_k_cache": index_k_cache,
        "rank": rank,
        "cp_world_size": cp_world_size,
        "k_norm_eps": k_norm.variance_epsilon,
    }
    # asked before the GEMMs, so that a call AKLR does not serve runs them only once, on sglang
    reason = dsa_indexer_nope_tail.fallback_reason(
        key_gate=hidden.new_empty((n_tokens, HEAD_DIM + n_heads)),
        query=hidden.new_empty((n_tokens, n_heads, HEAD_DIM)),
        **arguments,
    )
    if reason is not None:
        return reason
    from types import SimpleNamespace

    # sglang's merged GEMM: wk's unquantized route on the [wk | weights_proj] weight
    key_gate = indexer.wk.quant_method.apply(SimpleNamespace(weight=self.k_gate_weight), hidden)
    query = indexer.wq_b(q_lora)[0].view(-1, n_heads, HEAD_DIM)
    _invalidate(pool, layer_id)
    result = dsa_indexer_nope_tail(key_gate=key_gate, query=query, **arguments)
    if isinstance(result, FallbackReason):
        return result
    q_fp8, head_weights = result
    # [tokens, heads, 1], as indexer_q_quant_head_gate returns them
    return q_fp8, head_weights.unsqueeze(-1)


@sglang_route(
    "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool._forward_cuda_target_verify",
    versions=("1.0.0",),
)
def _kpool_forward_cuda_target_verify(
    self,
    x,
    q_lora,
    positions,
    forward_batch,
    layer_id,
    act_quant,
    metadata,
    enable_dual_stream,
    return_indices=True,
):
    """_forward_cuda_target_verify (a target verify's and a draft extend's rows) with its
    preparation (_get_q_k_bf16, _compute_gate_score_if_missing, act_quant,
    _get_logits_head_gate) as the op, then sglang's tail write on the op's key and gate score and
    its scores and top-k on the op's query and head weights. sglang keeps the dual-stream
    capture, a call for the keys alone, an indexer with RoPE, and projections, a k_norm or a
    quantization other than the op's."""
    import torch

    hidden = _hidden_bf16(x)
    if (
        hidden is None
        or not isinstance(q_lora, torch.Tensor)
        or q_lora.dtype != torch.bfloat16
        or enable_dual_stream
        or not return_indices
        or _kpool_module_falls_back(self)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    plan = metadata.attn_metadata.kpool_write_plan
    weights_proj = _bf16_values(self.weights_proj.weight)
    if plan is None or weights_proj is None:
        return FallbackReason.OUT_OF_CONTRACT
    arguments = {
        "x": hidden,
        "q_lora": q_lora,
        "wq_b": self.wq_b.weight,
        "wk": self.wk.weight,
        "compress_gate": self.index_kpool_compress_gate,
        "weights_proj": weights_proj,
        "k_norm_weight": self.k_norm.weight,
        "k_norm_bias": self.k_norm.bias,
        "k_norm_eps": self.k_norm.variance_epsilon,
    }
    reason = dsa_kpool_indexer_prepare.fallback_reason(**arguments)
    if reason is not None:
        return reason
    result = dsa_kpool_indexer_prepare(**arguments)
    if isinstance(result, FallbackReason):
        return result
    q_fp8, head_weights, index_key, gate_score = result
    from sglang.srt.layers.attention.dsa.kpool_fp8_index import kpool_write_tail_and_maybe_compress
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    tail_k, tail_score = pool.get_compress_tail_buffers(layer_id)
    # the write plan's rows alone, as sglang writes: the rows after them are the graph's padding
    written = plan.req.shape[0] * plan.num_draft_tokens
    kpool_write_tail_and_maybe_compress(
        pool=pool,
        buf=pool.get_index_k_with_scale_buffer(layer_id=layer_id),
        key=index_key[:written],
        score=gate_score[:written],
        tail_k=tail_k,
        tail_score=tail_score,
        ape=self.index_kpool_compress_ape,
        req_pool_indices=plan.req,
        write_start=plan.write_start,
        tail_logical_start=plan.tail_logical_start,
        write_loc=plan.write_loc,
        out_cache_loc=forward_batch.out_cache_loc[:written],
        num_draft_tokens=plan.num_draft_tokens,
        round_scale=self.scale_fmt is not None,
        effective_n_per_batch=plan.effective_n_per_batch,
    )
    # [tokens, heads, 1], as _get_logits_head_gate returns them
    return self._get_topk_paged(forward_batch, layer_id, q_fp8, head_weights.unsqueeze(-1), metadata)


def _kpool_module_falls_back(module) -> bool:
    """Whether the K-pool layer prepares its query and keys other than the op: RoPE in the
    indexer, an RMSNorm or unbiased k_norm, another head width or quantization, fnuz fp8,
    quantized or biased wq_b or wk, a weights_proj or a compress gate of another dtype, or a
    LoRA adapter on a projection."""
    import torch
    from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
    from sglang.srt.layers.layernorm import LayerNorm

    k_norm = module.k_norm
    gate = module.index_kpool_compress_gate
    return (
        (not module.skip_rope and module.rope_head_dim > 0)
        or not isinstance(k_norm, LayerNorm)
        or not (k_norm.elementwise_affine and k_norm.use_bias)
        or k_norm.weight.dtype != torch.float32
        or module.head_dim != HEAD_DIM
        or (module.block_size, module.scale_fmt) != (_QUANT_BLOCK, _SCALE_FMT)
        or is_fp8_fnuz()
        or not (_unquantized_bf16(module.wq_b) and _unquantized_bf16(module.wk))
        or not _unquantized(module.weights_proj, torch.float32)
        or gate.dtype != torch.bfloat16
        or any(getattr(getattr(module, name), "set_lora", False) for name in ("wq_b", "wk", "weights_proj"))
    )


def _unquantized(layer, dtype) -> bool:
    """Whether a linear is unquantized, of ``dtype`` and unbiased."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod
        and layer.weight.dtype == dtype
        and getattr(layer, "bias", None) is None
    )


def _bf16_values(weight):
    """A float32 weight's values in bf16, made once per tensor; None where a value is not a bf16
    value, or inside a graph capture that would have to make them (the check reads the device)."""
    import torch

    held = getattr(weight, "_aklr_bf16_values", None)
    if held is None:
        if weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        values = weight.detach().to(torch.bfloat16)
        held = values if torch.equal(values.float(), weight.detach()) else False
        weight._aklr_bf16_values = held
    return None if held is False else held
