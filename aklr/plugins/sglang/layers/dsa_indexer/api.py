# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend.api import kv_store_done
from aklr.plugins.sglang.layers.dsa_indexer.contract import (
    DSA_INDEXER_KEY_PREPARE,
    DSA_INDEXER_NOPE_TAIL,
    DSA_INDEXER_NOPE_TAIL_KV_STORE,
    DSA_INDEXER_PREPARE,
    DSA_INDEXER_PREPARE_FP8,
)
from aklr.plugins.sglang.layers.dsa_indexer.reference import HEAD_DIM, PAGE_SIZE, ROPE_DIM

__all__ = [
    "dsa_indexer_key_prepare",
    "dsa_indexer_nope_tail",
    "dsa_indexer_nope_tail_kv_store",
    "dsa_indexer_prepare",
    "dsa_indexer_prepare_fp8",
    "hand_kv_write",
    "take_kv_write",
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


def hand_kv_write(indexer, kv_write) -> None:
    """Offer ``indexer``'s NoPE prologue route the layer's MLA KV write its prepare resolved
    (dsa_backend's kv_store_operands), or withdraw it (None): kept on the indexer until that route
    takes it (``take_kv_write``)."""
    indexer._aklr_kv_write = kv_write


def take_kv_write(indexer):
    """The MLA KV write offered to ``indexer``'s NoPE prologue route (``hand_kv_write``), or None;
    taken, it is offered no more."""
    kv_write, indexer._aklr_kv_write = getattr(indexer, "_aklr_kv_write", None), None
    return kv_write


@api(DSA_INDEXER_NOPE_TAIL_KV_STORE)
def dsa_indexer_nope_tail_kv_store(
    key_gate,
    query,
    k_norm_weight,
    k_norm_bias,
    out_cache_loc,
    index_k_cache,
    k_nope,
    k_rope,
    kv_buffer,
    rank=0,
    cp_world_size=8,
    storage="row_major",
    k_norm_eps=1e-6,
    q_fp8=None,
    head_weights=None,
): ...


@sglang_route("sglang.srt.layers.attention.dsa.dsa_indexer.Indexer.forward_cuda", versions=("0.5.23",))
def _forward_cuda(
    self, x, q_lora, positions, forward_batch, layer_id, return_indices=True, use_cuda_graph=True
):
    """forward_cuda's standard path with its preparation (_get_q_k_bf16, act_quant,
    _store_index_k_cache, _get_logits_head_gate) as the op (dsa_indexer_prepare_fp8 with
    block-fp8 wq_b and wk), then sglang's scores and top-k. sglang keeps every other branch: the
    key-only one (routed on _forward_cuda_k_only), its gfx950 fused decode, the graph split ops,
    the fused writers, dual streams and CP."""
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner import get_is_capture_mode

    hidden = _hidden_bf16(x)
    mode = forward_batch.forward_mode
    if (
        hidden is None
        or not isinstance(q_lora, torch.Tensor)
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
    versions=("0.5.22", "0.5.23"),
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
    split ops' calls (num_tokens) and the fused writers' branches stay on sglang."""
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer

    hidden = _hidden_bf16(x)
    mode = forward_batch.forward_mode
    if (
        num_tokens is not None
        or hidden is None
        or not (mode.is_extend_without_speculative() or mode.is_decode_or_idle())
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
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod
        and layer.weight.dtype == torch.bfloat16
        and getattr(layer, "bias", None) is None
    )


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
    "sglang.srt.layers.attention.dsa.indexer_prologue_hip.RocmNoPEPrologue.forward",
    versions=("0.5.24.dev809",),
)
def _nope_prologue_forward(self, indexer, x, q_lora, forward_batch, layer_id, act_quant, fuse_k_norm=False):
    """RocmNoPEPrologue.forward (Kimi-K3.1's NoPE indexer in decode and target verify) with what follows its
    GEMMs as the op: sglang's merged [wk | weights_proj] GEMM and wq_b, then k_norm, the index-K store at this
    rank's slots and the query heads' quantization and head gate in one call, with the layer's MLA KV write where
    its prepare resolved one (dsa_indexer_nope_tail_kv_store; the pool's route then skips that write). The merged
    GEMM is not run where the layer's latent call made that projection of this input in its own launch
    (kimi_k3_mla_latent_gate_index). sglang keeps the monokernel's hand-over, an unmerged wk, the fused k_norm
    store, the FP4 index-K format and any other store."""
    import torch
    from sglang.srt.layers.attention.dsa import dsa_indexer as indexer_module
    from sglang.srt.layers.layernorm import LayerNorm

    hidden = _hidden_bf16(x)
    k_norm = indexer.k_norm
    # the layer's latent call's projection of this input (kimi_k3_mla_latent_gate_index), where it made one
    kept, indexer._aklr_key_gate = getattr(indexer, "_aklr_key_gate", None), None
    # the layer's MLA KV write its prepare resolved (dsa_backend's kv_store_operands), where it offers one
    kv_write = take_kv_write(indexer)
    if (
        hidden is None
        or not isinstance(q_lora, torch.Tensor)
        or fuse_k_norm
        or indexer.__dict__.get("_mono_pre") is not None
        or self.k_gate_weight is None
        or indexer.fp4_index_k
        or not isinstance(k_norm, LayerNorm)
        or not (k_norm.elementwise_affine and k_norm.use_bias)
        # Kimi-K3.1 holds k_norm in float32 (index_k_norm_fp32)
        or k_norm.weight.dtype != torch.float32
        or k_norm.bias.dtype != torch.float32
        or indexer.head_dim != HEAD_DIM
        or (indexer.block_size, indexer.scale_fmt) != (_QUANT_BLOCK, _SCALE_FMT)
        or indexer.softmax_scale != HEAD_DIM**-0.5
        or _batch_falls_back(indexer_module, forward_batch)
        or not forward_batch.out_cache_loc.is_contiguous()
        or forward_batch.out_cache_loc.dtype != torch.int64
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
    # the layer's MLA KV write goes into the same launch where it shards the same slots the same way
    kv = kv_write[0] if kv_write is not None else None
    if kv is not None and not (
        (kv["cp_world_size"], kv["rank"]) == (cp_world_size, rank)
        and kv["loc"].data_ptr() == out_cache_loc.data_ptr()
        and kv["loc"].shape == out_cache_loc.shape
    ):
        kv = None
    # asked before the GEMMs, so that a call AKLR does not serve runs them only once, on sglang; of the op that
    # will run (a capture finds warmed only the ops its warm-up calls ran)
    placeholders = {
        "key_gate": hidden.new_empty((n_tokens, HEAD_DIM + n_heads)),
        "query": hidden.new_empty((n_tokens, n_heads, HEAD_DIM)),
    }
    stores = {} if kv is None else {n: kv[n] for n in ("k_nope", "k_rope", "kv_buffer", "storage")}
    reason = (
        None
        if kv is None
        else dsa_indexer_nope_tail_kv_store.fallback_reason(**placeholders, **stores, **arguments)
    )
    if kv is None or reason is not None:
        kv = None
        reason = dsa_indexer_nope_tail.fallback_reason(**placeholders, **arguments)
    if reason is not None:
        return reason
    from types import SimpleNamespace

    if kept is not None and kept[0] is hidden and kept[1].shape == (n_tokens, HEAD_DIM + n_heads):
        key_gate = kept[1]
    else:
        # sglang's merged GEMM: wk's unquantized route on the [wk | weights_proj] weight
        key_gate = indexer.wk.quant_method.apply(SimpleNamespace(weight=self.k_gate_weight), hidden)
    query = indexer.wq_b(q_lora)[0].view(-1, n_heads, HEAD_DIM)
    _invalidate(pool, layer_id)
    result = FallbackReason.OUT_OF_CONTRACT
    if kv is not None:
        result = dsa_indexer_nope_tail_kv_store(key_gate=key_gate, query=query, **stores, **arguments)
        if not isinstance(result, FallbackReason):
            kv_store_done(kv_write)
    if isinstance(result, FallbackReason):
        result = dsa_indexer_nope_tail(key_gate=key_gate, query=query, **arguments)
    if isinstance(result, FallbackReason):
        raise RuntimeError(f"dsa_indexer_nope_tail declined after its GEMMs: {result}")
    q_fp8, head_weights = result
    # [tokens, heads, 1], as indexer_q_quant_head_gate returns them
    return q_fp8, head_weights.unsqueeze(-1)
