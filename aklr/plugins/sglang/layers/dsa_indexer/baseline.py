# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on HIP (SGLANG_USE_AITER=1, aiter's preshuffled index-K pages) for
the indexer's preparation in Indexer.forward_cuda's standard path (_get_q_k_bf16, act_quant,
_store_index_k_cache, _get_logits_head_gate) and in _forward_cuda_k_only (_get_k_bf16,
_store_index_k_cache), call for call; with block-fp8 wq_b and wk, their linears are
Fp8LinearMethod's aiter_w8a8_block_fp8_linear. And for the K-pool indexer's preparation in
IndexerKPool._forward_cuda_target_verify without dual streams (_get_q_k_bf16 with no RoPE,
_compute_gate_score_if_missing, act_quant, _get_logits_head_gate)."""

import functools
from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.layers.dsa_indexer.reference import HEAD_DIM, PAGE_SIZE, ROPE_DIM

__all__ = [
    "DsaIndexerKeyPrepareBaseline",
    "DsaIndexerNopeTailBaseline",
    "DsaIndexerPrepareBaseline",
    "DsaIndexerPrepareFp8Baseline",
    "DsaKpoolIndexerPrepareBaseline",
    "replicated_linear",
]

# Indexer's quantization: block_size and scale_fmt as deepseek_v2 builds it
_QUANT_BLOCK = 128
_SCALE_FMT = "ue8m0"


def _check_aiter_path():
    """Raise unless sglang takes the aiter path the baseline replays, chosen at import."""
    from sglang.srt.layers.quantization import unquant

    if not unquant._use_aiter:
        raise RuntimeError("sglang's aiter path is off: SGLANG_USE_AITER=1 on HIP")


def replicated_linear(x, weight):
    """ReplicatedLinear's UnquantizedLinearMethod.apply on aiter: aiter's triton gemm_a16w16
    for the decode shapes _prefer_triton_a16w16 takes, else tgemm.mm."""
    from sglang.srt.layers.quantization import unquant

    if unquant._is_gfx95 and unquant._prefer_triton_a16w16(x, weight):
        return unquant._aiter_triton_a16w16(x, weight, None, dtype=x.dtype)
    return unquant.tgemm.mm(x, weight, None, otype=x.dtype)


def _as_loaded(weight):
    """A block-fp8 weight as Fp8LinearMethod holds it after loading: on gfx950 with aiter's
    preshuffled GEMM, a row-major weight of a shape not tuned for its triton GEMM is shuffled
    into 16 x 16 tiles, once per tensor."""
    from sglang.srt.layers.quantization import fp8_utils

    if getattr(weight, "is_shuffled", False) or not fp8_utils._use_aiter_bpreshuffle_gfx95:
        return weight
    if fp8_utils.use_aiter_triton_gemm_w8a8_tuned_gfx950(*weight.shape):
        return weight
    shuffled = getattr(weight, "_aklr_preshuffled", None)
    if shuffled is None:
        from aiter.ops.shuffle import shuffle_weight

        shuffled = shuffle_weight(weight, (16, 16))
        weight._aklr_preshuffled = shuffled
    return shuffled


def _linear(x, weight, weight_scale):
    """wq_b or wk as ReplicatedLinear applies it: Fp8LinearMethod's aiter_w8a8_block_fp8_linear
    (aiter's per-1x128 quantization, then its block-scale GEMM) on block-fp8 weights as loaded,
    else replicated_linear."""
    if weight_scale is None:
        return replicated_linear(x, weight)
    from sglang.srt.layers.quantization import fp8_utils

    return fp8_utils.aiter_w8a8_block_fp8_linear(x, _as_loaded(weight), [128, 128], weight_scale)


def _layer_norm(x, weight, bias, eps):
    """k_norm, sglang's LayerNorm.forward_hip: aiter's layernorm2d_fwd when the dtypes agree."""
    from sglang.srt.layers import layernorm

    if (
        layernorm._has_aiter_layer_norm
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == weight.dtype
    ):
        return layernorm.layer_norm(x, weight, bias, eps)
    return torch.nn.functional.layer_norm(x.to(weight.dtype), (x.shape[-1],), weight, bias, eps).to(x.dtype)


def _float32_layer_norm(x, weight, bias, eps):
    """k_norm with float32 parameters (Kimi-K3.1's index_k_norm_fp32), as sglang's Fp32LayerNormHip runs it: on
    gfx95 fla's gated-norm kernel without a gate, float32 math into x's dtype."""
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

    if dsa_indexer_hip._is_gfx95:
        return dsa_indexer_hip.rms_norm_gated(x=x, weight=weight, bias=bias, eps=eps, is_rms_norm=False)
    return _layer_norm(x, weight, bias, eps)


def _rope(positions, query, key, cos_cache, sin_cache):
    """The indexer's rotary_emb (aiter's RotaryEmbedding, interleaved) on views of query and
    key, in place: its forward_hip on the tables as aiter holds them, [rows, 1, 1, pairs]."""
    from aiter.rotary_embedding import RotaryEmbedding

    rotary = SimpleNamespace(
        cos_cache=cos_cache.view(cos_cache.shape[0], 1, 1, -1),
        sin_cache=sin_cache.view(sin_cache.shape[0], 1, 1, -1),
        is_neox_style=False,
        head_size=ROPE_DIM,
        rotary_dim=ROPE_DIM,
    )
    RotaryEmbedding.forward_hip(rotary, positions, query, key)


def _rotate_activation(x):
    """Indexer's Hadamard transform: dsa_indexer.rotate_activation."""
    from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

    return rotate_activation(x)


def _key(
    x, wk, k_norm_weight, k_norm_bias, k_norm_eps, positions, cos_cache, sin_cache, query=None, wk_scale=None
):
    """The bf16 key, and the query when given (_get_q_k_bf16), else with a dummy query's RoPE
    (_get_k_bf16): wk, k_norm, RoPE on both in place, the Hadamard transform on each."""
    key = _layer_norm(_linear(x, wk, wk_scale), k_norm_weight, k_norm_bias, k_norm_eps)
    k_rope = key[..., :ROPE_DIM]
    q_rope = torch.empty_like(k_rope) if query is None else query[..., :ROPE_DIM]
    _rope(positions, q_rope, k_rope, cos_cache, sin_cache)
    if query is not None:
        query = _rotate_activation(query)
    return _rotate_activation(key), query


def _store(key, index_k_cache, out_cache_loc):
    """_store_index_k_cache on aiter: indexer_k_quant_and_cache into the preshuffled pages."""
    from aiter.ops.cache import indexer_k_quant_and_cache

    assert index_k_cache.shape[1:] == (PAGE_SIZE, HEAD_DIM + 4)
    indexer_k_quant_and_cache(
        key, index_k_cache, out_cache_loc.contiguous(), _QUANT_BLOCK, _SCALE_FMT, preshuffle=True
    )


@functools.cache
def _head_gate():
    """_get_logits_head_gate after weights_proj, compiled as sglang compiles it (one fused
    kernel): weights * n_heads^-0.5, times each head's q_scale and softmax_scale."""

    @torch.compile(dynamic=True)
    def head_gate(weights, q_scale, n_heads_scale, softmax_scale):
        weights = weights * n_heads_scale
        return weights.unsqueeze(-1) * q_scale * softmax_scale

    return head_gate


class DsaIndexerPrepareBaseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """forward_cuda's standard path up to the scores: (q_fp8, head_weights), the keys stored;
        act_quant is sglang's tilelang kernel on HIP."""
        return _prepare(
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
            k_norm_eps,
        )


def _prepare(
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
    k_norm_eps,
    wq_b_scale=None,
    wk_scale=None,
):
    """forward_cuda's standard path up to the scores, on bf16 or block-fp8 wq_b and wk."""
    from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant

    _check_aiter_path()
    n_heads = weights_proj.shape[0]
    query = _linear(q_lora, wq_b, wq_b_scale).view(-1, n_heads, HEAD_DIM)
    key, query = _key(
        x, wk, k_norm_weight, k_norm_bias, k_norm_eps, positions, cos_cache, sin_cache, query, wk_scale
    )
    quantized, q_scale = act_quant(query, _QUANT_BLOCK, _SCALE_FMT)
    _store(key, index_k_cache, out_cache_loc)
    weights = _head_gate()(replicated_linear(x, weights_proj), q_scale, n_heads**-0.5, HEAD_DIM**-0.5)
    return {"q_fp8": quantized, "head_weights": weights.squeeze(-1)}


class DsaIndexerPrepareFp8Baseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """forward_cuda's standard path up to the scores on the fp8 checkpoints: wq_b and wk
        through aiter_w8a8_block_fp8_linear, the rest as DsaIndexerPrepareBaseline."""
        return _prepare(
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
            k_norm_eps,
            wq_b_scale,
            wk_scale,
        )


class DsaIndexerKeyPrepareBaseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """_forward_cuda_k_only's standard branch: the keys stored, and no values."""
        _check_aiter_path()
        key, _ = _key(x, wk, k_norm_weight, k_norm_bias, k_norm_eps, positions, cos_cache, sin_cache)
        _store(key, index_k_cache, out_cache_loc)
        return {
            "no_values": torch.empty(0, dtype=torch.float32, device=x.device)
            if no_values is None
            else no_values
        }


class DsaIndexerNopeTailBaseline(OpBaseline):
    # the last out_cache_loc (held, so neither its id nor its memory is another tensor's), its version and
    # (cp_world_size, rank), and this rank's slots for it
    _slots_of: tuple = (None, -1, None, None)

    def _local_slots(self, dsa_indexer_hip, out_cache_loc, cp_world_size, rank):
        """dcp_local_store_loc's slots as a forward takes them: its first MLA layer computes them
        (_localize_store_loc, six elementwise kernels) and the other layers reuse them
        (dsa_indexer_hip._PerForwardMemo, keyed by the forward). Here a call on the last call's
        out_cache_loc, unchanged, reuses them: computed in every call the baseline would pay in each
        layer what sglang pays once a forward."""
        loc, version, split, slots = self._slots_of
        if out_cache_loc is not loc or out_cache_loc._version != version or split != (cp_world_size, rank):
            slots = dsa_indexer_hip._localize_store_loc(out_cache_loc, cp_world_size, rank)
            type(self)._slots_of = (out_cache_loc, out_cache_loc._version, (cp_world_size, rank), slots)
        return slots

    def baseline(
        self,
        *,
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
    ):
        """RocmNoPEPrologue.forward after its GEMMs: k_norm on the key columns, _store_index_k_cache's
        aiter branch at this rank's local slots (dcp_local_store_loc's), then indexer_q_quant_head_gate on
        the query heads and the gate columns."""
        from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        _check_aiter_path()
        key, gate = key_gate.split([HEAD_DIM, query.shape[1]], dim=-1)
        slots = out_cache_loc
        if cp_world_size > 1:
            slots = self._local_slots(dsa_indexer_hip, out_cache_loc, cp_world_size, rank)
        _store(_float32_layer_norm(key, k_norm_weight, k_norm_bias, k_norm_eps), index_k_cache, slots)
        quantized, weights = indexer_q_quant_head_gate(query, gate, HEAD_DIM**-0.5, _SCALE_FMT)
        return {"q_fp8": quantized, "head_weights": weights.squeeze(-1)}


@functools.cache
def _fp32_head_gate():
    """IndexerKPool._get_logits_head_gate, compiled as sglang compiles it: weights_proj on the
    hidden states in float32, times n_heads^-0.5, each head's q_scale and softmax_scale."""

    @torch.compile(dynamic=True)
    def head_gate(x, weights_proj, q_scale, n_heads_scale, softmax_scale):
        weights = replicated_linear(x.float(), weights_proj)
        weights = weights * n_heads_scale
        return weights.unsqueeze(-1) * q_scale * softmax_scale

    return head_gate


def _fp32_weights(weights_proj):
    """weights_proj as IndexerKPool holds it, in float32 (its checkpoint values are bf16), made
    once per tensor."""
    held = getattr(weights_proj, "_aklr_fp32", None)
    if held is None:
        held = weights_proj.float()
        weights_proj._aklr_fp32 = held
    return held


class DsaKpoolIndexerPrepareBaseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """_forward_cuda_target_verify's preparation without dual streams, the tail write left
        out: (q_fp8, head_weights, index_key, gate_score); act_quant is sglang's tilelang kernel on
        HIP."""
        from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant

        _check_aiter_path()
        n_heads = weights_proj.shape[0]
        query = replicated_linear(q_lora, wq_b).view(-1, n_heads, HEAD_DIM)
        normed = _layer_norm(replicated_linear(x, wk), k_norm_weight, k_norm_bias, k_norm_eps)
        query = _rotate_activation(query)
        score = torch.nn.functional.linear(x, compress_gate)
        quantized, q_scale = act_quant(query, _QUANT_BLOCK, _SCALE_FMT)
        weights = _fp32_head_gate()(x, _fp32_weights(weights_proj), q_scale, n_heads**-0.5, HEAD_DIM**-0.5)
        return {
            "q_fp8": quantized,
            "head_weights": weights.squeeze(-1),
            "index_key": normed,
            "gate_score": score,
        }
