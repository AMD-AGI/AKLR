# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.weak import WeakIdKeyDictionary

from aklr.core.operator import Baseline, Performance
from aklr.plugins.sglang.models.glm53.dsa.layout import BLOCK, FP8, INDEX_DIM, PAGE, ROPE

# Not copied for each call timed: the caches, which are too large, the rotary tables, and k_norm, of which
# sglang makes fp32 copies once a layer.
SHARED = ("kv_cache", "index_k_cache", "cos_cache", "sin_cache", "k_norm_weight", "k_norm_bias")


class _PrepareBaseline(Baseline):
    """What the baselines have in common. sglang is imported on use: AKLR also loads without it."""

    def __init__(self) -> None:
        super().__init__()
        self._no_scale = torch.ones(())  # attn_mqa.k_scale: the KV cache has no scale

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with copies of all inputs but the SHARED ones."""
        own = {name: value for name, value in inputs.items() if name not in SHARED}
        return super().profile(lambda **copy: fn(**inputs | copy), own)


class Glm53DsaPrepareVerifyBaseline(_PrepareBaseline):
    """What sglang runs on gfx950 in verify and decode (forward_absorb_rocm_prepare, then
    _fused_bmm_rope_cat_and_cache): its FP8 linears, aiter's fused RMSNorm that also quantizes q_lora, and
    aiter's kernel of w_kc, the rotations and the write to the KV cache.

    hidden_states are in bf16, as with tensor parallelism. With data-parallel attention sglang's norm before
    the layer has quantized them already; here qkv_a_proj does it.
    """

    def run(self, **inputs: Any) -> Any:
        return self._query(inputs)[0]

    def _query(self, c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The query, and q_lora in bf16."""
        from sglang.srt.layers.quantization.fp8_utils import (
            emit_transposed_bpreshuffle_scale,
            materialize_bpreshuffle_fp8_scale_tuple,
            view_aiter_fused_rms_transposed_fp8_scale_tuple,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            fused_fp8_bmm_rope_cat_and_cache_mla,
            fused_rms_fp8_group_quant,
        )

        rows, (heads, nope, _) = len(c["hidden_states"]), c["w_kc"].shape
        q_a, latent, k_rope = _projected(c)
        transposed = emit_transposed_bpreshuffle_scale(rows, on_bpreshuffle_gfx95=True)
        quantized, q_lora, latent, _ = fused_rms_fp8_group_quant(
            q_a,
            c["q_a_layernorm_weight"],
            c["rms_norm_eps"],
            latent,
            c["kv_a_layernorm_weight"],
            c["rms_norm_eps"],
            group_size=BLOCK,
            dtype_quant=FP8,
            res1=None,
            output_unquantized_inp1=True,
            transpose_scale=transposed,
        )
        codes, scale = (
            view_aiter_fused_rms_transposed_fp8_scale_tuple(quantized)
            if transposed
            else materialize_bpreshuffle_fp8_scale_tuple(quantized)
        )
        q = _linear(c, "q_b_proj", codes, scale).view(rows, heads, nope + ROPE)
        query = fused_fp8_bmm_rope_cat_and_cache_mla(
            q[..., :nope].transpose(0, 1),
            c["w_kc"].transpose(1, 2),
            c["w_scale"],
            q[..., nope:],
            latent.unsqueeze(1),
            k_rope.unsqueeze(1),
            c["kv_cache"],
            c["out_cache_loc"],
            c["positions"],
            c["cos_cache"],
            c["sin_cache"],
            group_size=BLOCK,
            k_scale=self._no_scale,
            is_neox=False,
            q_out_dtype=FP8,
        )[0]
        return query, q_lora


class Glm53DsaPrepareIndexVerifyBaseline(Glm53DsaPrepareVerifyBaseline):
    """As Glm53DsaPrepareVerifyBaseline, then the first half of sglang's Indexer: up to 48 rows the second
    kernel of its fused indexer (Gfx950FusedIndexer.run), for more rows _write_index.
    """

    def __init__(self) -> None:
        super().__init__()
        # Gfx950FusedIndexer's fp32 copies of k_norm, made once a layer; by the layer's weight
        self._norms: Any = WeakIdKeyDictionary()

    def run(self, **inputs: Any) -> Any:
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import MAX_ROWS

        query, q_lora = self._query(inputs)
        write = self._write_index_fused if len(query) <= MAX_ROWS else _write_index
        return query, *write(inputs, *_index_projected(inputs, q_lora))

    def _write_index_fused(
        self, c: dict[str, Any], q: torch.Tensor, key: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As _write_index, in one kernel."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

        if c["k_norm_weight"] not in self._norms:
            self._norms[c["k_norm_weight"]] = (c["k_norm_weight"].float(), c["k_norm_bias"].float())
        norm_weight, norm_bias = self._norms[c["k_norm_weight"]]
        query = torch.empty_like(q, dtype=FP8)
        gates = torch.empty_like(weights, dtype=torch.float32)
        loader.modules()[1].indexer_qk_rope_hadamard_quant_and_cache(
            q,
            query,
            weights,
            gates,
            key,
            c["index_k_cache"].view(-1, PAGE, INDEX_DIM + 4).view(FP8),
            c["out_cache_loc"],
            norm_weight,
            norm_bias,
            c["positions"],
            c["cos_cache"].view(-1, ROPE // 2),
            c["sin_cache"].view(-1, ROPE // 2),
            c["k_norm_eps"],
            q.shape[1] ** -0.5 * INDEX_DIM**-0.5,
        )
        return query, gates


class Glm53DsaPreparePrefillBaseline(_PrepareBaseline):
    """What sglang runs on gfx950 in a prefill: as in verify, but w_kc by aiter's batched GEMM
    (rocm_absorb_q_bmm) apart from the rotations and the write (_fused_rope_cat_and_cache).
    """

    def run(self, **inputs: Any) -> Any:
        return self._query(inputs)[0]

    def _query(self, c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The query, and q_lora in bf16."""
        from sglang.srt.layers.rocm_linear_utils import fused_qk_rope_cat_and_cache_mla
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            fused_qk_rmsnorm_bf16,
            rocm_absorb_q_bmm,
        )

        heads, nope, _ = c["w_kc"].shape
        q_a, latent, k_rope = _projected(c)
        q_lora, latent = fused_qk_rmsnorm_bf16(
            q_a,
            c["q_a_layernorm_weight"],
            c["rms_norm_eps"],
            latent,
            c["kv_a_layernorm_weight"],
            c["rms_norm_eps"],
        )
        q = _linear(c, "q_b_proj", q_lora).view(-1, heads, nope + ROPE)
        layer = SimpleNamespace(w_kc=c["w_kc"], w_scale=c["w_scale"])
        absorbed = rocm_absorb_q_bmm(layer, q[..., :nope], is_capture_mode=False)
        query = fused_qk_rope_cat_and_cache_mla(
            absorbed.transpose(0, 1),
            q[..., nope:],
            latent[:, None],
            k_rope[:, None],
            c["kv_cache"],
            c["out_cache_loc"],
            c["positions"],
            c["cos_cache"],
            c["sin_cache"],
            self._no_scale,
            False,
            q_out_dtype=FP8,
        )[0]
        return query, q_lora


class Glm53DsaPrepareIndexPrefillBaseline(Glm53DsaPreparePrefillBaseline):
    """As Glm53DsaPreparePrefillBaseline, then the first half of sglang's Indexer, _write_index."""

    def run(self, **inputs: Any) -> Any:
        query, q_lora = self._query(inputs)
        return query, *_write_index(inputs, *_index_projected(inputs, q_lora))


def _projected(c: dict[str, Any]) -> tuple[torch.Tensor, ...]:
    """What qkv_a_proj makes: q_lora, the latent, and the key's values to rotate, before the norms."""
    sizes = (len(c["q_a_layernorm_weight"]), len(c["kv_a_layernorm_weight"]), ROPE)
    return _linear(c, "qkv_a_proj", c["hidden_states"]).split(sizes, dim=1)


def _index_projected(
    c: dict[str, Any], q_lora: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the index's linears make: the queries' heads, the keys and the heads' weights."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    q = _linear(c, "wq_b", q_lora).view(len(q_lora), -1, INDEX_DIM)
    head_gate = SimpleNamespace(weight=c["weights_proj_weight"])
    weights = UnquantizedLinearMethod().apply(head_gate, c["hidden_states"])
    return q, _linear(c, "wk", c["hidden_states"]), weights


def _write_index(
    c: dict[str, Any], q: torch.Tensor, key: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The index's queries and gates, and the keys written, by the kernels of _get_q_k_bf16, _quantize_query,
    _write_index_k_cache and _scale_head_gates one after another.
    """
    from aiter import layernorm2d_fwd, rope_cached_positions_2c_fwd_inplace
    from aiter.ops.cache import indexer_k_quant_and_cache
    from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer, rotate_activation

    rows = len(q)
    key = layernorm2d_fwd(key, c["k_norm_weight"], c["k_norm_bias"], c["k_norm_eps"])
    rope_cached_positions_2c_fwd_inplace(
        q[..., :ROPE].view(1, rows, -1, ROPE),
        key[..., :ROPE].view(1, rows, -1, ROPE),
        c["cos_cache"],
        c["sin_cache"],
        c["positions"].view(1, rows),
        1,  # pairs side by side
        reuse_freqs_front_part=True,
        nope_first=False,
    )
    query, scale = act_quant(rotate_activation(q), BLOCK, "ue8m0")
    indexer_k_quant_and_cache(
        rotate_activation(key),
        c["index_k_cache"].view(-1, PAGE, INDEX_DIM + 4).view(FP8),
        c["out_cache_loc"],
        BLOCK,
        "ue8m0",
        preshuffle=True,
    )
    indexer = SimpleNamespace(n_heads=q.shape[1], softmax_scale=INDEX_DIM**-0.5)
    return query, Indexer._scale_head_gates(indexer, weights, scale)[..., 0]


def _linear(
    c: dict[str, Any], name: str, x: torch.Tensor, x_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """x through an FP8 linear, as Fp8LinearMethod.apply runs it; x is in FP8 where its scale is given."""
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    weight, scale = c[f"{name}_weight"], c[f"{name}_weight_scale_inv"]
    return aiter_w8a8_block_fp8_linear(x, weight, [BLOCK, BLOCK], scale, x_scale)
