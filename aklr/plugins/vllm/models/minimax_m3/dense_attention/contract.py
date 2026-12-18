# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

"""MiniMax-M3's dense attention as vLLM 0.35.0 runs it on ROCm (``models/minimax_m3/amd``: ``MiniMaxM3Attention.forward``
from the fused QK norm / RoPE to ``self.attn``, the model's first three layers): one step's rows, from the projected
qkv to the attention output, the step's keys and values written to the fp8 KV cache on the way.

One rank holds n_heads query heads (MiniMax-M3's 64 over TP: 16 at TP4, 8 at TP8), one KV head, all 128 wide. Each
query and key head takes a Gemma RMSNorm (weight + 1) and NeoX RoPE on its first 64 features (vLLM's fused op), the
query is quantized to e4m3 with q_scale where the backend takes an fp8 query (``Attention.query_quant``), the key and
value are quantized with k_scale and v_scale into the cache at the row's slot, and each row attends its request's
tokens up to its own. The cache is vLLM's for a full-attention layer on gfx950, unshuffled: block e's token t is
kv_cache[e, 0, t], its key the first 128 bytes, its value the last 128 (the shuffled layout is gfx1250's)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    PagedStepRowsDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.dense_attention.baseline import MiniMaxM3DenseAttentionBaseline
from aklr.plugins.vllm.models.minimax_m3.dense_attention.reference import (
    HEAD_DIM,
    ROTARY_DIM,
    MiniMaxM3DenseAttentionReference,
)

__all__ = ["CONTRACTS", "MINIMAX_M3_DENSE_ATTENTION"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
# a table's 2^20 tokens (MiniMax-M3's longest context) in blocks of at least 128
_MAX_BLOCKS = 8192
_MAX_ROWS = 65536
_CACHE_LIMIT = 2**31 // (128 * 2 * HEAD_DIM)


def _rows(field: str) -> PagedStepRowsDistribution:
    return PagedStepRowsDistribution(
        field=field,
        requests="batch",
        rows="n_rows",
        max_query_len="max_query_len",
        block_size="block_size",
        n_blocks="n_blocks",
        max_blocks="max_blocks",
    )


_SCALE = LogUniformDistribution(log2_lo=-2, log2_hi=0)

MINIMAX_M3_DENSE_ATTENTION = OpContract(
    contract_id="minimax_m3_dense_attention@1.0",
    description=(
        "MiniMax-M3's dense attention for one step of vLLM's rows (MiniMaxM3Attention.forward from "
        "fused_minimax_m3_qknorm_rope_kv_insert through self.attn): request b holds rows query_start_loc[b] .. "
        "query_start_loc[b + 1] - 1, at most max_query_len, its last tokens: row r at position p = seq_lens[b] - "
        "query_start_loc[b + 1] + r (seq_lens 0: vLLM's padding request, whose rows sit at p < 0 and output zeros; "
        "rows past query_start_loc[batch], vLLM's padding rows, output anything). qkv row r holds n_heads query "
        f"heads, the key and the value, {HEAD_DIM} each. Each query head and the key take a Gemma RMSNorm, x * "
        f"rsqrt(mean(x^2) + eps) * (1 + weight), then NeoX RoPE on their first {ROTARY_DIM} features with "
        "cos_sin_cache[positions[r]] (32 cosines then 32 sines), rounded to bf16. With q_scale the query is then "
        "quantized, clamp(q / q_scale, -448, 448) to e4m3, and dequantized with it. The key and value, clamped "
        "and quantized with k_scale and v_scale, are written to slot s = slot_mapping[r] (nowhere for s < 0): "
        "kv_cache[s // block_size, 0, s % block_size], the key the first 128 bytes, the value the last 128. Row r "
        "then attends its request's tokens 0 .. p, token t at kv_cache[block_table[b, t // block_size], 0, t % "
        "block_size] after the writes: softmax over q . k * k_scale * sm_scale, weights applied to v * v_scale, "
        "every query head on the one KV head."
    ),
    op_type="dense_attention",
    axes={
        "n_rows": axis(
            "Rows of the step (vLLM's num_actual_tokens, graph padding included).", 1, _MAX_ROWS, is_var=True
        ),
        "batch": axis("Requests of the step (padding requests included).", 1, _MAX_ROWS, is_var=True),
        "n_starts": axis("Request boundaries: batch + 1.", 2, _MAX_ROWS + 1, is_var=True),
        "n_heads": axis("Query heads on this rank: MiniMax-M3's 64 over the TP size.", 1, 64),
        "qkv_dim": derived_axis(
            "Width of a qkv row: the query heads, the key and the value.", "n_heads * 128 + 256"
        ),
        "block_size": axis("Tokens a KV-cache block (vLLM's --block-size).", 16, 1024, multiple_of=16),
        "n_blocks": axis("Blocks of the KV cache.", 1, _CACHE_LIMIT, is_var=True, any_size=True),
        "max_blocks": axis(
            "Columns of the block table: vLLM's max_model_len in blocks.", 1, _MAX_BLOCKS, is_var=True
        ),
        "n_positions": axis("Rows of the RoPE cache.", 1, 2**22, is_var=True, any_size=True),
    },
    attrs={
        "max_query_len": attr(
            "The most rows a request holds: 1 at decode, 1 + the draft tokens at a speculative verify step.",
            1,
            2,
            3,
            4,
            default=1,
            param_name="max_query_len",
            abbrev="maxq",
        ),
        "has_q_scale": attr("Whether the query is quantized (q_scale passed).", False, True, default=False),
        "backend": attr(
            "vLLM's attention backend for the layer, whose calls the baseline runs.",
            "rocm_aiter_unified_attn",
            "triton_attn",
            default="rocm_aiter_unified_attn",
            param_name="backend",
        ),
    },
    constraints=(
        "n_starts == batch + 1",
        "batch <= n_rows",
        "n_rows <= batch * max_query_len",
        "n_positions >= max_blocks * block_size",
    ),
    inputs={
        "qkv": TensorSpec(
            description="Each row's projected query heads, key and value (the output of qkv_proj).",
            shape=("n_rows", "qkv_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_norm_weight": TensorSpec(
            description="The query heads' Gemma norm weight.",
            shape=(HEAD_DIM,),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "k_norm_weight": TensorSpec(
            description="The key's Gemma norm weight.", shape=(HEAD_DIM,), dtype=_BF16, distribution=_FINITE
        ),
        "cos_sin_cache": TensorSpec(
            description="The rotary embedding's cosines then sines of each position.",
            shape=("n_positions", ROTARY_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("n_rows",),
            dtype=_INT64,
            distribution=_rows("positions"),
        ),
        "kv_cache": TensorSpec(
            description="The layer's KV cache: a block's tokens, each its key then its value, in e4m3.",
            shape=("n_blocks", 1, "block_size", 2 * HEAD_DIM),
            dtype=_FP8,
            distribution=_FINITE,
            mutable=True,
            # a key or value one e4m3 step apart where the norm's float32 rounding straddles a rounding boundary
            error_bounds=ToleranceBound(absolute_tolerance=2**-9, relative_tolerance=2**-3),
        ),
        "slot_mapping": TensorSpec(
            description="Each row's cache slot, block * block_size + offset; -1: written nowhere.",
            shape=("n_rows",),
            dtype=_INT64,
            distribution=_rows("slot_mapping"),
        ),
        "query_start_loc": TensorSpec(
            description="Each request's first row, then the rows' end (vLLM's query_start_loc).",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=_rows("query_start"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each request's tokens, its rows included; 0 for a padding request. Drawn as the 8K/1K serving's "
                "contexts: within the last 1024 tokens of the blocks the cache holds a request."
            ),
            shape=("batch",),
            dtype=_INT32,
            distribution=_rows("seq_lens"),
        ),
        "block_table": TensorSpec(
            description="Each request's cache block of each block of its tokens.",
            shape=("batch", "max_blocks"),
            dtype=_INT32,
            distribution=_rows("block_table"),
        ),
        "q_scale": TensorSpec(
            description="The query's quantization scale.",
            shape=(1,),
            dtype=_FP32,
            distribution=_SCALE,
            present_when="has_q_scale",
        ),
        "k_scale": TensorSpec(description="The keys' scale.", shape=(1,), dtype=_FP32, distribution=_SCALE),
        "v_scale": TensorSpec(description="The values' scale.", shape=(1,), dtype=_FP32, distribution=_SCALE),
        "eps": ScalarSpec(
            description="The norm's epsilon (MiniMax-M3's rms_norm_eps).",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-6,
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score; vLLM passes head_dim ** -0.5.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=HEAD_DIM**-0.5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each row's attention output per query head; zeros for a row at p < 0.",
            shape=("n_rows", "n_heads", HEAD_DIM),
            dtype=_BF16,
            # fp8 keys and values (and query): about 32 dB on the drawn inputs
            error_bounds=ATTENTION_FP8_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MiniMaxM3DenseAttentionReference(),
    baseline=MiniMaxM3DenseAttentionBaseline(),
)

CONTRACTS = (MINIMAX_M3_DENSE_ATTENTION,)
