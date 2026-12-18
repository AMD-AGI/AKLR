# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA prologue as vLLM 0.35.0 runs it on ROCm with the AITER sparse attend and the MSA indexer
(``models/minimax_m3/amd``: ``MiniMaxM3SparseAttention.forward``): from the layer's fused qkv projection to the
normed and RoPE'd query and index query, the key and value written to the KV cache and the index key to the index
cache. vLLM runs it as one AITER call (``rocm_aiter_ops.fused_qknorm_idxrqknorm``).

The caches are vLLM's for one rank of four KV heads at TP4 or more: one KV head and one index head. The KV cache is
fp8 e4m3, each block its keys then its values in AITER's shuffled page-16 layout (``VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1``,
the block-contiguous one), with a static scale each; the index cache holds one fp8 key a token, 128 tokens a block (vLLM's ``indexer_kv_dtype`` fp8), and the
index query is fp8 too, both at unit scale, as the MSA indexer scores them."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    HalfRunSlotsDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    ToleranceBound,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.msa_prologue.baseline import MiniMaxM3MsaPrologueBaseline
from aklr.plugins.vllm.models.minimax_m3.msa_prologue.reference import (
    BLOCK_TOKENS,
    INDEX_TOKENS,
    ROTARY_DIM,
    MiniMaxM3MsaPrologueReference,
)

__all__ = ["CONTRACTS", "MINIMAX_M3_MSA_PROLOGUE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_SCALE = LogUniformDistribution(log2_lo=-1, log2_hi=1)
_PAGE_LIMIT = 2**31 - 1
# an e4m3 value of a bf16 the kernel and the reference may round one bf16 ulp apart: one e4m3 step (2^-3 of the
# value's binade, 2^-9 among the subnormals)
_FP8_OF_BF16 = ToleranceBound(absolute_tolerance=2**-6, relative_tolerance=2**-3)


def _weight(what: str) -> TensorSpec:
    return TensorSpec(
        description=f"The {what} norm's weight: the Gemma RMSNorm scales by 1 + weight.",
        shape=("head_dim",),
        dtype=DTypeSpec(same_as_tensor="qkv"),
        distribution=_FINITE,
    )


MINIMAX_M3_MSA_PROLOGUE = OpContract(
    contract_id="minimax_m3_msa_prologue@1.0",
    description=(
        "MiniMax-M3's MSA prologue (MiniMaxM3SparseAttention.forward's AITER path): row r of qkv holds n_heads query "
        "heads, then the key, the value, the index query and the index key, head_dim wide each. Each query head, the "
        "key, the index query and the index key is Gemma RMS-normed in float32 (x * rsqrt(mean(x^2) + eps) * (1 + "
        f"weight), its own weight), then its first {ROTARY_DIM} features NeoX-rotated by the row's position p = "
        f"positions[r]: features i and i + {ROTARY_DIM // 2} (i < {ROTARY_DIM // 2}) by cos = cos_sin_cache[p, i] "
        f"and sin = cos_sin_cache[p, {ROTARY_DIM // 2} + i], the rest unrotated; each is rounded once to bf16. "
        "q and index_q take the queries; index_q is the bf16 index query in e4m3 at unit scale. The key and the "
        "value (qkv's, unnormed) go to the KV cache in e4m3, each its bf16 divided by its scale (k_scale, v_scale): "
        f"slot s = slot_mapping[r] (vLLM's page-16 slot) is token t = s % {2 * BLOCK_TOKENS} of block b = s // "
        f"{2 * BLOCK_TOKENS}, t < {BLOCK_TOKENS}; the key goes to kv_cache[b, 0], its bytes as [page, head_dim // 16, "
        "16, 16], at [t // 16, d // 16, t % 16, d % 16], the value to kv_cache[b, 1], its bytes as [page, head_dim, "
        "16], at [t // 16, d, t % 16]. The index key goes to "
        f"index_k_cache[j // {INDEX_TOKENS}, j % {INDEX_TOKENS}] in e4m3 at unit scale, j = index_slot_mapping[r]. "
        "A negative slot writes nothing. An e4m3 conversion rounds to nearest even, and a magnitude above 464 "
        "becomes NaN (AITER's conversion does not saturate). Every other cache entry keeps its value."
    ),
    op_type="msa_prologue",
    axes={
        "n_tokens": axis("Rows of the step, padding rows included.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank: MiniMax-M3's 64 over the TP size.", 1, 64),
        "head_dim": axis("Width of a query, key, value and index head.", 128, 128),
        "qkv_width": derived_axis(
            "A row of the fused projection: the query heads, the key, the value, the index query and the index key.",
            "(n_heads + 4) * head_dim",
        ),
        "n_positions": axis(
            "Rows of the rotary table: positions it covers.", 1, 2**31 - 1, is_var=True, any_size=True
        ),
        "n_blocks": axis(
            f"{BLOCK_TOKENS}-token blocks of the KV cache, each a block of keys and one of values.",
            1,
            _PAGE_LIMIT // (2 * BLOCK_TOKENS),
            is_var=True,
            any_size=True,
        ),
        "n_index_blocks": axis(
            f"{INDEX_TOKENS}-token blocks of the index cache.", 1, 2**24, is_var=True, any_size=True
        ),
    },
    # distinct slots for every row
    constraints=(
        f"n_tokens <= n_blocks * {BLOCK_TOKENS}",
        f"n_tokens <= n_index_blocks * {INDEX_TOKENS}",
    ),
    inputs={
        "qkv": TensorSpec(
            description="Each row's fused projection: the query heads, the key, the value, the index query and key.",
            shape=("n_tokens", "qkv_width"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_norm_weight": _weight("query heads'"),
        "k_norm_weight": _weight("key's"),
        "index_q_norm_weight": _weight("index query's"),
        "index_k_norm_weight": _weight("index key's"),
        "cos_sin_cache": TensorSpec(
            description=f"The rotary table: a position's {ROTARY_DIM // 2} cosines, then its sines.",
            shape=("n_positions", ROTARY_DIM),
            dtype=DTypeSpec(same_as_tensor="qkv"),
            distribution=_FINITE,
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "slot_mapping": TensorSpec(
            description=(
                "Each row's KV-cache slot in 16-token pages (vLLM's page-16 slot mapping: a block's keys, then its "
                "values, are its pages); negative: none. Drawn distinct, among the key pages, as vLLM's are."
            ),
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=HalfRunSlotsDistribution(hi=f"n_blocks * {2 * BLOCK_TOKENS} - 1", run=BLOCK_TOKENS),
        ),
        "index_slot_mapping": TensorSpec(
            description="Each row's index-cache slot (vLLM's index cache group); negative: none. Drawn distinct.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi=f"n_index_blocks * {INDEX_TOKENS} - 1", distinct=True),
        ),
        "kv_cache": TensorSpec(
            description=(
                "The KV cache (vLLM's, its blocks' keys then values, AITER's shuffled page-16 layout): a block's "
                "keys 16 tokens a page, 16 features at a time; its values 16 tokens a page, a feature's together."
            ),
            shape=("n_blocks", 2, BLOCK_TOKENS, "head_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            mutable=True,
            error_bounds=_FP8_OF_BF16,
        ),
        "index_k_cache": TensorSpec(
            description=f"The index keys, {INDEX_TOKENS} tokens a block.",
            shape=("n_index_blocks", INDEX_TOKENS, "head_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            mutable=True,
            error_bounds=_FP8_OF_BF16,
        ),
        "k_scale": TensorSpec(
            description="The key's quantization scale: the cache holds key / k_scale.",
            shape=(1,),
            dtype=_FP32,
            distribution=_SCALE,
        ),
        "v_scale": TensorSpec(
            description="The value's quantization scale: the cache holds value / v_scale.",
            shape=(1,),
            dtype=_FP32,
            distribution=_SCALE,
        ),
        "eps": ScalarSpec(
            description="The RMSNorms' epsilon (MiniMax-M3's rms_norm_eps).",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-6,
        ),
    },
    outputs={
        "q": TensorSpec(
            description="Each row's query heads, normed and RoPE'd.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="qkv"),
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        "index_q": TensorSpec(
            description="Each row's index query, normed and RoPE'd, in the index cache's e4m3.",
            shape=("n_tokens", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="index_k_cache"),
            error_bounds=_FP8_OF_BF16,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MiniMaxM3MsaPrologueReference(),
    baseline=MiniMaxM3MsaPrologueBaseline(),
)

CONTRACTS = (MINIMAX_M3_MSA_PROLOGUE,)
