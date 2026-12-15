# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    BoundedCuSeqlensDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    KvSplitPages,
    LogUniformDistribution,
    StridedRows,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.layers.triton_unified_attention.baseline import TritonUnifiedAttentionBaseline
from aklr.plugins.vllm.layers.triton_unified_attention.reference import TritonUnifiedAttentionReference

__all__ = ["CONTRACTS", "TRITON_UNIFIED_ATTENTION"]

_FINITE = FiniteDistribution()
_DESCALE = LogUniformDistribution(log2_lo=-4, log2_hi=0)  # positive, as a cache's scales are
_INT32 = DTypeSpec(any_of=(DType.INT32,))
# 1/sqrt(head_dim) times a YaRN factor is far inside this; it keeps softmax_scale * q_descale * k_descale * log2(e)
# finite in float32 for every descale a cache has
_SOFTMAX_SCALE = (2.0**-16, 2.0**8)
_SLOT_LIMIT = 2**31  # slots are int32 indices


def _storage(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="kv_cache_storage", expected_value=value),)


def _kv_cache(side: str) -> TensorSpec:
    return TensorSpec(
        description=f"The {side} of every cached token, block by block.",
        shape=("n_blocks", "block_size", "n_kv_heads", "head_dim"),
        dtype=DTypeSpec(same_as_tensor="q"),
        distribution=_FINITE,
    )


TRITON_UNIFIED_ATTENTION = OpContract(
    contract_id="triton_unified_attention@1.0",
    description=(
        "Varlen attention of a batch of requests' new tokens over a paged KV cache, as vLLM's TRITON_ATTN "
        "backend computes it (its unified_attention): request i owns query rows cu_seqlens_q[i] to "
        "cu_seqlens_q[i + 1] and the first seqused_k[i] tokens its block_table row names, block_size tokens a "
        "block, its new tokens last. Query j of a request of L new tokens sits at position seqused_k - L + j. "
        "Causal: it reads the tokens at or before it, with window_size[0] >= 0 only those at most "
        "window_size[0] before it. Not causal (a draft block's queries, which see each other): it reads every "
        "token of the request, with window_size[0] >= 0 only those at most window_size[0] before or after it "
        "(window_size[1] is not read either way). Query head h reads KV head h // (n_heads / n_kv_heads); "
        "logits are q . k * softmax_scale. With descales (an FP8 query and cache) q, k and v are their stored "
        "values times q_descale, k_descale and v_descale (a descale multiplies an FP8 tensor only); the output is "
        "out_dtype."
    ),
    op_type="triton_unified_attention",
    axes={
        "total_q": axis("Query rows of every request.", 1, 2**20, is_var=True),
        "batch": axis("Requests.", 1, 65536, is_var=True),
        "n_offsets": axis("Offsets in cu_seqlens_q: batch + 1.", 2, 65537, is_var=True),
        "n_heads": axis("Query heads.", 1, 128),
        "n_kv_heads": axis("KV heads.", 1, 128),
        "head_dim": axis("Values per head.", 64, 256),
        "n_blocks": axis("Blocks of the KV cache.", 1, _SLOT_LIMIT, is_var=True, any_size=True),
        "block_size": axis("Tokens per block.", 16, 256),
        "max_blocks": axis(
            "Blocks per request in the block table.", 1, _SLOT_LIMIT, is_var=True, any_size=True
        ),
    },
    attrs={
        # vLLM's max_query_len: 1 + the speculative tokens of a verify, or a draft block's queries
        "max_seqlen_q": attr(
            "The longest request's new tokens.", *range(1, 9), param_name="max_seqlen_q", abbrev="max_q"
        ),
        # vLLM's (sliding_window - 1, 0), or (-1, -1) without one
        "window_size": attr(
            "Tokens a query reads beyond itself, before then after; -1 is all.",
            (-1, -1),
            (4095, 0),
            param_name="window_size",
            abbrev="window",
        ),
        "causal": attr("Causal masking; off for a draft block's queries.", True, False, param_name="causal"),
        **{
            f"has_{side}_descale": attr(f"Whether {side}_descale is passed.", False, True, default=False)
            for side in ("q", "k", "v")
        },
    },
    constraints=(
        "n_offsets == batch + 1",
        "batch <= total_q",
        "total_q <= batch * max_seqlen_q",
        "n_heads % n_kv_heads == 0",
        "n_heads // n_kv_heads <= 16",
        "head_dim == 64 or head_dim == 128 or head_dim == 256",
        "block_size % 16 == 0",
        f"n_blocks * block_size <= {_SLOT_LIMIT}",
        "max_seqlen_q <= max_blocks * block_size",
        # vLLM passes k and v descales together, and q's only with them (an FP8 query over an FP8 cache)
        "has_k_descale == has_v_descale",
        "has_k_descale or (not has_q_descale)",
    ),
    inputs={
        "q": TensorSpec(
            description="The new tokens' queries, request after request.",
            shape=("total_q", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT16, DType.FLOAT8_E4M3FN)),
            distribution=_FINITE,
        ),
        "k": _kv_cache("keys"),
        "v": _kv_cache("values"),
        "cu_seqlens_q": TensorSpec(
            description="Where each request's query rows start, then total_q.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=BoundedCuSeqlensDistribution(total="total_q", max_seqlen="max_seqlen_q"),
        ),
        "seqused_k": TensorSpec(
            description="Cached tokens of each request, its new tokens included.",
            shape=("batch",),
            dtype=_INT32,
            # any length the table holds (vLLM's warm-up and capture batches have seqused_k == max_seqlen_q); timed on
            # a request near the end of its table: a decode's context fills most of the width it is given
            distribution=DrawnIntRangeDistribution(
                lo="max_seqlen_q",
                hi="max_blocks * block_size",
                draw_lo="max(max_seqlen_q, (max_blocks - 8) * block_size)",
                draw_hi="max_blocks * block_size",
            ),
        ),
        "block_table": TensorSpec(
            description="The blocks of each request, in context order.",
            shape=("batch", "max_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="n_blocks - 1"),
        ),
        "softmax_scale": ScalarSpec(
            description="Multiplies every logit.", dtype=DType.FLOAT32, interval=_SOFTMAX_SCALE
        ),
        "softcap": ScalarSpec(
            description="Logit soft cap; 0 is none.", dtype=DType.FLOAT32, values=(0.0,), default=0.0
        ),
        **{
            f"{side}_descale": TensorSpec(
                description=f"Dequantization scale of {what}.",
                shape=(1,),
                dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
                present_when=f"has_{side}_descale",
                distribution=_DESCALE,
            )
            # one scale a tensor: vLLM hands k's and v's expanded to [requests, KV heads] and its kernel reads
            # the first element; the route passes that element
            for side, what in (("q", "q"), ("k", "the cached keys"), ("v", "the cached values"))
        },
    },
    outputs={
        "out": TensorSpec(
            description="Softmax-weighted sum of the read values, per query row.",
            shape=("total_q", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT16), param_name="out_dtype"),
            # with an FP8 query vLLM's kernel rounds the softmax weights to fp8 before it sums the values
            error_bounds=(
                ("has_q_descale", ATTENTION_FP8_SNR),
                (None, tolerance(DType.BFLOAT16, DType.FLOAT16)),
            ),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage("row_major")),
            # vLLM's: K and V halves of one cache, the query sliced from a wider buffer
            "kv_split_pages": LayoutVariant(
                layouts={"q": StridedRows(), "k": KvSplitPages(), "v": KvSplitPages()},
                detect_facts=_storage("kv_split_pages"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=TritonUnifiedAttentionReference(),
    baseline=TritonUnifiedAttentionBaseline(),
)

CONTRACTS = (TRITON_UNIFIED_ATTENTION,)
