# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA attention as vLLM 0.34.0 runs it on ROCm with the AITER sparse attend and the MSA indexer
(``models/minimax_m3/amd``: ``MiniMaxM3SparseAttention._run_attention``): one step's decode rows or prefill rows,
from the normed and RoPE'd queries to the attention output.

The indexer scores each 128-token block of a row's context by the largest dot product of the row's index query with
the block's index keys, keeps the row's own block and the highest others, 16 in all, and the attend runs softmax
attention over the kept blocks' tokens up to the row. vLLM does it in three AITER calls (the block scores, the top-k
with the attend's page table, ``pa_decode_gluon``); the op takes the whole stretch.

The caches are vLLM's for one rank of four KV heads at TP4 or more: one KV head and one index head. The key and value
caches are fp8 e4m3 in AITER's shuffled page-16 layout with both sides of a 128-token block in one block of 16 pages
(``VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1``): the key view holds block e's keys in its pages 16 e .. 16 e + 7, the value
view (vLLM's view of the same buffer, 8 pages on) its values in its pages 16 e .. 16 e + 7. The index cache holds one
fp8 key a token, 128 tokens a block (vLLM's ``indexer_kv_dtype`` fp8, which its MSA indexer takes alone)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    CuSeqlensDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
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
)
from aklr.plugins.vllm.models.minimax_m3.msa.baseline import (
    MiniMaxM3MsaDecodeBaseline,
    MiniMaxM3MsaPrefillBaseline,
)
from aklr.plugins.vllm.models.minimax_m3.msa.reference import (
    BLOCK_TOKENS,
    TOPK_BLOCKS,
    MiniMaxM3MsaDecodeReference,
    MiniMaxM3MsaPrefillReference,
)

__all__ = ["CONTRACTS", "MINIMAX_M3_MSA_DECODE", "MINIMAX_M3_MSA_PREFILL"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
# a table's 2^20 tokens (MiniMax-M3's max_position_embeddings) in blocks of 128: the MSA indexer's limit
_MAX_BLOCKS = 8192
# the query heads a rank holds: MiniMax-M3's 64 over the TP size
_MAX_HEADS = 64
_PAGE_LIMIT = 2**31 - 1

_SELECTION = (
    f"Block c of a row (tokens {BLOCK_TOKENS} c .. {BLOCK_TOKENS} c + {BLOCK_TOKENS - 1} of its request) scores the "
    "largest index_q[r] . index_k over the block's tokens, its index keys index_k_cache[index_block_table[b, c]]; "
    f"the row keeps its own block p // {BLOCK_TOKENS} and the highest scoring of the blocks before it, "
    f"{TOPK_BLOCKS} in all (all of them where it has fewer), and attends their tokens up to p: softmax over "
    "q . k * k_scale * sm_scale, weights applied to v * v_scale, query head h on the one KV head. Token t of block c "
    "is token t % 16 of the 16-token page 16 e + (t % 128) // 16, e = block_table[b, c]: its key "
    "k_cache[page, 0, d // 16, t % 16, d % 16], its value v_cache[page, 0, 0, d, t % 16]. topk_ids holds the kept "
    "blocks, the row's own first, then -1; a row at p < 0 keeps none and outputs zeros. Where two float32 "
    "accumulations of two blocks' scores can rank them either way (within 2 * (head_dim + 1) * 2^-24 * |index_q[r]| "
    "* the larger key norm of each block), the choice between them is the kernel's."
)


# vLLM's tensors as they are: AITER's index scorer takes a dense index cache and query
_LAYOUTS = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

# the step's rows, the caches and the tables: n_index_blocks, n_pages and v_pages any size (the kernel reaches them
# through the tables), the table's width its own key (the kernels take it as a constant)
_AXES = {
    "n_rows": axis("Query rows of the segment.", 1, 65536, is_var=True),
    "batch": axis("Requests of the segment (padding requests included).", 1, 65536, is_var=True),
    "n_heads": axis("Query heads on this rank: MiniMax-M3's 64 over the TP size.", 1, _MAX_HEADS),
    "head_dim": axis("Width of a query, key, value and index head.", 128, 128),
    "max_blocks": axis(
        f"Columns of the block tables: vLLM's max_model_len in blocks of {BLOCK_TOKENS} tokens.",
        1,
        _MAX_BLOCKS,
        is_var=True,
    ),
    "n_pages": axis(
        "16-token pages of the key view: 16 a cache block.",
        16,
        _PAGE_LIMIT // 16 * 16,
        multiple_of=16,
        is_var=True,
        any_size=True,
    ),
    "v_pages": axis(
        "16-token pages of the value view: the key view's but the first 8.",
        8,
        _PAGE_LIMIT,
        multiple_of=8,
        is_var=True,
        any_size=True,
    ),
    "n_index_blocks": axis(
        f"{BLOCK_TOKENS}-token blocks of the index cache.", 1, 2**24, is_var=True, any_size=True
    ),
}

_CONTEXT_BLOCKS = "min(max_blocks, n_index_blocks // batch)"


def _inputs() -> dict:
    """The inputs both contracts take: the queries, the caches, the tables and the scales."""
    return {
        "q": TensorSpec(
            description="Each row's query per head, normed and RoPE'd.",
            shape=("n_rows", "n_heads", "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "index_q": TensorSpec(
            description="Each row's index query, normed and RoPE'd, in the index cache's e4m3.",
            shape=("n_rows", "head_dim"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "index_k_cache": TensorSpec(
            description=f"The index keys, {BLOCK_TOKENS} tokens a block.",
            shape=("n_index_blocks", BLOCK_TOKENS, "head_dim"),
            dtype=DTypeSpec(same_as_tensor="index_q"),
            distribution=_FINITE,
        ),
        "k_cache": TensorSpec(
            description="The key view of the KV cache: 16 tokens a page, a page's keys 16 features at a time.",
            shape=("n_pages", 1, 8, 16, 16),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "v_cache": TensorSpec(
            description="The value view of the KV cache: 16 tokens a page, each feature's 16 values together.",
            shape=("v_pages", 1, 1, "head_dim", 16),
            dtype=DTypeSpec(same_as_tensor="k_cache"),
            distribution=_FINITE,
        ),
        "index_block_table": TensorSpec(
            description="Each request's index-cache block of each context block (vLLM's index cache group).",
            shape=("batch", "max_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_index_blocks - 1"),
        ),
        "block_table": TensorSpec(
            description="Each request's KV-cache block of each context block (vLLM's main cache group).",
            shape=("batch", "max_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_pages // 16 - 1"),
        ),
        "k_scale": TensorSpec(
            description="The keys' dequantization scale.",
            shape=(1,),
            dtype=_FP32,
            distribution=LogUniformDistribution(log2_lo=-1, log2_hi=1),
        ),
        "v_scale": TensorSpec(
            description="The values' dequantization scale.",
            shape=(1,),
            dtype=_FP32,
            distribution=LogUniformDistribution(log2_lo=-1, log2_hi=1),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score; vLLM passes head_dim ** -0.5.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=128**-0.5,
        ),
    }


_OUTPUTS = {
    "out": TensorSpec(
        description="Each row's attention output per query head; zeros for a row at p < 0.",
        shape=("n_rows", "n_heads", "head_dim"),
        dtype=DTypeSpec(same_as_tensor="q"),
        # fp8 queries, keys, values and probabilities: about 26 dB on the drawn inputs
        error_bounds=ATTENTION_FP8_SNR,
    ),
    "topk_ids": TensorSpec(
        description=f"Each row's kept blocks, its own first, in any order after it, then -1 ({TOPK_BLOCKS} a row).",
        shape=("n_rows", TOPK_BLOCKS),
        dtype=_INT32,
        # equal as sets up to blocks float32 rounding cannot rank: the reference's check
        error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
}

MINIMAX_M3_MSA_DECODE = OpContract(
    contract_id="minimax_m3_msa_decode@1.0",
    description=(
        "MiniMax-M3's MSA attention for vLLM's decode rows (MiniMaxM3SparseAttention._run_attention's decode "
        "segment: a step's decodes, or its speculative verify rows): request b = r // query_len holds rows "
        "b * query_len .. b * query_len + query_len - 1, its new tokens, row r at position p = seq_lens[b] - "
        "query_len + r % query_len (seq_lens 0: vLLM's padding request, whose rows sit at p < 0). "
        + _SELECTION
    ),
    op_type="msa",
    axes=_AXES,
    attrs={
        "query_len": attr(
            "New tokens a request: 1, or 1 + the draft tokens of a speculative verify step.",
            1,
            2,
            3,
            4,
            default=1,
            param_name="query_len",
            abbrev="q",
        ),
    },
    constraints=("n_rows == batch * query_len", "v_pages == n_pages - 8"),
    inputs={
        **_inputs(),
        "seq_lens": TensorSpec(
            description=(
                "Each request's tokens, its new ones included; 0 for a padding request. Drawn as the 8K/1K serving's "
                "contexts: within the last 1024 tokens of the context blocks the index cache holds a request."
            ),
            shape=("batch",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=0,
                hi=f"max_blocks * {BLOCK_TOKENS}",
                draw_lo=f"max(query_len, {_CONTEXT_BLOCKS} * {BLOCK_TOKENS} - 1023)",
                draw_hi=f"max(query_len, {_CONTEXT_BLOCKS} * {BLOCK_TOKENS})",
            ),
        ),
    },
    outputs=_OUTPUTS,
    layout_variants=_LAYOUTS,
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MiniMaxM3MsaDecodeReference(),
    baseline=MiniMaxM3MsaDecodeBaseline(),
)

MINIMAX_M3_MSA_PREFILL = OpContract(
    contract_id="minimax_m3_msa_prefill@1.0",
    description=(
        "MiniMax-M3's MSA attention for vLLM's prefill rows (MiniMaxM3SparseAttention._run_attention's prefill "
        "segment): request b holds rows query_start[b] .. query_start[b + 1] - 1, its new tokens, the last of its "
        "seq_lens[b] tokens: row r at position p = seq_lens[b] - query_start[b + 1] + r, and seq_lens[b] is at least "
        "the request's rows. " + _SELECTION
    ),
    op_type="msa",
    axes={
        **_AXES,
        "n_starts": axis("Request boundaries: batch + 1.", 2, 65537, is_var=True),
    },
    constraints=(
        "n_starts == batch + 1",
        "batch <= n_rows",
        f"n_rows <= max_blocks * {BLOCK_TOKENS}",
        "v_pages == n_pages - 8",
    ),
    inputs={
        **_inputs(),
        "query_start": TensorSpec(
            description="Each request's first row, then n_rows (vLLM's prefill cu_seqlens_q).",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_rows"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each request's tokens, its new ones included: at least its rows. Drawn as n_rows, which every "
                "request's rows fit: one request, a new prompt."
            ),
            shape=("batch",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=1, hi=f"max_blocks * {BLOCK_TOKENS}", draw_lo="n_rows", draw_hi="n_rows"
            ),
        ),
    },
    outputs=_OUTPUTS,
    layout_variants=_LAYOUTS,
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MiniMaxM3MsaPrefillReference(),
    baseline=MiniMaxM3MsaPrefillBaseline(),
)

CONTRACTS = (MINIMAX_M3_MSA_DECODE, MINIMAX_M3_MSA_PREFILL)
