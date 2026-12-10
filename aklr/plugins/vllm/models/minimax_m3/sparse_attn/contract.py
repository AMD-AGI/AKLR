# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's block-sparse attention for prefill, as vLLM runs it on ROCm (``models/minimax_m3/amd/ops/
sparse_attn.py``'s ``minimax_m3_sparse_attn``, which ``MiniMaxM3SparseTritonImpl.forward`` calls on a step's
prefill rows): each query token attends the 128-token blocks of its sequence that the indexer selected for it,
read through the sequence's row of the block table from the paged fp8 KV cache, where each page holds a block's
keys and then its values. The indexer always selects the token's own block; a token that sees at most top-k
blocks selects all of them."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    CausalBlockTopkDistribution,
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.sparse_attn.baseline import MinimaxM3SparseAttnBaseline
from aklr.plugins.vllm.models.minimax_m3.sparse_attn.reference import MinimaxM3SparseAttnReference

__all__ = ["CONTRACTS", "MINIMAX_M3_SPARSE_ATTN"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
_ROWS = ("n_tokens", "n_heads", "head_dim")

MINIMAX_M3_SPARSE_ATTN = OpContract(
    contract_id="minimax_m3_sparse_attn@1.0",
    description=(
        "MiniMax-M3's block-sparse GQA attention over a step's prefill tokens, every sequence's back to back: "
        "sequence s owns query rows cu_seqlens[s]:cu_seqlens[s + 1], holds seq_lens[s] tokens of which those "
        "rows are the last, and reads block b of its tokens (positions page_size * b .. page_size * b + "
        "page_size - 1) from page block_table[s, b] of kv_cache, whose position j holds the key in its first "
        "head_dim values and the value in the rest. Row i of the sequence sits at position "
        "p = seq_lens[s] - (cu_seqlens[s + 1] - cu_seqlens[s]) + i. For KV head g, the row's blocks are its "
        "entries of topk_indices[g, row]: its valid entries first, distinct, then -1. A key is visible to the "
        "row when its position is at most p (and below seq_lens[s]). Query head h attends with KV head "
        "h // (n_heads / n_kv_heads): softmax over the visible keys of q . (k * k_scale) * sm_scale, weights "
        "applied to v * v_scale; a row that sees no key outputs 0. max_query_len is at least every sequence's "
        "query rows."
    ),
    op_type="sparse_attn",
    axes={
        "n_tokens": axis(
            "Query rows, every sequence's back to back.", 1, 1 << 20, is_var=True, any_size=True
        ),
        "n_seqs": axis("Sequences.", 1, 4096, is_var=True, any_size=True),
        "n_offsets": axis("Sequence offsets: sequences + 1.", 2, 4097, is_var=True, any_size=True),
        "n_pages": axis("Pages of the KV cache.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_blocks": axis(
            "Blocks a sequence's row of the block table holds.", 1, 2**20, is_var=True, any_size=True
        ),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "n_kv_heads": axis("KV heads on this rank.", 1, 16),
        "head_dim": axis("Dims of a query, key and value head.", 128, 128),
        "kv_dim": derived_axis("A page position's key and value dims.", "2 * head_dim"),
        "page_size": axis("Tokens of a block, and positions of a page.", 128, 128),
        "topk": axis("Entries of a row's top-k list.", 1, 64),
    },
    constraints=(
        "n_offsets == n_seqs + 1",
        "n_heads % n_kv_heads == 0",
        "n_seqs <= n_tokens",
        # a sequence's tokens fit its row of the block table: the query rows of the largest
        "n_tokens <= max_blocks * page_size",
    ),
    inputs={
        "q": TensorSpec(
            description="Each row's query, per query head.",
            shape=_ROWS,
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "kv_cache": TensorSpec(
            description="This layer's paged KV cache: per page and KV head, each position's key then value.",
            shape=("n_pages", "n_kv_heads", "page_size", "kv_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
        ),
        "topk_indices": TensorSpec(
            description=(
                "Each KV head's selected blocks per row: valid entries first, distinct, then -1. Drawn as one "
                "sequence's, row r at position r: its own block and earlier ones, which a row's neighbours mostly "
                "share, as the indexer selects them."
            ),
            shape=("n_kv_heads", "n_tokens", "topk"),
            dtype=_INT32,
            distribution=CausalBlockTopkDistribution(hi="max_blocks - 1", block_size=128),
        ),
        "block_table": TensorSpec(
            description="Each sequence's page per block.",
            shape=("n_seqs", "max_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_pages - 1"),
        ),
        "cu_seqlens": TensorSpec(
            description="Where each sequence's query rows start, then where the last ends.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each sequence's tokens: its prefix (computed in earlier steps) and its query rows. Drawn at least "
                "n_tokens, so that row r of the draw sits at position r or later and sees every block "
                "topk_indices names for it."
            ),
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="n_tokens", hi="max_blocks * page_size"),
        ),
        "k_scale": TensorSpec(
            description="The keys' dequantization scale.",
            shape=(1,),
            dtype=_FLOAT32,
            distribution=LogUniformDistribution(log2_lo=-2, log2_hi=2),
        ),
        "v_scale": TensorSpec(
            description="The values' dequantization scale.",
            shape=(1,),
            dtype=_FLOAT32,
            distribution=LogUniformDistribution(log2_lo=-2, log2_hi=2),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score; vLLM passes head_dim ** -0.5.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=128**-0.5,
        ),
        "max_query_len": ScalarSpec(
            description="At least every sequence's query rows (vLLM's max_query_len).",
            dtype=DType.INT32,
            interval=(1, 2**31 - 1),
            default=1,
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each row's attention output per query head.",
            shape=_ROWS,
            dtype=DTypeSpec(same_as_tensor="q"),
            # vLLM's kernel rounds the dequantized keys and values and the softmax weights to bf16
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=MinimaxM3SparseAttnReference(),
    baseline=MinimaxM3SparseAttnBaseline(),
)

CONTRACTS = (MINIMAX_M3_SPARSE_ATTN,)
