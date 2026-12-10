# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's lightning indexer for prefill, its score step, as vLLM runs it on ROCm (``models/minimax_m3/amd/ops/
index_topk.py``'s ``minimax_m3_index_score``, which ``MiniMaxM3IndexerTritonImpl.forward`` calls on a step's prefill
rows): each query token's index query against the index keys of its sequence, read through the sequence's row of
the block table from the paged bf16 index-K cache, the max of the visible dot products kept per 128-token block.
The top-k step that follows picks each token's blocks from these scores."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
)
from aklr.plugins.vllm.models.minimax_m3.index_score.baseline import MinimaxM3IndexScoreBaseline
from aklr.plugins.vllm.models.minimax_m3.index_score.reference import MinimaxM3IndexScoreReference

__all__ = ["CONTRACTS", "MINIMAX_M3_INDEX_SCORE"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))

MINIMAX_M3_INDEX_SCORE = OpContract(
    contract_id="minimax_m3_index_score@1.0",
    description=(
        "MiniMax-M3's indexer block scores over a step's prefill tokens, every sequence's back to back: sequence s "
        "owns query rows cu_seqlens[s]:cu_seqlens[s + 1], holds seq_lens[s] tokens of which those rows are the "
        "last, and reads the index keys of block b of its tokens (positions page_size * b .. page_size * b + "
        "page_size - 1) from page block_table[s, b] of index_cache. Row i of the sequence sits at position "
        "p = seq_lens[s] - (cu_seqlens[s + 1] - cu_seqlens[s]) + i and sees the keys at positions up to p. "
        "score[h, row, b] is the max of q[row, h] . k over the keys of block b the row sees, in float32; -inf "
        "where it sees none, for every b below score_blocks. max_query_len is at least every sequence's query rows."
    ),
    op_type="index_score",
    axes={
        "n_tokens": axis(
            "Query rows, every sequence's back to back.", 1, 1 << 20, is_var=True, any_size=True
        ),
        "n_seqs": axis("Sequences.", 1, 4096, is_var=True, any_size=True),
        "n_offsets": axis("Sequence offsets: sequences + 1.", 2, 4097, is_var=True, any_size=True),
        "n_pages": axis("Pages of the index-K cache.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_blocks": axis(
            "Blocks a sequence's row of the block table holds.", 1, 2**20, is_var=True, any_size=True
        ),
        "score_blocks": axis(
            "Blocks a row of the score holds: at least the longest sequence's.",
            1,
            2**20,
            is_var=True,
            any_size=True,
        ),
        "n_heads": axis("Index heads on this rank.", 1, 16),
        "head_dim": axis("Dims of an index query and key.", 128, 128),
        "page_size": axis("Tokens of a block, and positions of a page.", 128, 128),
    },
    constraints=(
        "n_offsets == n_seqs + 1",
        "n_seqs <= n_tokens",
        "score_blocks <= max_blocks",
        # a sequence's tokens fit its row of the score: the query rows of the largest
        "n_tokens <= score_blocks * page_size",
    ),
    inputs={
        "q": TensorSpec(
            description="Each row's index query, per index head.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "index_cache": TensorSpec(
            description="This layer's paged index-K cache: per page, each position's key, shared by the heads.",
            shape=("n_pages", "page_size", "head_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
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
                "n_tokens, so that every sequence holds its query rows."
            ),
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="n_tokens", hi="score_blocks * page_size"),
        ),
        "max_query_len": ScalarSpec(
            description="At least every sequence's query rows (vLLM's max_query_len).",
            dtype=DType.INT32,
            interval=(1, 2**31 - 1),
            default=1,
        ),
    },
    outputs={
        "score": TensorSpec(
            description="Each index head's block scores per row.",
            shape=("n_heads", "n_tokens", "score_blocks"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # bf16 products summed in float32: a GEMM's to bf16 inputs
            error_bounds=SqnrBound(min_sqnr_db=45.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=MinimaxM3IndexScoreReference(),
    baseline=MinimaxM3IndexScoreBaseline(),
)

CONTRACTS = (MINIMAX_M3_INDEX_SCORE,)
