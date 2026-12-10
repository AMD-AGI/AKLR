# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LeadingFiniteDistribution,
    PackedRequestRowsDistribution,
    SharedPageRowsDistribution,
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
from aklr.plugins.sglang.layers.qsa_indexer.baseline import (
    QsaIndexerDecodeTopkBaseline,
    QsaIndexerPrefillTopkBaseline,
)
from aklr.plugins.sglang.layers.qsa_indexer.reference import (
    BLOCK_TOPK,
    EXPANDED_WIDTH,
    QsaIndexerTopkReference,
)

__all__ = ["CONTRACTS", "QSA_INDEXER_DECODE_TOPK", "QSA_INDEXER_PREFILL_TOPK"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# sglang pads q's heads with zeros (to 8 for its TileLang decode kernel) and scores every head it is given
_Q = LeadingFiniteDistribution(filled="n_index_heads", dim=1)
# compressed keys of a sequence: 2^20 tokens at four tokens a block
_BLOCK_LIMIT = 2**18
_SELECTION = (
    "score[r, c] = sum over the first n_index_heads heads h of relu(q[r, h] . k[c]); a row of at most "
    f"{BLOCK_TOPK} candidate blocks keeps all of them, a longer row the {BLOCK_TOPK} highest. out of width "
    f"{BLOCK_TOPK} holds the blocks (the row's candidate index), out of width {EXPANDED_WIDTH} each block b's "
    "tokens 4b..4b+3 below seq_lens, then the causal tail tokens (positions+1)//4*4 .. positions below seq_lens. "
    "Valid entries first, in any order, then -1. Where two float32 accumulations can rank two blocks either way "
    "(scores within 2 * (head_dim + n_index_heads) * 2^-24 * (|k_a| + |k_b|) * sum_h |q[r, h]|), the choice "
    "between them is the kernel's."
)
_INDEX_HEADS = {
    "n_index_heads": attr(
        "The indexer's query heads: q's first heads, the rest zeros.", 4, param_name="n_index_heads"
    ),
}
_OUT = {
    "out": TensorSpec(
        description="The selection: blocks (width 512) or tokens (width 2051), then -1.",
        shape=("n_rows", "out_width"),
        dtype=_INT32,
        # equal as sets up to blocks whose scores float32 rounding cannot rank: the reference's check
        error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
}

QSA_INDEXER_DECODE_TOPK = OpContract(
    contract_id="qsa_indexer_decode_topk@1.0",
    description=(
        "sglang's QSA indexer selection for paged decode rows (QSAIndexer.select_decode_tokens: decode, "
        "target_verify and draft_extend): row r's candidates are its first lengths[r] compressed blocks, block c "
        "the key at page_table[r, c // page_size] row c % page_size of k_cache. " + _SELECTION
    ),
    op_type="qsa_indexer",
    axes={
        "n_rows": axis(
            "Query rows: one a request in decode, one a draft token in verify.", 1, 65536, is_var=True
        ),
        "q_heads": axis("Heads of q: the index heads, padded to 8 for sglang's TileLang kernel.", 4, 16),
        "head_dim": axis("Values a head.", 128, 128),
        "n_pages": axis("Pages of the compressed key cache.", 1, 2**24, is_var=True, any_size=True),
        "page_size": axis("Compressed blocks a page: 64 tokens at four tokens a block.", 16, 16),
        "max_pages": axis("Page-table width.", 1, _BLOCK_LIMIT // 16, is_var=True, any_size=True),
        "out_width": axis("512: block indices; 2051: token indices.", 512, 2051),
    },
    attrs=_INDEX_HEADS,
    constraints=(
        "out_width == 512 or out_width == 2051",
        "max_pages <= n_pages",
        "q_heads >= n_index_heads",
    ),
    inputs={
        "q": TensorSpec(
            description="Each row's index query per head, normed and RoPE'd; zeros past the index heads.",
            shape=("n_rows", "q_heads", "head_dim"),
            dtype=_BF16,
            distribution=_Q,
        ),
        "k_cache": TensorSpec(
            description="This layer's compressed keys: a page per 64 tokens, a key per 4 tokens.",
            shape=("n_pages", "page_size", 1, "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "page_table": TensorSpec(
            description=(
                "Each row's pages in context order, any page past its length (stale, unread); drawn as verify "
                "rows, four a request sharing its row of distinct pages."
            ),
            shape=("n_rows", "max_pages"),
            dtype=_INT32,
            distribution=SharedPageRowsDistribution(lo=0, hi="n_pages - 1", group=4),
        ),
        "lengths": TensorSpec(
            description=(
                "Each row's compressed blocks: its sequence length // 4, 0 for a padding row; drawn as long "
                "contexts, at least half the table."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=0,
                hi="max_pages * page_size",
                draw_lo="max_pages * page_size // 2",
                draw_hi="max_pages * page_size",
            ),
        ),
        "positions": TensorSpec(
            description="Each row's logical position: its token's index in the sequence.",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=0, hi="max_pages * page_size * 4 + 2"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each row's sequence length: tokens at or past it are not selected. Drawn past every candidate "
                "block's tokens, as sglang holds it."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=0,
                hi="max_pages * page_size * 4 + 3",
                draw_lo="max_pages * page_size * 4",
                draw_hi="max_pages * page_size * 4 + 3",
            ),
        ),
    },
    outputs=_OUT,
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=QsaIndexerTopkReference(),
    baseline=QsaIndexerDecodeTopkBaseline(),
)

QSA_INDEXER_PREFILL_TOPK = OpContract(
    contract_id="qsa_indexer_prefill_topk@1.0",
    description=(
        "sglang's QSA indexer selection for packed prefill rows (QSAIndexer.select_prefill_tokens): row r's "
        "candidates are keys row_starts[r] .. row_ends[r] - 1, the first max_row_keys of them, indexed from "
        "row_starts[r]. " + _SELECTION
    ),
    op_type="qsa_indexer",
    axes={
        "n_rows": axis("Query rows: the new tokens of the batch.", 1, 2**20, is_var=True, any_size=True),
        "q_heads": axis("Heads of q: the index heads.", 4, 16),
        "head_dim": axis("Values a head.", 128, 128),
        "n_keys": axis(
            "Compressed keys of the batch, packed by request.", 1, 2**24, is_var=True, any_size=True
        ),
        "out_width": axis("Token indices a row.", EXPANDED_WIDTH, EXPANDED_WIDTH),
    },
    attrs=_INDEX_HEADS,
    constraints=("q_heads >= n_index_heads",),
    inputs={
        "q": TensorSpec(
            description="Each row's index query per head, normed and RoPE'd; zeros past the index heads.",
            shape=("n_rows", "q_heads", "head_dim"),
            dtype=_BF16,
            distribution=_Q,
        ),
        "keys": TensorSpec(
            description="The batch's compressed keys, each request's in order.",
            shape=("n_keys", 1, "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        # the four drawn together: a new prompt's tokens, then the last tokens of a long sequence
        "row_starts": TensorSpec(
            description="Each row's first key: its request's first.",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=PackedRequestRowsDistribution(field="row_starts", keys="n_keys"),
        ),
        "row_ends": TensorSpec(
            description=(
                "Each row's end key (exclusive): the blocks its position completes; a row ending before its "
                "start has no key."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=PackedRequestRowsDistribution(field="row_ends", keys="n_keys"),
        ),
        "positions": TensorSpec(
            description="Each row's logical position: its token's index in its request's sequence.",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT64, DType.INT32)),
            distribution=PackedRequestRowsDistribution(field="positions", keys="n_keys"),
        ),
        "seq_lens": TensorSpec(
            description="Each row's request's sequence length: tokens at or past it are not selected.",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=PackedRequestRowsDistribution(field="seq_lens", keys="n_keys"),
        ),
        "max_row_keys": ScalarSpec(
            description=(
                "The keys a row reads at most, sglang's longest request's count: a row of more candidates "
                "selects among its first max_row_keys. By default a 256k-token context's."
            ),
            dtype=DType.INT32,
            interval=(1, _BLOCK_LIMIT),
            default=_BLOCK_LIMIT // 4,
        ),
    },
    outputs=_OUT,
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=QsaIndexerTopkReference(),
    baseline=QsaIndexerPrefillTopkBaseline(),
)

CONTRACTS = (QSA_INDEXER_DECODE_TOPK, QSA_INDEXER_PREFILL_TOPK)
