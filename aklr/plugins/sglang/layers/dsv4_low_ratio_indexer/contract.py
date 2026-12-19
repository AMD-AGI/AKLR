# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's DeepSeek-V4.1 low-ratio indexer layers at a DSpark target verify on HIP
(``low_ratio_index_topk_hip_decode`` in ``srt/layers/attention/dsv4/low_ratio_backend_hip.py`` on a
page-8 index-K pool), one op per branch the layer takes: the candidate-source layer (the FP4 MQA logits
over the whole context, the candidate blocks it publishes and its top-k), a plain layer (the logits over
the whole context and its top-k) and a candidate-consumer layer (the logits of the published candidate
blocks only and the top-k among them)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, IntRangeDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.baseline import (
    Dsv4IndexerPlainVerifyBaseline,
    Dsv4IndexerReindexVerifyBaseline,
    Dsv4IndexerSourceVerifyBaseline,
)
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.reference import (
    Dsv4IndexerPlainVerifyReference,
    Dsv4IndexerReindexVerifyReference,
    Dsv4IndexerSourceVerifyReference,
)

__all__ = [
    "CONTRACTS",
    "DSV4_INDEXER_PLAIN_VERIFY",
    "DSV4_INDEXER_REINDEX_VERIFY",
    "DSV4_INDEXER_SOURCE_VERIFY",
]

_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
# E8M0 exponents 2^-7 .. 2^7: every logit stays finite in float32
_E8M0 = IntRangeDistribution(lo=120, hi=134)
_BYTES = IntRangeDistribution(lo=0, hi=255)
_OP_TYPE = "dsv4_low_ratio_indexer"

_TABLE_COLUMNS_DOC = (
    "Page-table columns of SGLang's row-group workspace, one width for the server's life: the larger of "
    "rowgroup_table_columns(context_len, 1, 64) and the indexer page table's own width (64-slot pages of "
    "req_to_token's row, context_len plus its headroom) bucketed to 64, each + 4; 16452 at the default "
    "context_len 1048576 with DSpark on 256-token pages, 16388 without headroom."
)
_VERIFY_ROWS_DOC = (
    "Rows come in sequences of rows_per_seq consecutive verify rows; every row of a sequence reads the "
    "page_table row of its first row, and row i of a sequence sees L - (rows_per_seq - 1 - i) keys, "
    "L = seq_lens at its last row (the other rows' seq_lens are not read). Key t of a row is slot t % 64 "
    "of pool page page_table[first row, t // 64]. "
)
_LOGITS_DOC = (
    "q, a key and their scales are e2m1 (low nibble first) times 2^(e - 127) per 32 dims. logit[r, t] = "
    "sum_h weights[r, h] * relu(q[r, h] . key[t]). "
)
_ROWS_PER_SEQ = attr(
    "Verify rows of a sequence: a DSpark step's draft tokens + 1.", 6, param_name="rows_per_seq"
)

_QUERY_INPUTS = {
    "q_fp4": TensorSpec(
        description="Each row's indexer query: [row, head, 64] bytes, two e2m1 dims a byte, low nibble first.",
        shape=("n_rows", "n_heads", 64),
        dtype=_UINT8,
        distribution=_BYTES,
    ),
    "q_scale": TensorSpec(
        description=(
            "The query's E8M0 exponents: chunk c (dims 32c .. 32c + 31) of head h at [row, 0, c, h % 16, h // 16]."
        ),
        shape=("n_rows", 1, 4, 16, 4),
        dtype=_UINT8,
        distribution=_E8M0,
    ),
    "weights": TensorSpec(
        description="Each row's head weights, already scaled.",
        shape=("n_rows", "n_heads"),
        dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
        distribution=FiniteDistribution(),
    ),
    "k_payload": TensorSpec(
        description=(
            "The index-K pool, 4096 bytes a 64-slot page: slot 8s + t of a page (t < 8) in its 8-slot "
            "page s at byte 512 s, chunk c's byte i (dims 32c + 2i, 32c + 2i + 1) at "
            "((t % 4) * 4 + c) * 32 + (t // 4) * 16 + i."
        ),
        shape=("n_pages", 4096),
        dtype=_UINT8,
        distribution=_BYTES,
    ),
    "k_scale": TensorSpec(
        description="The pool's E8M0 exponents, 256 a page: slot 8s + t, chunk c at byte 32 s + 8 c + t.",
        shape=("n_pages", 256),
        dtype=_UINT8,
        distribution=_E8M0,
    ),
}
_VERIFY_TABLE_INPUTS = {
    "page_table": TensorSpec(
        description="Each row's pool pages; a sequence's rows read its first row's.",
        shape=("n_rows", "table_columns"),
        dtype=_INT32,
        distribution=IntRangeDistribution(lo="0", hi="n_pages - 1", distinct=True),
    ),
    "seq_lens": TensorSpec(
        description="Keys of each row; read at a sequence's last row only.",
        shape=("n_rows",),
        dtype=_INT32,
        distribution=IntRangeDistribution(lo="6", hi="64 * (table_columns - 4)"),
    ),
}
_SELECTION_OUTPUTS = {
    "page_indices": TensorSpec(
        description="Pool slots of each row's selected keys, -1 padded.",
        shape=("n_rows", "topk"),
        dtype=_INT32,
        error_bounds=_EXACT,
    ),
    "raw_indices": TensorSpec(
        description="Each row's selected keys, -1 padded.",
        shape=("n_rows", "topk"),
        dtype=_INT32,
        error_bounds=_EXACT,
    ),
}
_VERIFY_AXES = {
    "n_rows": axis("Verify rows: rows_per_seq a sequence.", 1, 65536, is_var=True),
    "n_heads": axis("Indexer heads.", 16, 64, multiple_of=16),
    "n_pages": axis("64-slot pages of the index-K pool.", 1, 1 << 24, is_var=True, any_size=True),
    "table_columns": axis(_TABLE_COLUMNS_DOC, 260, 1 << 20),
    "topk": axis("Keys selected per row.", 1, 2048),
}
_ROW_MAJOR = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})
# ties at the cut and the order of a row are the kernel's choice (the reference's check)
_BOUNDED = CompareSpec(determinism=DeterminismLevel.BOUNDED)

DSV4_INDEXER_SOURCE_VERIFY = OpContract(
    contract_id="dsv4_indexer_source_verify@1.0",
    description=(
        "DeepSeek-V4.1's candidate-source indexer layer at a DSpark target verify on a page-8 index-K pool. "
        + _VERIFY_ROWS_DOC
        + _LOGITS_DOC
        + "raw_indices: each row's topk best keys (all its keys when it has at most topk), page_indices their "
        "slots page * 64 + t % 64, valid entries first in any order, -1 after. candidate_ids: the topk_blocks "
        "8-key blocks of the row with the highest maximum logit, its newest block always among them (every "
        "block when it has at most topk_blocks), in any order, -1 after; candidate_lens = min(blocks, "
        "topk_blocks) * 8."
    ),
    op_type=_OP_TYPE,
    axes={**_VERIFY_AXES, "topk_blocks": axis("Candidate blocks published per row.", 1, 8192)},
    attrs={"rows_per_seq": _ROWS_PER_SEQ},
    constraints=(
        "n_rows % rows_per_seq == 0",
        "n_pages >= table_columns",
        # the context reaches past the candidate cap: level two runs on the candidate blocks
        "topk_blocks * 8 < 64 * (table_columns - 4)",
        "topk <= topk_blocks * 8",
    ),
    inputs={**_QUERY_INPUTS, **_VERIFY_TABLE_INPUTS},
    outputs={
        **_SELECTION_OUTPUTS,
        "candidate_ids": TensorSpec(
            description="Each row's candidate 8-key blocks, -1 padded.",
            shape=("n_rows", "topk_blocks"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "candidate_lens": TensorSpec(
            description="Each row's candidate width: min(blocks, topk_blocks) * 8.",
            shape=("n_rows",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=_ROW_MAJOR,
    compare=_BOUNDED,
    reference=Dsv4IndexerSourceVerifyReference(),
    baseline=Dsv4IndexerSourceVerifyBaseline(),
)

DSV4_INDEXER_PLAIN_VERIFY = OpContract(
    contract_id="dsv4_indexer_plain_verify@1.0",
    description=(
        "DeepSeek-V4.1's plain indexer layer (one that neither publishes nor reads candidate blocks, or any "
        "layer while every row fits the candidate cap) at a DSpark target verify on a page-8 index-K pool. "
        + _VERIFY_ROWS_DOC
        + _LOGITS_DOC
        + "raw_indices: each row's topk best keys (all its keys when it has at most topk), page_indices their "
        "slots page * 64 + t % 64, valid entries first in any order, -1 after."
    ),
    op_type=_OP_TYPE,
    axes=_VERIFY_AXES,
    attrs={"rows_per_seq": _ROWS_PER_SEQ},
    constraints=("n_rows % rows_per_seq == 0", "n_pages >= table_columns"),
    inputs={**_QUERY_INPUTS, **_VERIFY_TABLE_INPUTS},
    outputs=_SELECTION_OUTPUTS,
    layout_variants=_ROW_MAJOR,
    compare=_BOUNDED,
    reference=Dsv4IndexerPlainVerifyReference(),
    baseline=Dsv4IndexerPlainVerifyBaseline(),
)

DSV4_INDEXER_REINDEX_VERIFY = OpContract(
    contract_id="dsv4_indexer_reindex_verify@1.0",
    description=(
        "DeepSeek-V4.1's candidate-consumer indexer layer at a DSpark target verify on a page-8 index-K pool: "
        "the top-k among the candidate blocks the candidate-source layer published, as SGLang's page-8 "
        "candidate table holds them. Column c of row r's compact row (c < cand_lens[r]) is key "
        "cand_ids[r, c // 8] * 8 + c % 8, read from slot c % 8 of the pool's 8-slot page cand_pages[r, c // 8] "
        "(8-slot page p: slots 8 (p % 8) .. 8 (p % 8) + 7 of 64-slot page p // 8). "
        + _LOGITS_DOC
        + "The topk best columns of the compact row (all of them when it has at most topk), each mapped to its "
        "key t; a key at or past seq_lens[r] is dropped. raw_indices: the kept keys, page_indices their slots "
        "page_table[r, t // 64] * 64 + t % 64, valid entries first in any order, -1 after."
    ),
    op_type=_OP_TYPE,
    axes={
        "n_rows": axis("Verify rows, each scored on its own candidate blocks.", 1, 65536, is_var=True),
        "n_heads": axis("Indexer heads.", 16, 64, multiple_of=16),
        "n_pages": axis("64-slot pages of the index-K pool.", 1, 1 << 24, is_var=True, any_size=True),
        "page_columns": axis(
            "Columns of the rows' page table (the batch's longest row in 64-slot pages, or more).",
            1,
            1 << 20,
            is_var=True,
            any_size=True,
        ),
        "topk": axis("Keys selected per row.", 1, 2048),
        "topk_blocks": axis("Candidate blocks of a row: the compact row's width / 8.", 1, 8192),
    },
    constraints=(
        "n_pages >= page_columns",
        "topk_blocks <= 8 * page_columns",
        "topk <= topk_blocks * 8",
    ),
    inputs={
        **_QUERY_INPUTS,
        "cand_ids": TensorSpec(
            description="Each row's candidate 8-key blocks, the newest (partial) one last among the valid ones.",
            shape=("n_rows", "topk_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="8 * page_columns - 1", distinct=True),
        ),
        "cand_pages": TensorSpec(
            description="The pool's 8-slot page of each candidate block.",
            shape=("n_rows", "topk_blocks"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="8 * n_pages - 1"),
        ),
        "cand_lens": TensorSpec(
            description="The reachable columns of each row's compact row.",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="1", hi="topk_blocks * 8"),
        ),
        "page_table": TensorSpec(
            description="Each row's 64-slot pool pages.",
            shape=("n_rows", "page_columns"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="n_pages - 1", distinct=True),
        ),
        "seq_lens": TensorSpec(
            description="Keys of each row.",
            shape=("n_rows",),
            dtype=_INT32,
            # every candidate key reachable: the drop past seq_lens is the route's, not exercised here
            distribution=IntRangeDistribution(lo="64 * page_columns", hi="64 * page_columns"),
        ),
    },
    outputs=_SELECTION_OUTPUTS,
    layout_variants=_ROW_MAJOR,
    compare=_BOUNDED,
    reference=Dsv4IndexerReindexVerifyReference(),
    baseline=Dsv4IndexerReindexVerifyBaseline(),
)

CONTRACTS = (DSV4_INDEXER_SOURCE_VERIFY, DSV4_INDEXER_PLAIN_VERIFY, DSV4_INDEXER_REINDEX_VERIFY)
