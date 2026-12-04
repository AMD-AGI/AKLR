# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's DeepSeek-V4.1 candidate-source indexer layer at a DSpark target verify on HIP
(``low_ratio_index_topk_hip_decode`` in ``srt/layers/attention/dsv4/low_ratio_backend_hip.py``, its
candidate-source branch on a page-8 index-K pool): the FP4 MQA logits over the whole context, the
candidate blocks the layer publishes, and the top-k positions and pool slots of every verify row."""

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
from aklr.plugins.sglang.layers.dsv4_indexer_source.baseline import Dsv4IndexerSourceVerifyBaseline
from aklr.plugins.sglang.layers.dsv4_indexer_source.reference import Dsv4IndexerSourceVerifyReference

__all__ = ["CONTRACTS", "DSV4_INDEXER_SOURCE_VERIFY"]

_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
# E8M0 exponents 2^-7 .. 2^7: every logit stays finite in float32
_E8M0 = IntRangeDistribution(lo=120, hi=134)
_BYTES = IntRangeDistribution(lo=0, hi=255)

DSV4_INDEXER_SOURCE_VERIFY = OpContract(
    contract_id="dsv4_indexer_source_verify@1.0",
    description=(
        "DeepSeek-V4.1's candidate-source indexer layer at a DSpark target verify on a page-8 index-K "
        "pool. Rows come in sequences of rows_per_seq consecutive verify rows; every row of a sequence "
        "reads the page_table row of its first row, and row i of a sequence sees L - (rows_per_seq - 1 - i) "
        "keys, L = seq_lens at its last row (the other rows' seq_lens are not read). Key t of a row is "
        "slot t % 64 of pool page page_table[first row, t // 64]. q, a key and their scales are e2m1 "
        "(low nibble first) times 2^(e - 127) per 32 dims. logit[r, t] = sum_h weights[r, h] * relu(q[r, h] "
        ". key[t]). raw_indices: each row's topk best keys (all its keys when it has at most topk), "
        "page_indices their slots page * 64 + t % 64, valid entries first in any order, -1 after. "
        "candidate_ids: the topk_blocks 8-key blocks of the row with the highest maximum logit, its "
        "newest block always among them (every block when it has at most topk_blocks), in any order, "
        "-1 after; candidate_lens = min(blocks, topk_blocks) * 8."
    ),
    op_type="dsv4_indexer_source",
    axes={
        "n_rows": axis("Verify rows: rows_per_seq a sequence.", 1, 65536, is_var=True),
        "n_heads": axis("Indexer heads.", 16, 64, multiple_of=16),
        "n_pages": axis("64-slot pages of the index-K pool.", 1, 1 << 24, is_var=True, any_size=True),
        "table_columns": axis(
            "Page-table columns of SGLang's row-group workspace: (context pages, bucketed to 64) + 4.",
            260,
            1 << 20,
        ),
        "topk": axis("Keys selected per row.", 1, 2048),
        "topk_blocks": axis("Candidate blocks published per row.", 1, 8192),
    },
    attrs={
        "rows_per_seq": attr(
            "Verify rows of a sequence: a DSpark step's draft tokens + 1.", 6, param_name="rows_per_seq"
        ),
    },
    constraints=(
        "n_rows % rows_per_seq == 0",
        "n_pages >= table_columns",
        # the context reaches past the candidate cap: level two runs on the candidate blocks
        "topk_blocks * 8 < 64 * (table_columns - 4)",
        "topk <= topk_blocks * 8",
    ),
    inputs={
        "q_fp4": TensorSpec(
            description=(
                "Each row's indexer query: [row, head, 64] bytes, two e2m1 dims a byte, low nibble first."
            ),
            shape=("n_rows", "n_heads", 64),
            dtype=_UINT8,
            distribution=_BYTES,
        ),
        "q_scale": TensorSpec(
            description=(
                "The query's E8M0 exponents: chunk c (dims 32c .. 32c + 31) of head h at "
                "[row, 0, c, h % 16, h // 16]."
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
    },
    outputs={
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
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # ties at the cut and the order of a row are the kernel's choice (the reference's check)
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=Dsv4IndexerSourceVerifyReference(),
    baseline=Dsv4IndexerSourceVerifyBaseline(),
)

CONTRACTS = (DSV4_INDEXER_SOURCE_VERIFY,)
