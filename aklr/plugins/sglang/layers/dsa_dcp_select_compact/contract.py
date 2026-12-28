# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang's DCP sparse-attention top-k tail on one rank as one launch: the union of sglang's
``dcp_global_slots_kernel`` (a rank's share of the global top-k, exact radix select) and its
``_localize_compact_kernel`` (this rank's slots compacted to the front, with their count)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, IntRangeDistribution, ToleranceBound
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
from aklr.plugins.sglang.layers.dsa_dcp_select_compact.baseline import DsaDcpSelectCompactBaseline
from aklr.plugins.sglang.layers.dsa_dcp_select_compact.reference import DsaDcpSelectCompactReference

__all__ = ["CONTRACTS", "DSA_DCP_SELECT_COMPACT"]

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
# slots and counts are integers: every one exact
_EXACT = ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0)


DSA_DCP_SELECT_COMPACT = OpContract(
    contract_id="dsa_dcp_select_compact@1.0",
    description=(
        "SGLang's DCP top-k tail on one rank (srt/layers/attention/dsa/dsa_dcp_sharded_hip.py's "
        "DcpTopKHip over dcp_topk_hip.cuh's dcp_global_slots_kernel<8> and dsa_dcp_sharded.py's "
        "dcp_localize_compact), one launch in place of two. scores is the all-gather output viewed rank-major "
        "[world, n_rows, topk]: rank r's local top-k candidate scores of each row (valid candidates are the first "
        "min((global_lens[row] + world - 1 - r) // world, topk) of rank r's row; the rest are ignored). positions is "
        "this rank's candidate global position of each row (e <= local top-k index; read only for winners that are "
        "this rank's candidates). The global top-k is the topk largest valid keys over all ranks (float32 order, NaN "
        "below -inf); ties at the threshold are taken in sglang's thread order: keys ordered by "
        "(candidate_index % 1024, candidate_index // 1024) where candidate c = r * topk + e is rank r's candidate "
        "e. The selected winners are emitted in that thread order, all keys above the threshold first, then the "
        "threshold ties; this rank's winners are those whose candidate rank is this rank and whose widened slot "
        "page_table[row, p // span] * span + p % span (span = page_size * world, p = positions[row, e]) is rank's "
        "(widened % world == rank), written compacted to the front as widened // world, -1 after them, with counts."
    ),
    op_type="dsa_dcp_select_compact",
    axes={
        "n_rows": axis("Rows of the decode or verify step.", 1, 65536, is_var=True),
        "n_pages": axis("Pages of a row's page table.", 1, 65536, is_var=True, any_size=True),
        "world": axis("Ranks of the DCP group.", 2, 8),
        "topk": axis("Candidates of a row each rank brings (sglang's index top-k).", 2048, 2048),
    },
    attrs={
        "page_size": attr(
            "KV rows a page holds (gfx950's physical page size).", 64, default=64, param_name="page_size"
        ),
    },
    inputs={
        "scores": TensorSpec(
            description="Every rank's local top-k candidate scores of each row, rank-major (the DCP all-gather).",
            shape=("world", "n_rows", "topk"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "positions": TensorSpec(
            description=(
                "This rank's global positions of its candidates (the indexer's top-k positions); read for this "
                "rank's winning candidates only."
            ),
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="world * page_size * n_pages - 1"),
        ),
        "global_lens": TensorSpec(
            description="Each row's global context length: this rank's valid candidates are ceil((len - rank)/world).",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="world * topk"),
        ),
        "page_table": TensorSpec(
            description="Each row's physical page ids of this rank's page table.",
            shape=("n_rows", "n_pages"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=65535),
        ),
        "rank": ScalarSpec(
            description="This rank in the DCP group.",
            dtype=DType.INT32,
            interval=(0, 7),
            default=0,
        ),
    },
    outputs={
        "local_slots": TensorSpec(
            description="This rank's winners compacted to the front as local KV slots, -1 after them.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "counts": TensorSpec(
            description="Each row's number of winners this rank keeps.",
            shape=("n_rows",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DsaDcpSelectCompactReference(),
    baseline=DsaDcpSelectCompactBaseline(),
)

CONTRACTS = (DSA_DCP_SELECT_COMPACT,)
