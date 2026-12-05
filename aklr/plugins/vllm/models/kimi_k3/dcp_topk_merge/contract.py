# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under decode context parallelism (DCP), between the indexer's local top-k and the sparse
MLA (``models/kimi_k3/amd/dsa.py``, ``_ms_indexer``): every rank of the DCP group holds its own share of each row's
KV and its local top-k candidates of it (scores and local indices), and the row's global top-k is taken over every
rank's candidates; each rank then attends over its own KV rows of it. vLLM's Kimi-K3.1 image runs this as amd_kernels'
``dcp8_topk_gather_merge_top2048`` (``akr_dsa.gather_merge``), else as the scores' all-gather and
``merge_dcp_scores``, whose selection and output this op states: this rank's KV rows of the global top-k, packed over
the rows (CSR), and their row pointer."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, IntRangeDistribution, LogUniformDistribution, ToleranceBound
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
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.baseline import KimiK3DcpTopkMergeBaseline
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.reference import KimiK3DcpTopkMergeReference

__all__ = ["CONTRACTS", "KIMI_K3_DCP_TOPK_MERGE"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# physical KV pages drawn this far (bench draws its block stride from the workload, 64)
_MAX_PAGE = 4095
# The scores as a served decode step's are: the index's ReLU-weighted logits of a row's candidates lie within a
# narrow range, a few of amd_kernels' 10-bit key bins (sign, exponent and one mantissa bit). Its cut of a plane then
# lands above the dense bin, and every row takes its three rounds of exchange: the AKLR-on rocprof of Kimi-K3.1-Pro
# on vLLM (8 MI355X, DCP 8, c8 at 8K/1K, 40 decode rows) has dcp8_topk_gather_merge_top2048 at 45.3 us (median of
# 1680 calls, p25 40.8), where 8 MI355X time it at 49.4 us on scores drawn uniform in [10, 14) (three rounds) and
# 16.3 us on its own benchmark's randn * 4 (one round, 16.2 in its README); at 240 rows (c48) the trace's 66.9 us
# (median, p95 139) lies between the two draws' 26.4 and 120.7. So the scores are drawn log-uniform over [10, 14]
# (2**3.32 .. 2**3.81). vLLM pads a rank's plane past its real candidates (about 1.1K of 2048 a rank at 8K context)
# with -inf, which no distribution draws: every candidate here is real. The -inf candidates, ties, NaN and dead
# candidates are the CPU tests' (the reference against the selection written out candidate by candidate), and the
# kernel's outputs on randn planes and on short contexts (the -inf threshold) the 8-GPU benchmark's
# (benchmarks/kernels/kimi_k3_dcp_topk_merge_bench.py, against this reference and amd_kernels', by rank).
_SERVED_SCORES = LogUniformDistribution(log2_lo=3.32, log2_hi=3.81)

KIMI_K3_DCP_TOPK_MERGE = OpContract(
    contract_id="kimi_k3_dcp_topk_merge@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with its own scores and local_idx (its local top-k "
        "candidates of each row) and its block_table. A score's key orders as the float does, NaN below -inf; a "
        "row's candidates are the ranks' planes side by side in rank order, its threshold the topk-th largest key of "
        "them. Rank r takes its live candidates (local_idx >= 0) whose key is above the threshold, and those equal to "
        "it while the room left (topk less the keys above it, less every lower rank's candidates equal to it, live or "
        "not) lasts, in position order; each as the KV row block_table[row, j // page_size] * block_stride + "
        "j % page_size of its local index j. slots holds them packed row after row, in position order, from its "
        "first element, and indptr[i] is the number of them in rows before i (vLLM's merge_dcp_scores). slots "
        "past indptr[n_rows] are unspecified."
    ),
    op_type="dcp_topk_merge",
    axes={
        "n_rows": axis("Decode rows of the step, the same on every rank.", 1, 256, is_var=True),
        "topk": axis(
            "Candidates a rank holds per row, and the row's global top-k.", 16, 4096, multiple_of=16
        ),
        "n_pages": axis("Pages of a row's block table.", 1, 65536, is_var=True, any_size=True),
        "n_offsets": axis("Entries of the row pointer: rows plus one.", 2, 257, is_var=True),
    },
    constraints=("n_offsets == n_rows + 1",),
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, 1, default=8, param_name="dcp_size", abbrev="dcp"),
        # vLLM packs every DSA layer's MLA and index pages into one block row of the hybrid model's KV cache: 1152
        # tokens under the served recipe (its sparse MLA backend's kernel block sizes are 1 and multiples of 16)
        "page_size": attr(
            "Tokens of a KV page (vLLM's attention block size).",
            1152,
            64,
            1,
            16,
            32,
            128,
            256,
            576,
            2304,
            default=1152,
            param_name="page_size",
            abbrev="page",
        ),
    },
    inputs={
        "scores": TensorSpec(
            description="This rank's local top-k candidates' index scores of each row; a missing candidate scores "
            "-inf (in vLLM).",
            shape=("n_rows", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_SERVED_SCORES,
        ),
        "local_idx": TensorSpec(
            description="Each candidate's token in this rank's share of the row's KV, -1 for none.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=-1, hi="n_pages * page_size - 1"),
        ),
        "block_table": TensorSpec(
            description="Each row's physical KV page of each of its pages (vLLM's block table of the row's request).",
            shape=("n_rows", "n_pages"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=_MAX_PAGE),
        ),
        "block_stride": ScalarSpec(
            description="KV rows from one physical page to the next (vLLM's block_stride_rows).",
            dtype=DType.INT32,
            interval=(1, 2**31 - 1),
            default=64,
        ),
    },
    outputs={
        "slots": TensorSpec(
            description="This rank's KV rows of the rows' global top-k, packed over the rows from the start.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "indptr": TensorSpec(
            description="Row pointer of slots: indptr[0] = 0, indptr[i + 1] - indptr[i] the slots of row i.",
            shape=("n_offsets",),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="dcp_size",
    reference=KimiK3DcpTopkMergeReference(),
    baseline=KimiK3DcpTopkMergeBaseline(),
)

CONTRACTS = (KIMI_K3_DCP_TOPK_MERGE,)
