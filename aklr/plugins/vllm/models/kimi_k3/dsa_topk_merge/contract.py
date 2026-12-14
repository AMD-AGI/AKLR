# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA top-k merge under decode context parallelism, as vLLM 0.35.0 runs it on ROCm
(``_merge_dcp_topk_global``, ``model_executor/layers/sparse_attn_indexer.py``): each rank of the DCP group holds a
row's topk local candidates (positions into its own KV shard) and their indexer scores; every rank gets the row's
global top k as global token ids.

vLLM packs a candidate into one int64 key that orders as (its float32 score, then the lower global id) do, a missing
one as INT64_MIN (``pack_dcp_candidates``), all-gathers every rank's keys along dim 1 and keeps each row's topk
largest (``select_dcp_candidates``). The valid keys of a row are distinct, so its top k is every valid key at or above
the row's topk-th largest over the group.

It has ``ranks="dcp_size"``: every rank of the DCP group calls it once, on its own candidates, with the same rows."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CausalTopkDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    StridedRows,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_merge.baseline import KimiK3VllmDsaTopkMergeBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_merge.reference import KimiK3VllmDsaTopkMergeReference

__all__ = ["CONTRACTS", "KIMI_K3_VLLM_DSA_TOPK_MERGE"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_VLLM_DSA_TOPK_MERGE = OpContract(
    contract_id="kimi_k3_vllm_dsa_topk_merge@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with the same n_rows and its own logits [n_rows, width] "
        "(float32 scores of its KV shard's columns; width is its own, 0 for an empty shard), topk_indices [n_rows, "
        "topk] (its local candidates, -1 for none) and row_starts. A candidate local is valid where local >= 0, its "
        "column local + row_starts[row] is in [0, width) and its score logits[row, column] is finite. Its key is "
        "vLLM's pack_dcp_candidates': the score's float32 bits as an order-preserving int32 (-0 as +0) in the high "
        "32 bits, 0xFFFFFFFF - g in the low 32, g = local // cp_interleave * (dcp_size * cp_interleave) + r * "
        "cp_interleave + local % cp_interleave its global id. The op writes ids[row], the same set on every rank: "
        "the global ids of the row's topk largest valid keys over every rank's candidates, in any order, then -1 for "
        "each of the topk the row's valid keys fall short of; counts[row] is how many ids it holds before the -1 "
        "(vLLM's merge writes the ids over topk_indices)."
    ),
    op_type="dsa_topk_merge",
    axes={
        "n_rows": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True, any_size=True),
        # any width on every rank: the ranks' shards differ, and a rank's decision may not
        "width": axis("Columns of this rank's logits.", 0, 1 << 22, is_var=True, any_size=True),
        "topk": axis("Candidates a rank holds a row, and the row's top k.", 2048, 2048),
    },
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, 1, default=8, param_name="dcp_size", abbrev="dcp"),
        "cp_interleave": attr(
            "Consecutive positions a rank holds before the next rank's (vLLM's cp_kv_cache_interleave_size).",
            1,
            default=1,
            param_name="cp_interleave",
            abbrev="il",
        ),
    },
    inputs={
        "logits": TensorSpec(
            description="This rank's float32 indexer scores of each row's columns, its rows any distance apart.",
            shape=("n_rows", "width"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
        "topk_indices": TensorSpec(
            description="This rank's top-k columns of each row, from its row_starts, -1 for none.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            # a causal sequence's rows: rows below topk name every position they see; a position past the shard's
            # width (a shard narrower than the rows) is no valid candidate
            distribution=CausalTopkDistribution(hi="max(width, n_rows) - 1"),
        ),
        "row_starts": TensorSpec(
            description=(
                "Each row's first column in logits (vLLM's cu_seqlen_ks: a packed chunk's later requests start past "
                "0; 0 where vLLM passes none)."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(lo=0, hi="width", draw_lo=0, draw_hi="width // 8"),
        ),
    },
    outputs={
        "ids": TensorSpec(
            description="Each row's global top k as global token ids, in any order, then -1.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            # exact, each row as a set (the reference's check)
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        # vLLM's merge has none to give; the op has each row's count at hand
        "counts": TensorSpec(
            description="How many global ids each row of ids holds before its -1, the same on every rank.",
            shape=("n_rows",),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: the logits the first width columns of the indexer's buffer, its rows padded to 256 columns
            "strided_rows": LayoutVariant(
                layouts={"logits": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="dcp_size",
    reference=KimiK3VllmDsaTopkMergeReference(),
    baseline=KimiK3VllmDsaTopkMergeBaseline(),
)

CONTRACTS = (KIMI_K3_VLLM_DSA_TOPK_MERGE,)
