# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA top-k merge under decode context parallelism (DCP) on vLLM 0.35.0, in a step with prefills: after
the all-gather of every rank's local top-k candidates, each row's global top-k of them. vLLM packs a candidate as one
int64 key that orders as (its index score, then the lower token id) do, the score's order-preserving bits above, the
token id's complement below, and a rank's missing candidate as INT64_MIN (``pack_dcp_candidates``); it selects with
``select_dcp_candidates`` (``model_executor/kernels/attention/dsa/dcp_indexer_rocm.py``): torch's top-k of the
dcp_size * topk keys of every row, then a Triton decode of the selected keys to token ids. The op is that selection:
the ids of each row's topk largest keys, in any order."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, IntRangeDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_select.baseline import KimiK3VllmDsaTopkSelectBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_select.reference import KimiK3VllmDsaTopkSelectReference

__all__ = ["CONTRACTS", "KIMI_K3_VLLM_DSA_TOPK_SELECT"]

# The keys as uniform int64: distinct in practice (2**63 values, 16384 a row), as vLLM's are (a token id is
# one rank's). vLLM's INT64_MIN padding of a short context, and the score bits' clustering, no distribution draws;
# the contract's order is the int64 one whatever the bits
_KEYS = IntRangeDistribution(lo=-(2**62), hi=2**62)

KIMI_K3_VLLM_DSA_TOPK_SELECT = OpContract(
    contract_id="kimi_k3_vllm_dsa_topk_select@1.0",
    description=(
        "Row r of gathered holds dcp_size * topk int64 keys. ids[r] holds the token ids of the row's topk largest "
        "keys (int64 order; keys are distinct but for INT64_MIN), in any order: a key's id is 0xFFFFFFFF - (key & "
        "0xFFFFFFFF) in 32-bit two's complement, INT64_MIN's -1."
    ),
    op_type="dsa_topk_select",
    axes={
        "n_rows": axis("Rows of the step's chunk.", 1, 65536, is_var=True, any_size=True),
        "n_cand": derived_axis("A row's candidates of every rank.", "dcp_size * topk"),
        "n_select": derived_axis("A row's global top-k.", "topk"),
    },
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, default=8, param_name="dcp_size", abbrev="dcp"),
        "topk": attr(
            "Candidates a rank holds per row, and the row's global top-k.",
            2048,
            default=2048,
            param_name="topk",
        ),  # fmt: skip
    },
    inputs={
        "gathered": TensorSpec(
            description="Every rank's packed candidates of each row, rank by rank (vLLM's all-gather).",
            shape=("n_rows", "n_cand"),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=_KEYS,
        ),
    },
    outputs={
        "ids": TensorSpec(
            description="The token ids of each row's topk largest keys, in any order.",
            shape=("n_rows", "n_select"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # the reference's check compares each row's ids as a set; the bound is its exact compare
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3VllmDsaTopkSelectReference(),
    baseline=KimiK3VllmDsaTopkSelectBaseline(),
)

CONTRACTS = (KIMI_K3_VLLM_DSA_TOPK_SELECT,)
