# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's pre-expert norm and the MXFP4 rounding of the pooled rows, one packed row a token.

A token-sharded step of vLLM's holds an eighth of the step's rows on each rank until the MoE: there every rank
gathers all of them (``MuseSparkMoE._pool``), 2 * model_dim bytes a row, and the experts normalize and round each
routed row. This op does both on the rank's own rows, so that what the ranks gather is each row's MXFP4 values and
scales, model_dim / 2 + model_dim / 32 bytes; ``muse_spark_moe_owned`` at ``rows`` 'mxfp4' takes them as they are.
vLLM's own Ulysses step does the same with its norm kernel, aiter's quantization and a gather for each of the two
tensors (``MuseSparkMoE._gather_mxfp4``): that is the baseline.

``packed`` holds a row's two parts side by side, so that one gather carries both: the row's FP4 pairs in column
order (its ``a1``, as vLLM names it), then its scale bytes (``a1_scale``). It is declared uint8, the bytes
themselves, as an output cannot be a 4-bit dtype; the reference's check compares the values the bytes stand for."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.muse_spark.contract import MUSE_SPARK_MOE
from aklr.plugins.vllm.models.muse_spark.row_quant.baseline import MuseSparkRowQuantBaseline
from aklr.plugins.vllm.models.muse_spark.row_quant.reference import MuseSparkRowQuantReference

__all__ = ["CONTRACTS", "MUSE_SPARK_ROW_QUANT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))

MUSE_SPARK_ROW_QUANT = OpContract(
    contract_id="muse_spark_row_quant@1.0",
    description=(
        "vLLM's MuseSpark1xMoE pooled rows as the MXFP4 rows its experts take: each row's pre-expert RMSNorm "
        "(fp32, times norm_weight + gain_center, rounded to hidden_states' dtype), then rounded to MXFP4 as aiter "
        "rounds an expert's input, fp4 values at an e8m0 scale per 32. A row is written packed: its fp4 pairs in "
        "column order, then its scale bytes."
    ),
    op_type="row_quant",
    axes={
        "n_tokens": axis("Pooled rows in this call.", 1, 65536, is_var=True),
        "model_dim": MUSE_SPARK_MOE.axes["model_dim"],
        "packed_width": derived_axis(
            "Bytes of a packed row: an fp4 pair a byte, then a scale byte per 32 values.",
            "model_dim // 2 + model_dim // 32",
        ),
    },
    inputs={
        "hidden_states": TensorSpec(
            description="The pooled rows, not yet normalized.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "norm_weight": MUSE_SPARK_MOE.inputs["norm_weight"],
        "eps": MUSE_SPARK_MOE.inputs["eps"],
        "gain_center": MUSE_SPARK_MOE.inputs["gain_center"],
    },
    outputs={
        "packed": TensorSpec(
            description="Each row normalized and rounded to MXFP4: model_dim / 2 bytes of fp4 pairs, low nibble "
            "first, then model_dim / 32 e8m0 scale bytes.",
            shape=("n_tokens", "packed_width"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            # Over the values the bytes stand for (the reference's check), against the reference's own MXFP4
            # rows: the same rounding rule on both sides, so what is left is a row's fp32 norm computed in
            # another order, a value an ulp off landing on the other side of a rounding step. A rounding rule
            # that differs (a scale a step off, another tie rule) is 20 dB and more below this.
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MuseSparkRowQuantReference(),
    baseline=MuseSparkRowQuantBaseline(),
)

CONTRACTS = (MUSE_SPARK_ROW_QUANT,)
