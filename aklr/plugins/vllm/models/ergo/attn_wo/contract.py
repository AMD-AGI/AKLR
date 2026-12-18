# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The wo of an Ergo attention layer in a verify step, on a TP rank: the attention output of the rank's heads
projected back to the hidden size, the rank's partial sum before the all-reduce.

vLLM's Ergo path runs it as amd_kernels' skinny GEMM (``bf16_linear``) on the weight it packed at load, up to 512
rows; vLLM's own GEMM above. A model is a scenario: Ergo at TP8 is 8 query heads of 128 a rank and a hidden of 8192."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    Preshuffle,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.ergo.attn_wo.baseline import ErgoAttnWoBaseline
from aklr.plugins.vllm.models.ergo.attn_wo.reference import ErgoAttnWoReference

__all__ = ["CONTRACTS", "ERGO_ATTN_WO"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


def _storage(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


ERGO_ATTN_WO = OpContract(
    contract_id="ergo_attn_wo@1.0",
    description="out = x @ weight^T: bf16 inputs, an fp32 sum, one bf16 rounding.",
    op_type="attn_wo",
    axes={
        "n_rows": axis("Verify rows, up to the 512 vLLM's skinny route takes.", 1, 512, is_var=True),
        "attn_width": axis("Columns of x: the rank's query heads times the head size.", 128, 8192),
        "hidden_size": axis("Columns of out.", 1024, 16384),
    },
    constraints=("attn_width % 128 == 0", "hidden_size % 16 == 0"),
    inputs={
        "x": TensorSpec(
            description="The attention output of the rank's heads.",
            shape=("n_rows", "attn_width"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="wo of the rank.",
            shape=("hidden_size", "attn_width"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="attn_width"),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The rank's partial of the projection, before the all-reduce.",
            shape=("n_rows", "hidden_size"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage("row_major")),
            # vLLM's Ergo path: wo packed at load (bf16_skinny_common's layout, aiter's shuffle_weight 16x16)
            "ergo_vllm": LayoutVariant(
                layouts={"weight": Preshuffle(tile=(16, 16))}, detect_facts=_storage("ergo_vllm")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=ErgoAttnWoReference(),
    baseline=ErgoAttnWoBaseline(),
)

CONTRACTS = (ERGO_ATTN_WO,)
