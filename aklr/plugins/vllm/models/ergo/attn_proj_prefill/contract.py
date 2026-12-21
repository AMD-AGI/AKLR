# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A bf16 projection of an Ergo prefill step on a TP rank: ``out = x @ weight^T``, the rank's partial before the
all-reduce. Two calls of a layer have this shape at TP8: the attention's wo (8 query heads of 128 to a hidden of 8192)
and the shared expert's down projection (its 1024-wide shard to 8192).

vLLM runs both on its stock GEMM (``rocm_unquantized_gemm``: AITER's tuned GEMM, hipBLASLt at prefill sizes); the
wo after unpacking the weight it packed at load for its skinny kernel. ``gemm@1.0``, which AKLR's AITER provider
serves, keys the rows exactly, so a prefill step's row count (any count up to the batched-token budget) never meets a
workload: here the rows take any size within the contract's range, from 2107 (fewer, past vLLM's skinny routes
at 512, stay on vLLM's GEMM)."""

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
from aklr.plugins.vllm.models.ergo.attn_proj_prefill.baseline import ErgoAttnProjPrefillBaseline
from aklr.plugins.vllm.models.ergo.attn_proj_prefill.reference import ErgoAttnProjPrefillReference

__all__ = ["CONTRACTS", "ERGO_ATTN_PROJ_PREFILL"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


def _storage(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


ERGO_ATTN_PROJ_PREFILL = OpContract(
    contract_id="ergo_attn_proj_prefill@1.0",
    description="out = x @ weight^T: bf16 inputs, an fp32 sum, one bf16 rounding; prefill rows of any count.",
    op_type="attn_proj_prefill",
    axes={
        # from 2107: an any_size schema serves the whole range once a workload qualifies, and its impls are measured
        # from 2107 rows only (the forge's), so 513-2106 stay on vLLM's GEMM
        "n_rows": axis(
            "Rows of a prefill step from 2107 (fewer stay on vLLM's GEMM), up to its batched-token budget.",
            2107,
            32768,
            is_var=True,
            any_size=True,
        ),
        "in_features": axis(
            "Columns of x: the rank's query heads times the head size, or its shared-expert shard.", 128, 8192
        ),
        "out_features": axis("Columns of out: the hidden size.", 1024, 16384),
    },
    constraints=("in_features % 128 == 0", "out_features % 16 == 0"),
    inputs={
        "x": TensorSpec(
            description="The rows the projection takes (the attention output, or relu² of the shared up projection).",
            shape=("n_rows", "in_features"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="The rank's shard of the projection.",
            shape=("out_features", "in_features"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="in_features"),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The rank's partial of the projection, before the all-reduce.",
            shape=("n_rows", "out_features"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            # the shared expert's down projection: vLLM's stock linear weight
            "row_major": LayoutVariant(detect_facts=_storage("row_major")),
            # the wo: packed at load (bf16_skinny_common's layout, AITER's shuffle_weight 16x16)
            "ergo_vllm": LayoutVariant(
                layouts={"weight": Preshuffle(tile=(16, 16))}, detect_facts=_storage("ergo_vllm")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=ErgoAttnProjPrefillReference(),
    baseline=ErgoAttnProjPrefillBaseline(),
)

CONTRACTS = (ERGO_ATTN_PROJ_PREFILL,)
