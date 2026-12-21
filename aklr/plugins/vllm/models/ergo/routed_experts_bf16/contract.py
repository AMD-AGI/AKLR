# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on one expert-parallel rank on bf16 rows, as vLLM runs them on ROCm through amd_kernels when
the stock router routes the step (above 288 rows: prefill steps, and concurrency 48's decode steps): amd_kernels'
``relu2_norm_experts`` quantizes the rows to MXFP8 in its routing launch. The op is that call: the quantization, then
``ergo_routed_experts@1.0``'s experts, sum and norms. Its rows are any size from 8192 to 32768: a prefill step has
as many rows as its prompts' tokens, so one schema serves every row count, its workloads the ones it was measured at.
Below 8192 rows amd_kernels keeps the step: the paired-unit kernel ran 0.88x of it at 4096 rows, 0.97-0.98x at
512-2048."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution
from aklr.core.contract.spec import DTypeSpec, TensorSpec, axis
from aklr.plugins.vllm.models.ergo.routed_experts.contract import ERGO_ROUTED_EXPERTS
from aklr.plugins.vllm.models.ergo.routed_experts_bf16.baseline import ErgoRoutedExpertsBf16Baseline
from aklr.plugins.vllm.models.ergo.routed_experts_bf16.reference import ErgoRoutedExpertsBf16Reference

__all__ = ["CONTRACTS", "ERGO_ROUTED_EXPERTS_BF16"]

ERGO_ROUTED_EXPERTS_BF16 = OpContract(
    contract_id="ergo_routed_experts_bf16@1.0",
    description=(
        "x (bf16) quantized to MXFP8 per 1 x 32 along model_dim: the scale the exponent of ceil_pow2(amax(|x|) * "
        "fp32(1 / 448)), at least 2**-126, the codes e4m3 to nearest even, saturating; then ergo_routed_experts@1.0 "
        "on those rows: " + ERGO_ROUTED_EXPERTS.description
    ),
    op_type="routed_experts_bf16",
    axes={
        **ERGO_ROUTED_EXPERTS.axes,
        "n_tokens": axis(
            "Rows of the step: a prefill step's, of any size.", 8192, 32768, is_var=True, any_size=True
        ),
    },
    inputs={
        "x": TensorSpec(
            description="The step's rows, bf16 (the stock router's: the FFN input).",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        **{
            name: spec
            for name, spec in ERGO_ROUTED_EXPERTS.inputs.items()
            if name not in ("x_codes", "x_scales")
        },
    },
    outputs=ERGO_ROUTED_EXPERTS.outputs,
    layout_variants=ERGO_ROUTED_EXPERTS.layout_variants,
    compare=ERGO_ROUTED_EXPERTS.compare,
    reference=ErgoRoutedExpertsBf16Reference(),
    baseline=ErgoRoutedExpertsBf16Baseline(),
)

CONTRACTS = (ERGO_ROUTED_EXPERTS_BF16,)
