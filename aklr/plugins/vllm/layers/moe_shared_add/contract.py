# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The combine that ends vLLM's MoE layer with shared experts (``MoERunner.forward``, ``model_executor/layers/
fused_moe/runner/moe_runner.py``): the routed experts' output scaled by the routed scaling factor, rounded to its
dtype as vLLM's in-place multiply leaves it, then added to the shared experts' output. MiniMax-M3.1's MoE layers
scale by 2."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, tolerance
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.layers.moe_shared_add.baseline import MoeSharedAddBaseline
from aklr.plugins.vllm.layers.moe_shared_add.reference import MoeSharedAddReference

__all__ = ["CONTRACTS", "MOE_SHARED_ADD"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()

MOE_SHARED_ADD = OpContract(
    contract_id="moe_shared_add@1.0",
    description=(
        "out = shared + round(routed * routed_scaling_factor): the product in float32 rounded to bfloat16, the sum "
        "in float32 rounded to bfloat16."
    ),
    op_type="moe_shared_add",
    axes={
        "m": axis("Tokens.", 1, 2**20, is_var=True, any_size=True),
        "hidden": axis("The model's hidden size.", 1, 65536),
    },
    inputs={
        "shared": TensorSpec(
            description="The shared experts' output.",
            shape=("m", "hidden"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "routed": TensorSpec(
            description="The routed experts' output, unscaled.",
            shape=("m", "hidden"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies the routed output.",
            dtype=DType.FLOAT32,
            interval=(2.0**-16, 2.0**16),
            default=1.0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The layer's output.",
            shape=("m", "hidden"),
            dtype=_BF16,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=MoeSharedAddReference(),
    baseline=MoeSharedAddBaseline(),
)

CONTRACTS = (MOE_SHARED_ADD,)
