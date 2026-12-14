# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GEMM of an MoE gate whose weight ships in fp32 (MiniMax-M2/M3, HunYuan-V3), as vLLM runs it on gfx950
(``bf16x3_router_gemm``, ``model_executor/layers/fused_moe/router/bf16x3_router_gemm_rocm.py``, from 2048 rows): the
weight split once into three bf16 terms whose sum is the fp32 weight, the bf16 rows multiplied by each term on the
bf16 pipe and the products summed in float32. MiniMax-M3.1-Flash's router: 128 experts over a hidden size of
6144."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.layers.router_gemm.baseline import Bf16x3RouterGemmBaseline
from aklr.plugins.vllm.layers.router_gemm.reference import Bf16x3RouterGemmReference

__all__ = ["BF16X3_ROUTER_GEMM", "CONTRACTS"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()

BF16X3_ROUTER_GEMM = OpContract(
    contract_id="bf16x3_router_gemm@1.0",
    description=(
        "out = x @ (weight_split[0] + weight_split[1] + weight_split[2]).T: bf16 rows times the sum of the weight's "
        "bf16 terms, every product exact and summed in float32, as an fp32 GEMM of the rows and the fp32 weight."
    ),
    op_type="router_gemm",
    axes={
        "m": axis("Tokens.", 1, 2**20, is_var=True, any_size=True),
        "n": axis("Experts.", 1, 4096),
        "k": axis("Hidden size.", 16, 65536, multiple_of=16),
        "terms": axis("The weight's bf16 terms.", 3, 3),
    },
    inputs={
        "x": TensorSpec(description="The rows.", shape=("m", "k"), dtype=_BF16, distribution=_FINITE),
        "weight_split": TensorSpec(
            description="The fp32 gate weight as its bf16 terms, largest first (vLLM's split_bf16x3).",
            shape=("terms", "n", "k"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The router logits.",
            shape=("m", "n"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # exact products summed in float32: an fp32 GEMM's
            error_bounds=SqnrBound(min_sqnr_db=90.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=Bf16x3RouterGemmReference(),
    baseline=Bf16x3RouterGemmBaseline(),
)

CONTRACTS = (BF16X3_ROUTER_GEMM,)
