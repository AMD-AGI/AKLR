# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft (a Qwen3 decoder of five layers) after its attention: the post-attention
residual add and RMSNorm and the SwiGLU MLP of one TP rank, up to the down projection's
all-reduce, as one call.

vLLM runs it as four launches a layer, each step at the draft's query rows (6 a request: c1 6,
c8 48, c48 288): AITER's fused add + RMSNorm (``post_attention_layernorm``), the gate_up GEMM
(hipBLASLt), the SiLU-and-multiply (an Inductor kernel) and the down GEMM (hipBLASLt). The
all-reduce of ``partial`` stays vLLM's: it is collective, and the op is not."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.ergo.draft_mlp.baseline import ErgoDraftMlpBaseline
from aklr.plugins.vllm.models.ergo.draft_mlp.reference import ErgoDraftMlpReference

__all__ = ["CONTRACTS", "ERGO_DRAFT_MLP"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")


def _tensor(description, shape, distribution=_FINITE, *, weight=False):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=_BF16,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
    )


ERGO_DRAFT_MLP = OpContract(
    contract_id="ergo_draft_mlp@1.0",
    description=(
        "Per row: residual_out = bf16(branch + residual), the sum in float32; x = bf16(s * "
        "rsqrt(mean(s**2) + eps) * norm_weight) in float32, s the float32 sum; gate_up = x @ "
        "gate_up_weight^T summed in float32, gate its first inter columns and up its last inter; h "
        "= silu(gate) * up; partial = bf16(h @ down_weight^T) summed in float32. gate_up and h may "
        "be kept in float32 or rounded to bf16 (vLLM rounds both)."
    ),
    op_type="draft_mlp",
    axes={
        "n_rows": axis("Rows in this call: the draft's query rows of the step.", 1, 4096, is_var=True),
        "hidden": axis("Hidden size.", 256, 16384, multiple_of=256),
        "inter": axis("The MLP's intermediate size on this rank.", 64, 16384, multiple_of=64),
        "gate_up": axis("gate_up_weight's rows: 2 * inter.", 128, 32768, multiple_of=128),
    },
    constraints=("gate_up == 2 * inter",),
    inputs={
        "branch": _tensor("o_proj's output, all-reduced over the TP group.", ("n_rows", "hidden")),
        "residual": _tensor(
            "The bf16 residual stream entering the post-attention norm.", ("n_rows", "hidden")
        ),
        "norm_weight": _tensor("post_attention_layernorm's weight.", ("hidden",), _NORM_WEIGHT, weight=True),
        "gate_up_weight": _tensor(
            "gate_up_proj's weight on this rank, row-major: the gate's inter rows, then the up's.",
            ("gate_up", "hidden"),
            LecunNormalDistribution(fan_in="hidden"),
            weight=True,
        ),
        "down_weight": _tensor(
            "down_proj's weight on this rank, row-major.",
            ("hidden", "inter"),
            LecunNormalDistribution(fan_in="inter"),
            weight=True,
        ),
        "eps": ScalarSpec(
            description="Added to the mean square (Ergo's DSpark draft: 1e-12).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-5),
            default=1e-12,
        ),
    },
    outputs={
        # two bf16 values summed in float32 are exact; the rounding to bf16 is round-to-nearest-even
        "residual_out": TensorSpec(
            description="The new residual stream: what the next layer's input norm adds the MLP's all-reduce to.",
            shape=("n_rows", "hidden"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0),
        ),
        # x, gate_up and h rounded to bf16 or not (2**-9 each, over inter terms), then partial's own
        # rounding: well under 1e-2 + 2**-7 |partial| on the contract's draws (|partial| about 1)
        "partial": TensorSpec(
            description="down_proj's output on this rank, before its all-reduce over the TP group.",
            shape=("n_rows", "hidden"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=2**-7),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # bounded: the norm's and the GEMMs' float32 sums are in the kernel's order
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoDraftMlpReference(),
    baseline=ErgoDraftMlpBaseline(),
)

CONTRACTS = (ERGO_DRAFT_MLP,)
