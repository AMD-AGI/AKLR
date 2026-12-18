# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's ops on SGLang's HIP path:

- the mHC sublayer boundary, as sglang's ``_hc_boundary_partials`` runs it
  (``kernels/ops/layernorm/mhc_boundary_hip.py``): the pending hc_post of the sublayer output onto the residual
  copies (with post), the collapse of the copies by the previous pre, and the split-K partials of the mixing
  statistics the following norm launch reduces;
- the mHC mixing coefficients, as sglang's ``hc_mix_reduce_sinkhorn_vec`` computes them: the reduce of the
  boundary's partials and the sinkhorn of the copies' mix, which sglang runs inside the next norm's launch or
  alone;
- the grouped output-LoRA projection (wo_a) on gfx950, as sglang's ``wo_a_fp8_grid_matmul`` runs it when wo_b
  takes MXFP8 activations: each group's slice of the attention output times its wo_a block, rounded to bf16, then
  quantized per 32 columns to fp8 e4m3 with a ue8m0 scale, wo_b's operand."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    SqnrBound,
    StridedRows,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v41.baseline import (
    HcBoundaryBaseline,
    HcSinkhornBaseline,
    WoAMxfp8Baseline,
)
from aklr.plugins.sglang.models.deepseek_v41.reference import (
    HcBoundaryReference,
    HcSinkhornReference,
    WoAMxfp8Reference,
)

__all__ = [
    "CONTRACTS",
    "DEEPSEEK_V41_HC_BOUNDARY",
    "DEEPSEEK_V41_HC_BOUNDARY_POST",
    "DEEPSEEK_V41_HC_SINKHORN",
    "DEEPSEEK_V41_WO_A_MXFP8",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_ROW_MAJOR = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

# --- mHC boundary ---------------------------------------------------------------------------------------------

_EXACT_BF16 = ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2)
_PARTIALS = ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-4)

_BOUNDARY_AXES = {
    "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
    "hc_mult": axis("Residual copies: 4.", 4, 4),
    "hidden_size": axis("Hidden size, a multiple of the slice width.", 64, 65536, multiple_of=64),
    "n_mix": axis("Mixing coefficients per row: (2 + hc_mult) * hc_mult.", 24, 24),
    "n_slices": axis(
        "Partials per row: hidden columns of every copy in slices of hidden_size // n_slices.", 1, 4096
    ),
    "flat_size": derived_axis("Columns of hc_fn: hc_mult * hidden_size.", "hc_mult * hidden_size"),
}
_RESIDUAL = TensorSpec(
    description="The residual copies.",
    shape=("n_tokens", "hc_mult", "hidden_size"),
    dtype=_BF16,
    distribution=_FINITE,
)
_PRE = TensorSpec(
    description="The previous pre: each copy's collapse weight.",
    shape=("n_tokens", "hc_mult"),
    dtype=_F32,
    distribution=_FINITE,
)
_HC_FN = TensorSpec(
    description="The mixing projection, fp32.",
    shape=("n_mix", "flat_size"),
    dtype=_F32,
    distribution=_FINITE,
    lifetime="weight",
)
_Y = TensorSpec(
    description="The collapse sum_k pre[k] * copy_k (fp32 in copy order), bf16.",
    shape=("n_tokens", "hidden_size"),
    dtype=_BF16,
    error_bounds=_EXACT_BF16,
)
_PART_MIX = TensorSpec(
    description="Per slice s: sum over its columns of every copy of copy * hc_fn, fp32.",
    shape=("n_slices", "n_tokens", "n_mix"),
    dtype=_F32,
    error_bounds=_PARTIALS,
)
_PART_SQ = TensorSpec(
    description="Per slice s: sum over its columns of every copy of copy**2, fp32.",
    shape=("n_slices", "n_tokens"),
    dtype=_F32,
    error_bounds=_PARTIALS,
)

DEEPSEEK_V41_HC_BOUNDARY = OpContract(
    contract_id="deepseek_v41_hc_boundary@1.0",
    description=(
        "With no pending post: y = sum_k pre_prev[k] * residual[:, k] in fp32 (copy order), rounded to bf16; per "
        "slice s of n_slices over the hidden columns, part_mix[s] = sum_k residual[:, k, slice] hc_fn[:, k * H + "
        "slice]^T and part_sq[s] = sum_k sum residual[:, k, slice]**2, fp32."
    ),
    op_type="deepseek_v41",
    axes=_BOUNDARY_AXES,
    constraints=("hidden_size % n_slices == 0",),
    inputs={"residual": _RESIDUAL, "pre_prev": _PRE, "hc_fn": _HC_FN},
    outputs={"y": _Y, "part_mix": _PART_MIX, "part_sq": _PART_SQ},
    layout_variants=_ROW_MAJOR,
    reference=HcBoundaryReference(),
    baseline=HcBoundaryBaseline(),
)

DEEPSEEK_V41_HC_BOUNDARY_POST = OpContract(
    contract_id="deepseek_v41_hc_boundary_post@1.0",
    description=(
        "With the pending post of x: residual_out[:, k] = post[k] * x + sum_j comb[j, k] * residual[:, j] (fp32, "
        "multiplies and adds in that order, none contracted), rounded to bf16; then y, part_mix and part_sq as "
        "deepseek_v41_hc_boundary's on residual_out."
    ),
    op_type="deepseek_v41",
    axes=_BOUNDARY_AXES,
    constraints=("hidden_size % n_slices == 0",),
    inputs={
        "x": TensorSpec(
            description="The sublayer's output rows.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": _RESIDUAL,
        "post": TensorSpec(
            description="The pending post per copy.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "comb": TensorSpec(
            description="The pending comb, [j, k] mixes copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "pre_prev": _PRE,
        "hc_fn": _HC_FN,
    },
    outputs={
        "residual_out": TensorSpec(
            description="The residual copies after the post, bf16.",
            shape=("n_tokens", "hc_mult", "hidden_size"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "y": _Y,
        "part_mix": _PART_MIX,
        "part_sq": _PART_SQ,
    },
    layout_variants=_ROW_MAJOR,
    reference=HcBoundaryReference(),
    baseline=HcBoundaryBaseline(),
)

# --- mHC coefficients -----------------------------------------------------------------------------------------

# fp32 against the float64 reference: the sums over the slices and the sinkhorn's normalisations round apart
_COEFFICIENTS = ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-5)

DEEPSEEK_V41_HC_SINKHORN = OpContract(
    contract_id="deepseek_v41_hc_sinkhorn@1.0",
    description=(
        "mix = sum_s part_mix[s], sq = sum_s part_sq[s]; r = 1 / sqrt(sq / k + rms_eps); "
        "pre = sigmoid(mix[:, :hc] * r * hc_scale[0] + hc_base[:hc]) + hc_eps; "
        "post = 2 * sigmoid(mix[:, hc:2hc] * r * hc_scale[1] + hc_base[hc:2hc]); "
        "c = mix[:, 2hc:] * r * hc_scale[2] + hc_base[2hc:] as [hc, hc]; comb = softmax(c) over its last axis + hc_eps, "
        "divided by its column sums + hc_eps; then sinkhorn_iters - 1 times its row sums + hc_eps, then its column "
        "sums + hc_eps, divide it. fp32."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
        "hc_mult": axis("Residual copies: 4.", 4, 4),
        "n_mix": axis("Mixing statistics per row: (2 + hc_mult) * hc_mult.", 24, 24),
        "n_slices": axis("Partials per row, by hidden slice.", 1, 4096),
    },
    attrs={
        "sinkhorn_iters": attr(
            "Sinkhorn iterations.", 20, default=20, param_name="sinkhorn_iters", abbrev="iters"
        ),
    },
    inputs={
        "part_mix": TensorSpec(
            description="Per slice s: the mixing statistics of its columns of every copy.",
            shape=("n_slices", "n_tokens", "n_mix"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "part_sq": TensorSpec(
            description="Per slice s: the sum of squares of its columns of every copy.",
            shape=("n_slices", "n_tokens"),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=4, log2_hi=10),
        ),
        "hc_scale": TensorSpec(
            description="The scales of pre, post and comb's statistics.",
            shape=(3,),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=-4, log2_hi=0),
            lifetime="weight",
        ),
        "hc_base": TensorSpec(
            description="The biases of pre, post and comb.",
            shape=("n_mix",),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "rms_eps": ScalarSpec(
            description="Added to the copies' mean square.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),
        "hc_eps": ScalarSpec(
            description="Added to pre and to the sinkhorn's sums.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),
        "k": ScalarSpec(
            description="Columns sq sums over: hc_mult * hidden_size.",
            dtype=DType.INT32,
            interval=(1, 1 << 24),
            default=20480,
        ),
    },
    outputs={
        "pre": TensorSpec(
            description="Each copy's collapse weight.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "post": TensorSpec(
            description="Each copy's post weight.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "comb": TensorSpec(
            description="The copies' mix, [j, k] mixing copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
    },
    layout_variants=_ROW_MAJOR,
    reference=HcSinkhornReference(),
    baseline=HcSinkhornBaseline(),
)

# --- wo_a -----------------------------------------------------------------------------------------------------


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


DEEPSEEK_V41_WO_A_MXFP8 = OpContract(
    contract_id="deepseek_v41_wo_a_mxfp8@1.0",
    description=(
        "y[t, g * o_lora_rank + r] = sum_d o[t, g, d] * wo_a[g, r, d], rounded to bf16, then each 32 "
        "consecutive columns of a row quantized to fp8 e4m3 by the smallest power of two >= their "
        "amax / 448 (amax floored at 1e-10, exponent clamped to [1, 254]): quantized holds y / scale, "
        "clamped to +-448, and scales the scale's ue8m0 exponent byte."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_groups": axis("Output groups on this rank.", 1, 64),
        "o_lora_rank": axis("Columns of a group's projection.", 32, 8192, multiple_of=32),
        "group_dim": axis(
            "The reduction: a group's slice of the attention output.", 128, 65536, multiple_of=128
        ),
        "out_dim": derived_axis("Columns of the output: every group's.", "n_groups * o_lora_rank"),
        "out_blocks": derived_axis(
            "Scales per output row: one per 32 columns.", "n_groups * o_lora_rank // 32"
        ),
    },
    inputs={
        "o": TensorSpec(
            description="The attention output per token, as n_groups slices of group_dim.",
            shape=("n_tokens", "n_groups", "group_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "wo_a": TensorSpec(
            description="wo_a's weight, one [o_lora_rank, group_dim] block per group.",
            shape=("n_groups", "o_lora_rank", "group_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
    },
    outputs={
        # Two correct kernels sum in other fp32 orders: a bf16 value can round to its neighbour, and a
        # group's amax can cross a power of two, which halves or doubles its 32 codes. The codes' SQNR
        # bound leaves room for that, a scale may move by one.
        "quantized": TensorSpec(
            description="Each output element over its group's scale, fp8 e4m3.",
            shape=("n_tokens", "out_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        "scales": TensorSpec(
            description="The ue8m0 exponent byte of each 32 columns' scale: scale = 2**(byte - 127).",
            shape=("n_tokens", "out_blocks"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's o: rows that may lie apart in a wider buffer
            "strided_rows": LayoutVariant(
                layouts={"o": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    reference=WoAMxfp8Reference(),
    baseline=WoAMxfp8Baseline(),
)

CONTRACTS = (
    DEEPSEEK_V41_HC_BOUNDARY,
    DEEPSEEK_V41_HC_BOUNDARY_POST,
    DEEPSEEK_V41_HC_SINKHORN,
    DEEPSEEK_V41_WO_A_MXFP8,
)
