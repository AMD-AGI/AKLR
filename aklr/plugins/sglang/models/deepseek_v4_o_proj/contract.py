# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's attention output projection on SGLang's gfx950 path for a 32 x 32-block ue8m0 fp8 checkpoint (V4.1),
as ``MQALayer._project_wo_a``'s fused branch and ``_project_wo_b``'s wo_b on aiter's MXFP8 GEMM run it: the attention
output's RoPE dims turned back and quantized to MXFP8 per group, the grouped wo_a projection, its bf16 result quantized
to MXFP8 again, and wo_b, before the tensor-parallel all-reduce."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v4_o_proj.baseline import OProjBaseline
from aklr.plugins.sglang.models.deepseek_v4_o_proj.reference import HEAD_DIM, ROPE_DIM, OProjReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_O_PROJ"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=8)


def _facts(w_a: bool, w_b: bool) -> tuple[LayoutFact, ...]:
    return (
        LayoutFact(location="tensor_attr", name="w_a.is_shuffled", expected_value=w_a),
        LayoutFact(location="tensor_attr", name="w_b.is_shuffled", expected_value=w_b),
    )


_SHUFFLED = Preshuffle(tile=(16, 16))

DEEPSEEK_V4_O_PROJ = OpContract(
    contract_id="deepseek_v4_o_proj@1.0",
    description=(
        "With dequant(v, s) an fp8 e4m3 value times its ue8m0 scale 2**(byte - 127) (one per 1 x 32 of an "
        "activation, per 32 x 32 block of a weight), and mxfp8(v) each 32 consecutive values of v as fp8 e4m3 codes "
        "of the smallest power of two >= their amax / 448 (codes clamped to +-448) with that scale: a = x in f32, "
        f"the last {ROPE_DIM} dims of each {HEAD_DIM}-wide head turned back GPT-J style (pair 2i, 2i + 1 = (e, o) "
        "becomes (e * c + o * s, o * c - e * s), c = cos[positions[t], i], s = sin[positions[t], i]); a's row, its "
        "heads side by side, cut into n_groups slices of group_dim, quantized a = mxfp8(a) (amax floored at 1e-10); "
        "z[t, g, r] = bf16(sum_d dequant(a)[t, g, d] * dequant(w_a)[g, r, d]); z's row, its groups side by side, "
        "quantized zq = mxfp8(z) (amax floored at 1e-30); out = bf16(dequant(zq) @ dequant(w_b).T), the rank's "
        "partial sum before the all-reduce."
    ),
    op_type="deepseek_v4_o_proj",
    axes={
        "m": axis("Rows in this call.", 1, 65536, is_var=True),
        "n_heads": axis(f"Attention heads on this rank, {HEAD_DIM} wide each.", 1, 1024),
        "n_groups": axis(
            "wo_a's groups on this rank: each a slice of a row and a weight of its own.", 1, 1024
        ),
        "rank": axis(
            "Columns of a group's wo_a projection (the output LoRA rank).", 32, 16384, multiple_of=32
        ),
        # sglang shuffles an [n, k] weight with n % 16 == 0 and k % 32 == 0
        "hidden": axis("wo_b's rows: the model's hidden size.", 16, 262144, multiple_of=16),
        "n_positions": axis("Rows of the rotary tables.", 1, 2**21, is_var=True, any_size=True),
        "group_dim": derived_axis(
            "The reduction of wo_a: a group's slice of a row.", f"n_heads * {HEAD_DIM} // n_groups"
        ),
        "group_blocks": derived_axis(
            "Scales per group of a row of a, and per row of wo_a's scales.",
            f"n_heads * {HEAD_DIM} // n_groups // 32",
        ),
        "rank_blocks": derived_axis("Rows of a group's wo_a scales: one per 32 weight rows.", "rank // 32"),
        "in_dim": derived_axis("The reduction of wo_b: every group's projection.", "n_groups * rank"),
        "in_blocks": derived_axis(
            "Scales per row of zq and of wo_b: one per 32 columns.", "n_groups * rank // 32"
        ),
        "hidden_blocks": derived_axis(
            "Rows of wo_b's scales: one per 32 weight rows, the last one partial when hidden is not a multiple of 32.",
            "ceil_div(hidden, 32)",
        ),
    },
    constraints=(f"(n_heads * {HEAD_DIM}) % (n_groups * 32) == 0",),
    inputs={
        "x": TensorSpec(
            description=(
                "The attention output, its heads' RoPE dims still turned (sglang's contiguous [rows, heads, 512])."
            ),
            shape=("m", "n_heads", HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("m",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "cos": TensorSpec(
            description="Per position, the cosine of each turned pair (sglang's bf16 table of its freqs_cis).",
            shape=("n_positions", ROPE_DIM // 2),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "sin": TensorSpec(
            description="Per position, the sine of each turned pair.",
            shape=("n_positions", ROPE_DIM // 2),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_a": TensorSpec(
            description=(
                "wo_a's weight, one [rank, group_dim] block a group, fp8 e4m3: in aiter's (16, 16) shuffle (sglang "
                "shuffles a 32 x 32-block one at load), else row-major."
            ),
            shape=("n_groups", "rank", "group_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_a_scale": TensorSpec(
            description="wo_a's scale per 32 x 32 block of each group, compact row-major.",
            shape=("n_groups", "rank_blocks", "group_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
        "w_b": TensorSpec(
            description="wo_b's weight, [hidden, in_dim] fp8 e4m3: in aiter's (16, 16) shuffle, else row-major.",
            shape=("hidden", "in_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_b_scale": TensorSpec(
            description=(
                "wo_b's scale per 32 x 32 block, compact row-major: one row per 32 weight rows (sglang's "
                "weight_scale_mx_e8m0)."
            ),
            shape=("hidden_blocks", "in_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
    },
    outputs={
        # Two correct kernels sum z in other fp32 orders: a bf16 value of z can round to its neighbour, which moves
        # its fp8 code by a step, or every code of its group where the amax crosses a power of two; wo_b carries
        # those steps into out, so the bound leaves room past a single bf16 GEMM's.
        "out": TensorSpec(
            description="wo_b's output on this rank, bf16.",
            shape=("m", "hidden"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    # sglang's wo_a weight is always shuffled; its wo_b one when SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE is on (which
    # models/deepseek_v41 turns on for DeepSeek-V4.1-Flash), else row-major. row_major is a contract's first.
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_facts(False, False)),
            "shuffled_w_a": LayoutVariant(layouts={"w_a": _SHUFFLED}, detect_facts=_facts(True, False)),
            "shuffled_16x16": LayoutVariant(
                layouts={"w_a": _SHUFFLED, "w_b": _SHUFFLED}, detect_facts=_facts(True, True)
            ),
        }
    ),
    reference=OProjReference(),
    baseline=OProjBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_O_PROJ,)
