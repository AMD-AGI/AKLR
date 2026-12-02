# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention tail as vLLM runs it on ROCm under tensor parallelism, from the attention op's output to
the MoE block's input (``MuseSparkAttention.back`` and the attention boundary of ``MuseSparkDecoderLayer.
after_attention``, ``models/muse_spark/amd/model.py``).

Each rank holds its own heads of the attention output and of the output gate (a column slice of its QKV + gate
projection's rows, so its rows lie apart), and its columns of the row-parallel output projection. vLLM normalizes
each head and gates it (``rms_norm_gated``, one Triton kernel, which writes over the attention output), projects it (the rank's partial of the hidden rows),
all-reduces the partials over the group, and runs the attention boundary on every rank (``fused_norm_residual_norm_
fwd``: the post-attention RMSNorm, which has no weight, the gated residual on the float32 stream, and the pre-FFN
RMSNorm): four launches, one of them a collective. The op is those four as vLLM calls them: the attention output is
written in place, as vLLM's kernel writes it (vLLM reads it no more)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    StridedRows,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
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
from aklr.plugins.vllm.models.muse_spark.attn_tail.baseline import MuseSparkAttnTailBaseline
from aklr.plugins.vllm.models.muse_spark.attn_tail.reference import MuseSparkAttnTailReference

__all__ = ["CONTRACTS", "MUSE_SPARK_ATTN_TAIL"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


# a gated residual's coefficients: sigmoids and their norm-preserving complements, in (0, 1]
_GATE = LogUniformDistribution(log2_lo=-6, log2_hi=0)

MUSE_SPARK_ATTN_TAIL = OpContract(
    contract_id="muse_spark_attn_tail@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own attn, gate and o_weight. "
        "g_r = bf16(attn_r * rsqrt(mean(attn_r**2) + o_eps) * sigmoid(gate_r)), the mean over each head, "
        "written over attn_r; "
        "p_r = bf16(g_r @ o_weight_r.T), the heads flattened; o = bf16(sum over ranks of p_r) (vLLM's gated "
        "o-norm, output projection and all-reduce). Then the attention boundary, in float32: "
        "new_stream = alpha * stream + beta * o * rsqrt(mean(o**2) + post_eps) and "
        "ffn_in = bf16(new_stream * rsqrt(mean(new_stream**2) + pre_eps) * (norm_weight + gain_center)), the "
        "means over the hidden axis; both the same on every rank. The sum over ranks is in float32 before its "
        "bf16 rounding."
    ),
    op_type="attn_tail",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 65536, is_var=True),
        "n_heads": axis("Attention heads a rank holds.", 1, 256),
        "head_dim": axis("Width of a head.", 16, 256, multiple_of=16),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "width": derived_axis("A rank's attention columns: the output projection's.", "n_heads * head_dim"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
    },
    constraints=("hidden_size % tp_size == 0",),
    inputs={
        "attn": TensorSpec(
            description="This rank's heads of the attention output; they become g_r, in place.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            # one bf16 rounding of attn_r * rsqrt(...) * sigmoid(gate_r), whose reciprocal square root and sigmoid a
            # kernel may compute an fp32 rounding apart from the reference's: a neighbouring bf16 value at a tie
            error_bounds=GEMM_BF16_SNR,
        ),
        "gate": TensorSpec(
            description="This rank's heads of the output gate, before its sigmoid.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "o_weight": TensorSpec(
            description="This rank's columns of the output projection.",
            shape=("hidden_size", "width"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="width"),
            lifetime="weight",
        ),
        "stream": TensorSpec(
            description="The residual stream before the attention boundary, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_FP32,
            distribution=_FINITE,
            shared=True,
        ),
        "alpha": TensorSpec(
            description="The gated residual's stream coefficient, per channel.",
            shape=("hidden_size",),
            dtype=_FP32,
            distribution=_GATE,
            lifetime="weight",
            shared=True,
        ),
        "beta": TensorSpec(
            description="The gated residual's branch coefficient, per channel.",
            shape=("hidden_size",),
            dtype=_FP32,
            distribution=_GATE,
            lifetime="weight",
            shared=True,
        ),
        "norm_weight": TensorSpec(
            description="The pre-FFN RMSNorm's gain, before gain_center is added.",
            shape=("hidden_size",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        "o_eps": ScalarSpec(
            description="The o-norm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(1e-12, 1e-3),
            default=1e-5,
        ),
        "post_eps": ScalarSpec(
            description="The post-attention RMSNorm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(1e-12, 1e-3),
            default=1e-8,
        ),
        "pre_eps": ScalarSpec(
            description="The pre-FFN RMSNorm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(1e-12, 1e-3),
            default=1e-5,
        ),
        "gain_center": ScalarSpec(
            description="Added to norm_weight: 1 for a zero-centered gain.",
            dtype=DType.FLOAT32,
            values=(0.0, 1.0),
            default=1.0,
        ),
    },
    outputs={
        "ffn_in": TensorSpec(
            description="The MoE block's input, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="attn"),
            # a kernel may round an element of a rank's partial or of the reduced projection apart from the
            # reference's at a tie of its bf16 rounding (the GEMM's and the ranks' sums in another order); the
            # norms carry that into the row: the GEMM's common SQNR bound (bf16) holds it whatever the rows' size
            error_bounds=GEMM_BF16_SNR,
        ),
        "new_stream": TensorSpec(
            description="The residual stream after the attention boundary, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="stream"),
            # the same rounding of the reduced projection, scaled by beta into the float32 stream
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's gate: rows of the wider QKV + gate projection's output
            "strided_rows": LayoutVariant(
                layouts={"gate": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MuseSparkAttnTailReference(),
    baseline=MuseSparkAttnTailBaseline(),
)

CONTRACTS = (MUSE_SPARK_ATTN_TAIL,)
