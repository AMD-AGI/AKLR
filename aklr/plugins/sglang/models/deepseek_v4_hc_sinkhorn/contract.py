# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's mHC mixing coefficients on HIP, as sglang's ``hc_mix_reduce_sinkhorn_vec`` computes them
(``kernels/ops/layernorm/mhc_boundary_hip.py``): the reduce of the boundary's split-K partials and the sinkhorn of
the copies' mix, which sglang runs inside the next norm's launch or alone."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, LogUniformDistribution, ToleranceBound
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.baseline import HcSinkhornBaseline
from aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.reference import HcSinkhornReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_HC_SINKHORN"]

_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
# fp32 against the float64 reference: the sums over the slices and the sinkhorn's normalisations round apart
_COEFFICIENTS = ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-5)

DEEPSEEK_V4_HC_SINKHORN = OpContract(
    contract_id="deepseek_v4_hc_sinkhorn@1.0",
    description=(
        "mix = sum_s part_mix[s], sq = sum_s part_sq[s]; r = 1 / sqrt(sq / k + rms_eps); "
        "pre = sigmoid(mix[:, :hc] * r * hc_scale[0] + hc_base[:hc]) + hc_eps; "
        "post = 2 * sigmoid(mix[:, hc:2hc] * r * hc_scale[1] + hc_base[hc:2hc]); "
        "c = mix[:, 2hc:] * r * hc_scale[2] + hc_base[2hc:] as [hc, hc]; comb = softmax(c) over its last axis + hc_eps, "
        "divided by its column sums + hc_eps; then sinkhorn_iters - 1 times its row sums + hc_eps, then its column "
        "sums + hc_eps, divide it. fp32."
    ),
    op_type="deepseek_v4_hc_sinkhorn",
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
            distribution=FiniteDistribution(),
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
            distribution=FiniteDistribution(),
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
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=HcSinkhornReference(),
    baseline=HcSinkhornBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_HC_SINKHORN,)
