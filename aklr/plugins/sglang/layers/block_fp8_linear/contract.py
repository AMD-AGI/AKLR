# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's block-fp8 linear on gfx950's aiter route for a bf16 input: ``Fp8LinearMethod.apply`` of a layer
whose 128 x 128 block-fp8 weight sglang shuffled into aiter's 16 x 16 tiles at load (``aiter_bpreshuffled``),
which ``aiter_w8a8_block_fp8_linear`` runs as aiter's per-1 x 128 activation quantization and then its tuned
preshuffled GEMM. DeepSeek-V4's attention projections reach it: the fused wqkv_a (n 2048, k 7168) and wo_b
(n 7168, k 16384 under DP attention). The weight's block scale is sglang's fp32 one, or, for a layer whose fp32
scales are all powers of two (DeepSeek-V4-Pro's checkpoint), the same values as e8m0 bytes."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_FP8_E4M3_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    Preshuffle,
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
from aklr.plugins.sglang.layers.block_fp8_linear.baseline import BlockFp8LinearBaseline
from aklr.plugins.sglang.layers.block_fp8_linear.reference import BlockFp8LinearReference

__all__ = ["BLOCK_FP8_LINEAR", "CONTRACTS"]

_FINITE = FiniteDistribution()


def _w_shuffled(value: bool) -> LayoutFact:
    return LayoutFact(location="tensor_attr", name="w.is_shuffled", expected_value=value)


BLOCK_FP8_LINEAR = OpContract(
    contract_id="block_fp8_linear@1.0",
    description=(
        "out[m, n] = sum_k q(x)[m, k] * w[n, k] * w_scale[n // 128, k // 128], in bf16: x is bf16, quantized per "
        "1 x 128 to fp8 e4m3 as aiter's dynamic per-group quant does (scale = max(amax, 1e-10) / 448); w is fp8 "
        "e4m3 in aiter's 16 x 16 shuffle, with a scale per 128 x 128 block, fp32 or e8m0 (2**(byte - 127))."
    ),
    op_type="block_fp8_linear",
    axes={
        "m": axis("Rows in this call.", 1, 1 << 20, is_var=True),
        "n": axis("Output columns: the weight's rows.", 128, 262144, multiple_of=128),
        "k": axis("The reduction.", 128, 65536, multiple_of=128),
        "n_blocks": derived_axis("Rows of the weight's scales: one per 128 weight rows.", "n // 128"),
        "k_blocks": derived_axis("Scales per row: one per 128 columns of the reduction.", "k // 128"),
    },
    inputs={
        "x": TensorSpec(
            description="The activation, bf16, rows of unit stride.",
            shape=("m", "k"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "w": TensorSpec(
            description="The weight, [n, k] fp8 e4m3 as aiter's shuffle_weight(w, (16, 16)) lays it out.",
            shape=("n", "k"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_scale": TensorSpec(
            description="The weight's scale per 128 x 128 block, row-major: fp32, or e8m0 bytes of the same powers of two.",
            shape=("n_blocks", "k_blocks"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32, DType.FLOAT8_E8M0)),
            distribution=LogUniformDistribution(log2_lo=-12, log2_hi=-4),
            lifetime="weight",
        ),
    },
    outputs={
        # Kernels quantize x per 1 x 128 as aiter does, or with the scale rounded up to a power of two (an
        # MXFP8 GEMM's ue8m0 activation scale, which costs up to one bit of each code); they also differ in a
        # code's rounding on a tie of another computation order, in the fp32 summation order and in the one
        # rounding to bf16.
        "out": TensorSpec(
            description="q(x) @ (w * w_scale).T, bf16.",
            shape=("m", "n"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_FP8_E4M3_SNR,
        ),
    },
    # sglang marks the weight it shuffled at load (weight.is_shuffled); a row-major one goes to other GEMMs
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=(_w_shuffled(False),)),
            "shuffled_16x16": LayoutVariant(
                layouts={"w": Preshuffle(tile=(16, 16))}, detect_facts=(_w_shuffled(True),)
            ),
        }
    ),
    reference=BlockFp8LinearReference(),
    baseline=BlockFp8LinearBaseline(),
)

CONTRACTS = (BLOCK_FP8_LINEAR,)
