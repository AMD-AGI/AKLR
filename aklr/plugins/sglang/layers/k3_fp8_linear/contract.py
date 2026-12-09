# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 dense projection of sglang's decode rows read from an fp8 copy of its weight: the weight float8_e4m3fn
with a float32 scale an output row (per-channel, as ATOM's ptpc_fp8, vLLM's fp8_per_channel and AMD Quark's Kimi-K3
checkpoints hold it), the rows kept bf16. AKLR's sglang plugin makes the copy after the weights load
(``api.attach``) and routes the merged KDA in-projection and the MoE layer's merged front through it; its vLLM
plugin calls the same op."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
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
)
from aklr.plugins.sglang.layers.k3_fp8_linear.baseline import KimiK3Fp8LinearBaseline
from aklr.plugins.sglang.layers.k3_fp8_linear.reference import KimiK3Fp8LinearReference

__all__ = ["CONTRACTS", "KIMI_K3_FP8_LINEAR"]


def _shuffled(is_shuffled: bool) -> LayoutFact:
    return LayoutFact(location="tensor_attr", name="weight.is_shuffled", expected_value=is_shuffled)


KIMI_K3_FP8_LINEAR = OpContract(
    contract_id="kimi_k3_fp8_linear@1.0",
    description=(
        "out = x @ (weight * weight_scale[:, None])^T: weight's float8_e4m3fn codes, each row r scaled by "
        "weight_scale[r], against the bf16 rows of x, the products summed in float32, then rounded to out's dtype "
        "(bf16 for the KDA in-projection, float32 for the MoE front, which sglang 1.0.0 emits in float32)."
    ),
    op_type="k3_fp8_linear",
    axes={
        "n_tokens": axis("Rows of x: a decode or verify step's.", 1, 16384, is_var=True),
        "model_dim": axis("Width of x (7168 on Kimi-K3).", 512, 16384, multiple_of=512),
        "out_dim": axis(
            "Output columns: 6288 for sglang's merged KDA in-projection at TP8 ([q, k, v, g | f_a | b | pad]), 5120 "
            "for its MoE front's fp8 rows ([shared gate_up | latent down_proj]), 3584 for vLLM's latent down_proj.",
            16,
            32768,
            multiple_of=16,
            is_var=True,
        ),
    },
    inputs={
        "x": TensorSpec(
            description="The layer's normalized input rows.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="The projection's weight as float8_e4m3fn codes, row r of the bf16 weight divided by "
            "weight_scale[r] and rounded to nearest (saturating at 448), held as aiter's shuffle_weight(layout=(16, "
            "16)) leaves it.",
            shape=("out_dim", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "weight_scale": TensorSpec(
            description="A row's dequantization scale, max |row| / 448 of the bf16 weight.",
            shape=("out_dim",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # weight's rows are N(0, 1) codes: weights about LeCun normal, 2**-6.5 at model_dim 7168
            distribution=LogUniformDistribution(log2_lo=-7, log2_hi=-6),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="x @ (weight * weight_scale[:, None])^T.",
            shape=("n_tokens", "out_dim"),
            dtype=DTypeSpec(
                any_of=(DType.BFLOAT16, DType.FLOAT32), default=DType.BFLOAT16, param_name="out_dtype"
            ),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=(_shuffled(False),)),
            # aiter's preshuffled weight (as its gemm_a8w8_bpreshuffle reads it): a wave's 16-byte loads of a 16-row
            # tile are contiguous
            "shuffled_16x16": LayoutVariant(
                layouts={"weight": Preshuffle(tile=(16, 16))},
                detect_facts=(_shuffled(True),),
            ),
        }
    ),
    reference=KimiK3Fp8LinearReference(),
    baseline=KimiK3Fp8LinearBaseline(),
)

CONTRACTS = (KIMI_K3_FP8_LINEAR,)
