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
    derived_axis,
)
from aklr.plugins.sglang.layers.k3_fp8_linear.baseline import (
    KimiK3Fp8LinearBaseline,
    KimiK3Fp8MoeFrontBaseline,
    KimiK3Mxfp8LinearBaseline,
    KimiK3Mxfp8MoeFrontBaseline,
)
from aklr.plugins.sglang.layers.k3_fp8_linear.reference import (
    KimiK3Fp8LinearReference,
    KimiK3Fp8MoeFrontReference,
    KimiK3Mxfp8LinearReference,
    KimiK3Mxfp8MoeFrontReference,
)

__all__ = [
    "CONTRACTS",
    "KIMI_K3_FP8_LINEAR",
    "KIMI_K3_FP8_MOE_FRONT",
    "KIMI_K3_MXFP8_LINEAR",
    "KIMI_K3_MXFP8_MOE_FRONT",
]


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


# sglang 1.0.0's merged MoE front, [shared gate_up | router | latent down_proj] in one launch: the gate_up and latent
# rows from their fp8 copies, the router's from its own bf16 rows (no precedent quantizes a router)
def _fp8_rows(rows: str, what: str) -> dict[str, TensorSpec]:
    weight, scale = KIMI_K3_FP8_LINEAR.inputs["weight"], KIMI_K3_FP8_LINEAR.inputs["weight_scale"]
    return {
        f"{what}_weight": weight.model_copy(update={"shape": (rows, "model_dim")}),
        f"{what}_scale": scale.model_copy(update={"shape": (rows,)}),
    }


def _front_shuffled(is_shuffled: bool) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{w}.is_shuffled", expected_value=is_shuffled)
        for w in ("gate_up_weight", "latent_weight")
    )


KIMI_K3_FP8_MOE_FRONT = OpContract(
    contract_id="kimi_k3_fp8_moe_front@1.0",
    description=(
        "sglang 1.0.0's merged Kimi-K3 MoE front in float32, out = x @ [gate_up | router | latent]^T: the gate_up and "
        "latent rows read from their fp8 copies (as kimi_k3_fp8_linear@1.0's weight and weight_scale each), the "
        "router's from router_weight in bf16; the products summed in float32."
    ),
    op_type="k3_fp8_linear",
    axes={
        "n_tokens": KIMI_K3_FP8_LINEAR.axes["n_tokens"],
        "model_dim": KIMI_K3_FP8_LINEAR.axes["model_dim"],
        "gate_up_rows": axis(
            "The shared experts' [gate | up] rows (1536 at TP8).", 32, 32768, multiple_of=32
        ),
        "router_rows": axis("The router's rows, an expert each (896).", 32, 32768, multiple_of=32),
        "latent_rows": axis("The latent down_proj's rows (3584).", 32, 32768, multiple_of=32),
        "front_dim": derived_axis("out's columns.", "gate_up_rows + router_rows + latent_rows"),
    },
    inputs={
        "x": KIMI_K3_FP8_LINEAR.inputs["x"],
        **_fp8_rows("gate_up_rows", "gate_up"),
        "router_weight": TensorSpec(
            description="The router's bf16 rows (a view of sglang's merged front weight).",
            shape=("router_rows", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        **_fp8_rows("latent_rows", "latent"),
    },
    outputs={
        "out": TensorSpec(
            description="[gate_up | router | latent] of the rows, float32.",
            shape=("n_tokens", "front_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_front_shuffled(False)),
            "shuffled_16x16": LayoutVariant(
                layouts={w: Preshuffle(tile=(16, 16)) for w in ("gate_up_weight", "latent_weight")},
                detect_facts=_front_shuffled(True),
            ),
        }
    ),
    reference=KimiK3Fp8MoeFrontReference(),
    baseline=KimiK3Fp8MoeFrontBaseline(),
)

# W8A8 for the rows where the projection is MFMA-bound (a c48 verify step's 384): x quantized to MXFP8 every call
# (SGLang's ROCm rounding, as vLLM's W8A8 kernels round), the weight held in MXFP8, both on the scaled MFMA
KIMI_K3_MXFP8_LINEAR = OpContract(
    contract_id="kimi_k3_mxfp8_linear@1.0",
    description=(
        "out = q(x) @ deq(weight)^T in MXFP8: every 32 values of a row along K one block, its e8m0 scale the smallest "
        "power of two at least amax / 448 in float32 (byte ((bits(max(amax, 1e-10) * fp32(1 / 448)) + 0x7FFFFF) >> 23), "
        "clamped to 1..254), its float8_e4m3fn codes the values over the scale rounded to nearest even; x quantized so "
        "on every call, the weight held so in the scaled MFMA's tiled order; the products summed in float32, then "
        "rounded to out's dtype."
    ),
    op_type="k3_fp8_linear",
    axes={
        "n_tokens": KIMI_K3_FP8_LINEAR.axes["n_tokens"],
        "model_dim": KIMI_K3_FP8_LINEAR.axes["model_dim"],
        "out_dim": KIMI_K3_FP8_LINEAR.axes["out_dim"],
        "model_blocks": derived_axis("model_dim's 32-wide MXFP8 blocks.", "model_dim // 32"),
    },
    inputs={
        "x": KIMI_K3_FP8_LINEAR.inputs["x"],
        "weight": TensorSpec(
            description="The weight's MXFP8 codes in the scaled MFMA's operand order, viewed [out_dim, model_dim]: "
            "[out_dim / 16][model_dim / 128][64][32], a 16-row tile's 128-K chunk 64 lanes of 32 codes, lane 16 g + r "
            "holding row r's K 16 g .. + 15 then 64 + 16 g .. + 15.",
            shape=("out_dim", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "weight_scale": TensorSpec(
            description="The weight's e8m0 block scales, viewed [out_dim, model_blocks]: [out_dim / 16][64][model_dim / "
            "128], lane 16 b + r of a 16-row tile holding row r's scale of K block b of every chunk, chunk by chunk.",
            shape=("out_dim", "model_blocks"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E8M0,)),
            # codes about N(0, 1) times these: weights about LeCun normal at model_dim 7168
            distribution=LogUniformDistribution(log2_lo=-8, log2_hi=-6),
            lifetime="weight",
        ),
    },
    outputs={
        "out": KIMI_K3_FP8_LINEAR.outputs["out"],
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3Mxfp8LinearReference(),
    baseline=KimiK3Mxfp8LinearBaseline(),
)


# sglang 1.0.0's merged MoE front at the MFMA-bound rows: the gate_up and latent rows in MXFP8 against x quantized as
# kimi_k3_mxfp8_linear@1.0 quantizes it, the router's bf16 rows against x itself
def _mx_rows(rows: str, what: str) -> dict[str, TensorSpec]:
    weight, scale = KIMI_K3_MXFP8_LINEAR.inputs["weight"], KIMI_K3_MXFP8_LINEAR.inputs["weight_scale"]
    return {
        f"{what}_weight": weight.model_copy(update={"shape": (rows, "model_dim")}),
        f"{what}_scale": scale.model_copy(update={"shape": (rows, "model_blocks")}),
    }


KIMI_K3_MXFP8_MOE_FRONT = OpContract(
    contract_id="kimi_k3_mxfp8_moe_front@1.0",
    description=(
        "sglang 1.0.0's merged Kimi-K3 MoE front in float32, out = [q(x) @ deq(gate_up)^T | x @ router^T | q(x) @ "
        "deq(latent)^T]: the gate_up and latent rows held in MXFP8 and x quantized to MXFP8 on every call (each as "
        "kimi_k3_mxfp8_linear@1.0's weight, weight_scale and x), the router's rows bf16 against x itself; the products "
        "summed in float32."
    ),
    op_type="k3_fp8_linear",
    axes={
        "n_tokens": KIMI_K3_FP8_LINEAR.axes["n_tokens"],
        "model_dim": KIMI_K3_FP8_LINEAR.axes["model_dim"],
        "gate_up_rows": KIMI_K3_FP8_MOE_FRONT.axes["gate_up_rows"],
        "router_rows": KIMI_K3_FP8_MOE_FRONT.axes["router_rows"],
        "latent_rows": KIMI_K3_FP8_MOE_FRONT.axes["latent_rows"],
        "model_blocks": KIMI_K3_MXFP8_LINEAR.axes["model_blocks"],
        "front_dim": KIMI_K3_FP8_MOE_FRONT.axes["front_dim"],
    },
    inputs={
        "x": KIMI_K3_FP8_LINEAR.inputs["x"],
        **_mx_rows("gate_up_rows", "gate_up"),
        "router_weight": KIMI_K3_FP8_MOE_FRONT.inputs["router_weight"],
        **_mx_rows("latent_rows", "latent"),
    },
    outputs={
        "out": KIMI_K3_FP8_MOE_FRONT.outputs["out"],
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3Mxfp8MoeFrontReference(),
    baseline=KimiK3Mxfp8MoeFrontBaseline(),
)

CONTRACTS = (KIMI_K3_FP8_LINEAR, KIMI_K3_FP8_MOE_FRONT, KIMI_K3_MXFP8_LINEAR, KIMI_K3_MXFP8_MOE_FRONT)
