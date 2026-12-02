# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE block as vLLM runs it on ROCm under expert parallelism, from a layer's normalized hidden rows to
its MoE output (``MuseSparkMoE.forward``, ``models/muse_spark/amd/model.py``), for layers whose experts are MXFP4.

vLLM runs it as about ten launches and a collective on every rank: the router's logits, the pooler, the routing
kernel, the pre-expert norm, the rank's experts (aiter's fused_moe: sort, two projections), the finalize of the
rank's routes, the all-reduce of the pooled rows over the group and the unpooler; the router, the pooler and the
unpooler are replicated, so every rank reads them whole. The op is that function as vLLM calls it: the replicated
weights stay the tensors vLLM holds, of which a kernel may read its rank's share alone, and the experts' weights
stay in the layouts vLLM holds them in for aiter."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP4_SNR,
    DType,
    E8M0Scales,
    ExpertMaskDistribution,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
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
from aklr.plugins.vllm.models.muse_spark.moe_block.baseline import MuseSparkMoeBlockBaseline
from aklr.plugins.vllm.models.muse_spark.moe_block.reference import MuseSparkMoeBlockReference

__all__ = ["CONTRACTS", "MUSE_SPARK_MOE_BLOCK"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """One per 1 x 32 block, around 1 / sqrt(fan-in), as fused_moe's draw."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _mxfp4_facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": 3}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


def _replicated(description: str, shape: tuple, dtype: DTypeSpec, fan_in: str | None = None) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=_FINITE if fan_in is None else LecunNormalDistribution(fan_in=fan_in),
        lifetime="weight",
        shared=True,
    )


def _scalar(description: str, default: float, **kwargs) -> ScalarSpec:
    return ScalarSpec(description=description, dtype=DType.FLOAT32, default=default, **kwargs)


MUSE_SPARK_MOE_BLOCK = OpContract(
    contract_id="muse_spark_moe_block@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with the same x and replicated weights and "
        "its own experts. pooled = bf16(x @ pool_weight.T). score = sigmoid(float32(x) @ router_weight.T); a row's "
        "routes are the topk experts of score + expert_bias, largest first, a tie to the lower expert, each "
        "weighted by its score over (the sum of the row's + division_eps), times route_scale (vLLM's "
        "MuseSparkRouter). h = bf16(RMSNorm(pooled) * (pre_norm_weight + pre_gain_center)), eps pre_eps. Each "
        "route to an expert expert_mask gives rank r is routed = bf16(down(mxfp4(bf16(silu(gate(mxfp4(h))) * "
        "up(mxfp4(h)))))) of that expert's MXFP4 weights (fused_moe's: fp4 values at an e8m0 scale per 32, MXFP4 "
        "activations); the other routes are zeros on rank r. With y = routed * (post_norm_weight + "
        "post_gain_center): p_r = bf16(sum over the routes of weight * y * rsqrt(mean(y**2) + post_eps)) (vLLM's "
        "finalize); out = bf16(bf16(sum over ranks of p_r) @ up_weight.T), the same on every rank. Sums over routes "
        "and over ranks are in float32 before their bf16 rounding."
    ),
    op_type="moe_block",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 65536, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "model_dim": axis("The pooled width: the experts' hidden size.", 2048, 16384, multiple_of=2048),
        "n_experts": axis("Experts each rank holds: w1's and w2's.", 2, 1024),
        "inter_dim": axis("Expert intermediate size.", 256, 16384, multiple_of=256),
        "global_experts": axis(
            "expert_mask's length: the group's routed experts, then vLLM's always-masked slot.", 3, 1025
        ),
        "routed_experts": derived_axis(
            "The group's routed experts: the router's rows.", "global_experts - 1"
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
        "topk": attr("Routes per row.", 8, 2, 4, default=8, param_name="topk"),
    },
    # vLLM's expert map gives each rank an equal share of the routed experts
    constraints=(
        "topk < global_experts",
        "n_experts * tp_size == global_experts - 1",
        "hidden_size % tp_size == 0",
        "model_dim % tp_size == 0",
    ),
    inputs={
        "x": TensorSpec(
            description="The hidden rows after the pre-FFN norm, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        "router_weight": _replicated(
            "The router, whole, with its output multiplier folded in, as every rank holds it in vLLM.",
            ("routed_experts", "hidden_size"),
            _FP32,
            "hidden_size",
        ),
        "expert_bias": TensorSpec(
            description="Added to the scores for the selection only.",
            shape=("routed_experts",),
            dtype=_FP32,
            # some experts ahead of the others, as a served step's routes are: a few experts a rank, not every one
            distribution=LogUniformDistribution(log2_lo="-6", log2_hi="-1"),
            lifetime="weight",
            shared=True,
        ),
        "pool_weight": _replicated(
            "The pooler, whole, as every rank holds it in vLLM.",
            ("model_dim", "hidden_size"),
            _BF16,
            "hidden_size",
        ),
        "pre_norm_weight": _replicated(
            "The pre-expert RMSNorm's gain, before pre_gain_center is added.", ("model_dim",), _BF16
        ),
        "expert_mask": TensorSpec(
            description="1 for the experts this rank holds, in the order w1 holds them; 0 in the last slot.",
            shape=("global_experts",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=ExpertMaskDistribution(local_experts="n_experts"),
            lifetime="weight",
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert of this rank: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("model_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert of this rank.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "post_norm_weight": _replicated(
            "The post-expert RMSNorm's gain, before post_gain_center is added; applied before the norm.",
            ("model_dim",),
            _BF16,
        ),
        "up_weight": _replicated(
            "The unpooler, whole, as every rank holds it in vLLM.",
            ("hidden_size", "model_dim"),
            _BF16,
            "model_dim",
        ),
        "division_eps": _scalar(
            "Added to the sum of a row's scores before the division.", 1e-15, interval=(0.0, 1e-3)
        ),
        "route_scale": _scalar("Multiplies the normalized scores.", 1.0, interval=(1e-3, 1e3)),
        "pre_eps": _scalar("The pre-expert RMSNorm's epsilon.", 1e-5, interval=(1e-12, 1e-3)),
        "pre_gain_center": _scalar(
            "Added to pre_norm_weight: 1 for a zero-centered gain.", 1.0, values=(0.0, 1.0)
        ),
        "post_eps": _scalar("The post-expert RMSNorm's epsilon.", 1e-8, interval=(1e-12, 1e-3)),
        "post_gain_center": _scalar(
            "Added to post_norm_weight: 1 for a zero-centered gain.", 1.0, values=(0.0, 1.0)
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The layer's MoE output, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="x", param_name="out_dtype"),
            # its MXFP4 activations, as fused_moe's: a pooled value a kernel rounds apart from the reference's (the
            # pooler's sum in another order) may take another fp4 code
            error_bounds=MOE_MXFP4_SNR,
        ),
    },
    # as vLLM holds the experts for aiter: shuffle_weight's 16 x 16 tiles, the scales shuffled
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_mxfp4_facts(False)),
            "shuffled_16x16": LayoutVariant(
                layouts={
                    "w1": Preshuffle(tile=(16, 16)),
                    "w2": Preshuffle(tile=(16, 16)),
                    "w1_scale": E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True),
                    "w2_scale": E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True),
                },
                detect_facts=_mxfp4_facts(True),
            ),
        }
    ),
    # the ranks sum their partials in rank order and every element is computed by one rank: no atomics
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MuseSparkMoeBlockReference(),
    baseline=MuseSparkMoeBlockBaseline(),
)

CONTRACTS = (MUSE_SPARK_MOE_BLOCK,)
