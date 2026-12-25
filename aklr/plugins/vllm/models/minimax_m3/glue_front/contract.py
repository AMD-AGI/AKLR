# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode glue front on vLLM 0.35 (``DecodeGlue.launch``, ``models/minimax_m3/amd/glue/decode.py``): from
the unreduced o_proj partial to the MoE's inputs. vLLM's glue runs it as one launch, aiter's
``fused_all_reduce_rmsnorm_moe_route`` where aiter has it (every row count to 256), else its own FlyDSL kernel at 24-192
rows; other row counts take the stock chain (the fused all-reduce + residual + RMSNorm, the router, the top-k, aiter's
moe_sorting). The op is that stretch: the all-reduce of the partial, the residual add, Gemma's RMSNorm and its MXFP8
copy (the shared expert's input), the float32 router, sigmoid scores with the correction bias for the selection, the
top-k renormalized and scaled, aiter's sorted layout of the routes and the MoE's output buffer zeroed.

Two premises are stated here and not in the op's description, which the schema holds word for word:

- The four selected sigmoid scores of a row sum to at least 1e-20. aiter's carried kernel floors the sum there, so a
  row whose four selected logits are all below about -47 is not renormalized (the reference has no floor).
- ``sorted_ids`` and ``sorted_weights`` are defined up to ``num_valid_ids[0]`` entries and ``sorted_expert_ids`` up to
  ``num_valid_ids[0] / block_size`` blocks, as aiter's ``moe_sorting`` leaves them (its buffers are ``torch.empty``).
  A kernel need not write past them, and the reference's ``check`` compares those alone."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, LecunNormalDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.glue_front.baseline import MinimaxM3GlueFrontBaseline
from aklr.plugins.vllm.models.minimax_m3.glue_front.reference import MinimaxM3GlueFrontReference
from aklr.plugins.vllm.models.minimax_m3.post_moe.contract import BF16_STEP

__all__ = ["CONTRACTS", "MINIMAX_M3_GLUE_FRONT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

MINIMAX_M3_GLUE_FRONT = OpContract(
    contract_id="minimax_m3_glue_front@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own part. h = bf16(sum over ranks of "
        "part_r), the sums in float32 in rank order; s = h + residual in float32; residual_out = bf16(s); normed = "
        "bf16(s * rsqrt(mean(s**2) + eps) * (1 + norm_weight)); x_q, x_scale = normed in MXFP8 (an E8M0 scale a 32 "
        "values: the group's largest magnitude rounded up from 1.75 x 2**e, its exponent less 8); logits = normed @ "
        "router_weight.T in float32; the topk experts by sigmoid(logits) + correction_bias (ties to the lower "
        "expert), their weights sigmoid(logits) over their sum times routed_scaling_factor; sorted_ids, "
        "sorted_weights, sorted_expert_ids and num_valid_ids aiter's moe_sorting of the routes in blocks of "
        "block_size; moe_buf zero. Every output the same on every rank."
    ),
    op_type="glue_front",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 256, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 64, 8192, multiple_of=64),
        "n_experts": axis("Routed experts.", 16, 2048, multiple_of=16),
        "topk": axis("Experts a row (MiniMax-M3's 4).", 4, 4),
        "scale_columns": derived_axis("The MXFP8 scales a row: one a 32 values.", "hidden_size // 32"),
        "sorted_len": axis(
            "Entries of the sorted routes, as aiter's moe_sorting allocates them.", 16, 1 << 20, is_var=True
        ),
        "sorted_blocks": axis("Blocks of the sorted routes.", 1, 1 << 16, is_var=True),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
    },
    inputs={
        "part": TensorSpec(
            description="This rank's unreduced o_proj output.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": TensorSpec(
            description="The residual before the attention's sum, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        "norm_weight": TensorSpec(
            description="The post-attention norm's weight (Gemma: 1 + weight scales the rows).",
            shape=("hidden_size",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        "router_weight": TensorSpec(
            description="The router, float32 as vLLM holds it.",
            shape=("n_experts", "hidden_size"),
            dtype=_F32,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
            shared=True,
        ),
        "correction_bias": TensorSpec(
            description="The router's score-correction bias, added for the selection only.",
            shape=("n_experts",),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        "eps": ScalarSpec(
            description="The norm's epsilon.", dtype=DType.FLOAT32, interval=(1e-12, 1e-3), default=1e-6
        ),
        "routed_scaling_factor": ScalarSpec(
            description="The routed weights' scale.",
            dtype=DType.FLOAT32,
            interval=(0.0625, 16.0),
            default=2.0,
        ),
    },
    outputs={
        "residual_out": TensorSpec(
            description="bf16(s), the residual after the attention.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=BF16_STEP,
        ),
        "normed": TensorSpec(
            description="The normed rows (the router's and the routed experts' input).",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=BF16_STEP,
        ),
        "x_q": TensorSpec(
            description="The normed rows in MXFP8 (the shared expert's input): E4M3 values.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0.125),
        ),
        "x_scale": TensorSpec(
            description="x_q's E8M0 scales, one a 32 values.",
            shape=("n_tokens", "scale_columns"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
        "topk_ids": TensorSpec(
            description="Each row's experts.", shape=("n_tokens", "topk"), dtype=_I32, error_bounds=_EXACT
        ),
        "topk_weights": TensorSpec(
            description="Each row's expert weights, the routed scale in them.",
            shape=("n_tokens", "topk"),
            dtype=_F32,
            error_bounds=ToleranceBound(absolute_tolerance=1e-7, relative_tolerance=1e-5),
        ),
        "sorted_ids": TensorSpec(
            description="moe_sorting's entries: slot << 24 | row, padded to whole blocks with topk << 24 | rows.",
            shape=("sorted_len",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
        "sorted_weights": TensorSpec(
            description="The entries' weights, 0 on padding.",
            shape=("sorted_len",),
            dtype=_F32,
            error_bounds=_EXACT,
        ),
        "sorted_expert_ids": TensorSpec(
            description="Each block's expert.", shape=("sorted_blocks",), dtype=_I32, error_bounds=_EXACT
        ),
        "num_valid_ids": TensorSpec(
            description="[the padded entries, the rows].", shape=(2,), dtype=_I32, error_bounds=_EXACT
        ),
        "moe_buf": TensorSpec(
            description="The MoE's output buffer, zeroed.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
    },
    constraints=(
        # aiter's moe_sorting's buffers, in the glue's blocks of 16
        "sorted_len == ceil_div(n_tokens * topk + n_experts * 16 - topk, 16) * 16",
        "sorted_blocks * 16 == sorted_len",
    ),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MinimaxM3GlueFrontReference(),
    baseline=MinimaxM3GlueFrontBaseline(),
)

CONTRACTS = (MINIMAX_M3_GLUE_FRONT,)
