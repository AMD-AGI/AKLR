# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block past vLLM's decode glue (``MiniMaxM3MoE.forward``, ``models/minimax_m3/amd/model.py``): a
step of more rows than the glue's 256 (c48's decode, 48 requests of 8 rows: 384) takes vLLM's stock MoE. Its forward
runs the float32 router (``GateLinear``: the rows copied to float32, then a float32 GEMM), the shared expert on the
post-attention norm's MXFP8 copy of the rows (two MXFP8 GEMMs with the SwiGLU and its MXFP8 quant between them, on
the main stream past 256 rows), aiter's biased grouped top-k (four groups of 32, all kept: plain top-k), aiter's
``fused_moe`` (two sorts, the rows quantized to MXFP4 with their sort, the a4w4 gate-up and down stages), the routed
scale on the routed rows, the add, then the all-reduce. The op is all of it but the all-reduce, which the route
leaves vLLM's.

A premise the op's description does not state (the schema holds that text word for word): the four selected sigmoid
scores of a row sum to at least 1e-20. The kernel floors the sum there, so a row whose four selected logits are all
below about -47 is not renormalized (the reference has no floor)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    LecunNormalDistribution,
    MoeActiveBiasDistribution,
    Mxfp8RowsDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.minimax_m3.moe_half.contract import MINIMAX_M3_ROUTED_SHARED_MOE
from aklr.plugins.vllm.models.minimax_m3.moe_wide.baseline import MinimaxM3MoeWideBaseline
from aklr.plugins.vllm.models.minimax_m3.moe_wide.reference import MinimaxM3MoeWideReference

__all__ = ["CONTRACTS", "MINIMAX_M3_MOE_WIDE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
# the decode MoE half's: the experts' and the shared expert's weights as vLLM holds them, the SwiGLU's bound
_HALF = MINIMAX_M3_ROUTED_SHARED_MOE

# The experts a served step's routes read at each width the op serves, measured, none filled in from its neighbours:
# 107.6 of 128 at 384 rows, a layer's distinct experts a step over the 34 steps of rank 0's c48 window, averaged over
# the layers (the census trace of 12-13: the daily recipe's server, MiniMax-M3.1-Flash MXFP4 on vLLM 0.35, TP4, the
# daily's synthetic acceptance of 7 drafts, the MoE on vLLM's stock path). A width not measured routes over all of
# them: no served claim.
_SERVED_EXPERTS = {384: 108}


def _lookup(table: dict[int, int]) -> str:
    out = "n_experts"
    for rows, experts in sorted(table.items(), reverse=True):
        out = f"({experts} if n_tokens == {rows} else {out})"
    return f"({out} if n_experts == 128 else 0)"


_ACTIVE = _lookup(_SERVED_EXPERTS)


def _rows(field: str) -> Mxfp8RowsDistribution:
    # the rows and the norm's MXFP8 copy of them, drawn alike: the router and the routed experts read the rows,
    # vLLM's shared expert the copy
    return Mxfp8RowsDistribution(field=field)


# The bound, vLLM's own path's less 1.5 dB. That path is a4w4 past 256 rows: it rounds the rows and the gate-up stage's
# output to MXFP4 (e2m1 codes, an e8m0 scale a 32 values) for its two routed stages, and the shared expert's rows and
# intermediate to MXFP8. Against the unrounded arithmetic (the reference) it is at 15.6 dB on these draws (its routed
# half alone at 12.2, its shared half at 25.5; 257, 384 and 512 rows, three draws each, within 0.03 dB: torch on the
# CPU, aiter's MXFP4 rule emulated), other MXFP4 scale rules at 15.3 to 15.5 (OCP's floor without aiter's round-up, a
# ceiling that never saturates), bf16 activations at 28.0. MOE_MXFP4_SNR's 10 dB, the decode half's bound, would pass
# routes gone wrong: 14 dB passes a rounding about as fine as vLLM's or finer and fails the routed scale left out (8.9
# dB), the selection without the bias at 384 rows (7.1 to 7.5), the shared expert left out (2.3), 2% of the routes
# sent to the next expert (13.6) and 5% (11.5); 1% (14.5) is past what one SNR over the block can tell. The routed
# scale is applied once: a kernel may fold it into the routes' weights, and then neither its routed stages nor the add
# apply it again (applied twice, the routed half is off by 2x, which the bound fails as it fails the scale left out).
MOE_A4W4_SNR = SqnrBound(min_sqnr_db=14.0)

MINIMAX_M3_MOE_WIDE = OpContract(
    contract_id="minimax_m3_moe_wide@1.0",
    description=(
        "out = bf16(routed_scaling_factor * moe + shared), this rank's MoE block before its all-reduce. Routes: "
        "logits = hidden_states @ router_weight.T in float32; each row's topk experts by sigmoid(logits) + "
        "correction_bias (ties to the lower expert), weighted sigmoid(logits) over their sum. moe each row through "
        "its experts (w1's gate rows then up rows, the clamped SwiGLU gate * sigmoid(1.702 gate) * (up + 1), w2), "
        "weighted after the down projection and summed: MXFP4 experts on activations a kernel may round to MXFP4 as "
        "aiter's a4w4 MoE does past 256 rows. shared the MXFP8 shared expert through the same SwiGLU on the same "
        "rows (vLLM's reads x_q and x_scale, their MXFP8 copy), its intermediate size the routed experts'. The "
        "correction bias keeps the routes on as many experts as a served step reads at the width (108 of 128 at 384 "
        "rows, measured), the router LeCun-normal."
    ),
    op_type="moe_wide",
    axes={
        "n_tokens": axis(
            "Rows of the step, past vLLM's decode glue's 256 (its AITER_MAX_ROWS) and to its SP prefill's 1024.",
            257,
            1024,
            is_var=True,
        ),
        **{
            name: _HALF.axes[name]
            for name in (
                "model_dim",
                "n_experts",
                "inter_dim",
                "gate_up_rows",
                "model_blocks",
                "inter_blocks",
            )
        },
    },
    constraints=("topk <= n_experts",),
    attrs={"topk": attr("Experts a row (MiniMax-M3's 4).", 4, default=4, param_name="topk")},
    inputs={
        "hidden_states": TensorSpec(
            description="The post-attention norm's rows: the router's and the routed experts' input.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=_rows("rows"),
        ),
        "x_q": TensorSpec(
            description=(
                "hidden_states rounded to MXFP8, e4m3 codes, as the norm writes them beside the rows (a 1 x 32 "
                "block's scale 2 ** ceil(log2(amax / 448))): vLLM's shared expert's input (``shared_prequant``)."
            ),
            shape=("n_tokens", "model_dim"),
            dtype=_FP8,
            distribution=_rows("codes"),
        ),
        "x_scale": TensorSpec(
            description="x_q's e8m0 scale per 1 x 32 block.",
            shape=("n_tokens", "model_blocks"),
            dtype=_E8M0,
            distribution=_rows("scales"),
        ),
        "router_weight": TensorSpec(
            description="The router, float32 as vLLM holds it.",
            shape=("n_experts", "model_dim"),
            dtype=_F32,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description=(
                "The router's score-correction bias, added for the selection only; drawn to keep every row's "
                "experts among as many as a served step reads at the width (108 of 128 at 384 rows, measured: the "
                "census trace of 12-13 on the daily recipe's server), all of them at a width not measured."
            ),
            shape=("n_experts",),
            dtype=_F32,
            distribution=MoeActiveBiasDistribution(experts="n_experts", active=_ACTIVE),
            lifetime="weight",
        ),
        **{
            name: _HALF.inputs[name]
            for name in (
                "w1",
                "w2",
                "w1_scale",
                "w2_scale",
                "shared_w1",
                "shared_w1_scale",
                "shared_w2",
                "shared_w2_scale",
            )
        },
        "routed_scaling_factor": ScalarSpec(
            description="The routed experts' scale (MiniMax-M3's 2), on their weighted sum, not the shared rows.",
            dtype=DType.FLOAT32,
            interval=(2.0, 2.0),
        ),
        "swiglu_limit": _HALF.inputs["swiglu_limit"],
    },
    outputs={
        "out": TensorSpec(
            description=(
                "This rank's partial of the MoE block: the routed experts' weighted sum times the routed scale, "
                "plus the shared expert's rows; vLLM all-reduces it after."
            ),
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            error_bounds=MOE_A4W4_SNR,
        )
    },
    # the routed experts' codes and scales preshuffled as vLLM's aiter MoE holds them, the shared expert's codes as
    # vLLM's aiter MXFP8 linear preshuffles them in place (its scales row-major): the decode MoE half's
    layout_variants=_HALF.layout_variants,
    # bounded: aiter's stage 2 adds the top-k rows with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MinimaxM3MoeWideReference(),
    baseline=MinimaxM3MoeWideBaseline(),
)

CONTRACTS = (MINIMAX_M3_MOE_WIDE,)
