# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half between vLLM's decode glue and its post-MoE all-reduce (``DecodeGlue.run``,
``models/minimax_m3/amd/glue/decode.py``): vLLM runs aiter's two MoE stages on the glue's sort
(``AiterMoe.run_sorted``), bf16 activations and MXFP4 experts below 256 rows, and the MXFP8 shared expert on the
glue's MXFP8 copy of the rows (``shared_decode``: two MXFP8 GEMMs with a SwiGLU and MXFP8 quant between them, on a
side stream at 64 rows and fewer), then adds the two (``routed + sh``). ``minimax_m3_routed_shared_moe`` is all of
it: the shared expert inside the routed experts' two launches, as vLLM's fused path (``SharedWeights.fused1``) runs
it when its aiter takes a dense shared expert there.

The op takes the routes and their sorted layout as the glue hands them (aiter's ``moe_sorting``'s), and sorts
nothing. It takes the glue's zeroed ``moe_buf`` too, which vLLM's routed call adds its rows into: the glue zeroes it
in its own launch, so the stretch the op replaces is handed it zeroed.

The routes, their layout and the rows' MXFP8 copy agree as the glue hands them, which no core distribution draws:
each input's distribution bounds it alone (a draw of each apart keeps a kernel's reads and writes in bounds, the
sanitizer's inputs), and bench times the op on served steps' routes, which agree (``trace.py``: a row's experts as
serving chose them, their layout and the rows' copy computed from them)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP8_SNR,
    Distribution,
    DrawnIntRangeDistribution,
    DType,
    E8M0Scales,
    FiniteDistribution,
    IntRangeDistribution,
    LeadingFiniteDistribution,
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
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.moe_half.baseline import MinimaxM3RoutedSharedMoeBaseline
from aklr.plugins.vllm.models.minimax_m3.moe_half.reference import MinimaxM3RoutedSharedMoeReference

__all__ = ["CONTRACTS", "MINIMAX_M3_ROUTED_SHARED_MOE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# no entry filled: every value 0
_ZEROS = LeadingFiniteDistribution(filled=0, dim=0)


# The routes and their layout, each bounded alone: a row's experts distinct and below n_experts; a sorted entry
# slot << 24 | row drawn with the slot 0 and the row at most n_tokens, a routed row's or the padding's (a kernel's
# reads and writes by row in bounds on any of them); a block's expert below n_experts; the padded entries
# (num_valid_ids) at least n_tokens and at most sorted_rows, drawn at sorted_rows so that every block runs.
_EXPERT_IDS = IntRangeDistribution(lo=0, hi="n_experts - 1")
_SORTED_IDS = IntRangeDistribution(lo=0, hi="n_tokens")
_VALID_IDS = DrawnIntRangeDistribution(
    lo="n_tokens", hi="sorted_rows", draw_lo="sorted_rows", draw_hi="sorted_rows"
)
# the rows' MXFP8 copy's scales: about N(0, 1) rows' (a 1 x 32 block's amax 2-4, its scale 2 ** -7)
_MX_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=-6)


def _e8m0_scale_distribution(fan_in: str, shift: int = 0) -> Distribution:
    # fused_moe's: a block scale around 1 / sqrt(fan_in); the gate-up's 4x larger, so that the clamp binds
    return LogUniformDistribution(
        log2_lo=f"{shift - 5} - bit_length({fan_in}) // 2",
        log2_hi=f"{shift + 1} - bit_length({fan_in}) // 2",
    )


def _facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{w}.is_shuffled", expected_value=shuffled)
        for w in ("w1", "w2")
    )


_SHUFFLED_SCALES = E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True)

MINIMAX_M3_ROUTED_SHARED_MOE = OpContract(
    contract_id="minimax_m3_routed_shared_moe@1.0",
    description=(
        "out = bf16(moe + shared): moe each row through its top-k experts (w1's gate rows then up rows, the clamped "
        "SwiGLU gate * sigmoid(1.702 gate) * (up + 1), w2), weighted by its routing weights after the down "
        "projection and summed, on bf16 activations and MXFP4 experts (aiter's a16w4 MoE); shared the MXFP8 shared "
        "expert through the same SwiGLU on the same bf16 rows, its intermediate size the routed experts'. vLLM's "
        "own path (the baseline) runs the shared expert on the glue's MXFP8 copy of the rows (x_q, x_scale) with an "
        "MXFP8 intermediate; an op may read the rows themselves, as vLLM's fused path does. The sorted layout is "
        "aiter's moe_sorting's of topk_ids and topk_weights, and x_q and x_scale are hidden_states' MXFP8 copy; an "
        "op's reads and writes stay in bounds on any inputs each in its own distribution, whether they agree or not."
    ),
    op_type="moe_half",
    axes={
        "n_tokens": axis("Rows of the decode step.", 1, 255, is_var=True),
        "model_dim": axis("Hidden size.", 512, 16384, multiple_of=512),
        "n_experts": axis("Routed experts on this rank.", 1, 1024),
        "topk": axis("Experts a row.", 1, 32),
        "inter_dim": axis("Expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
        "sorted_rows": axis(
            "Sorted entries: every route, each expert's padding to 16-row blocks (aiter's moe_sorting).",
            16,
            65536,
            is_var=True,
        ),
        "sorted_blocks": axis("16-row blocks of the sorted entries.", 1, 4096, is_var=True),
    },
    constraints=(
        "topk <= n_experts",
        "sorted_rows == (n_tokens * topk + n_experts * 16 - topk + 15) // 16 * 16",
        "sorted_blocks * 16 == sorted_rows",
    ),
    inputs={
        "hidden_states": TensorSpec(
            description="The normed rows the glue writes: the routed and the shared experts' gate-up input.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "x_q": TensorSpec(
            description=(
                "hidden_states rounded to MXFP8, e4m3 codes, as the glue writes them beside the rows (a 1 x 32 "
                "block's scale 2 ** ceil(log2(amax / 448))): vLLM's shared expert's input."
            ),
            shape=("n_tokens", "model_dim"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "x_scale": TensorSpec(
            description="x_q's e8m0 scale per 1 x 32 block.",
            shape=("n_tokens", "model_blocks"),
            dtype=_E8M0,
            distribution=_MX_SCALES,
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "topk_weights": TensorSpec(
            description="Routing weight of each chosen expert (the routed scale in it).",
            shape=("n_tokens", "topk"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts a row, distinct within a row.",
            shape=("n_tokens", "topk"),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=0, hi="n_experts - 1", distinct=True),
        ),
        "sorted_ids": TensorSpec(
            description=(
                "The routes sorted by expert: slot << 24 | row, each expert's in row order and padded to whole 16-row "
                "blocks with topk << 24 | n_tokens."
            ),
            shape=("sorted_rows",),
            dtype=_I32,
            distribution=_SORTED_IDS,
        ),
        "sorted_weights": TensorSpec(
            description="Each sorted entry's routing weight; 0 on padding.",
            shape=("sorted_rows",),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "sorted_expert_ids": TensorSpec(
            description="Each 16-row block's expert.",
            shape=("sorted_blocks",),
            dtype=_I32,
            distribution=_EXPERT_IDS,
        ),
        "num_valid_ids": TensorSpec(
            description="[the sorted entries with their padding, n_tokens].",
            shape=(2,),
            dtype=_I32,
            distribution=_VALID_IDS,
        ),
        "moe_buf": TensorSpec(
            description=(
                "The glue's moe_buf, zeros: the glue zeroes it in its own launch for vLLM's routed call to add its "
                "rows into (aiter's stage 2, atomically), and hands it over with the sort. out does not depend on it; "
                "an op may leave it."
            ),
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=_ZEROS,
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("model_dim", 2),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("inter_dim"),
            lifetime="weight",
        ),
        "shared_w1": TensorSpec(
            description="The shared expert's gate-up projection, e4m3 codes: gate rows, then up rows.",
            shape=("gate_up_rows", "model_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "shared_w1_scale": TensorSpec(
            description=(
                "Per 1 x 32 block of shared_w1, row-major as vLLM keeps it for its shared GEMMs; drawn 2x the routed "
                "experts' (an e4m3 code about a third of an e2m1 one), so that the clamp binds about as often."
            ),
            shape=("gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("model_dim", 3),
            lifetime="weight",
        ),
        "shared_w2": TensorSpec(
            description="The shared expert's down projection, e4m3 codes.",
            shape=("model_dim", "inter_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "shared_w2_scale": TensorSpec(
            description=(
                "Per 1 x 32 block of shared_w2, row-major; drawn 4x the routed experts', so that the shared rows are "
                "about as large as the routed sum."
            ),
            shape=("model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("inter_dim", 2),
            lifetime="weight",
        ),
        "swiglu_limit": ScalarSpec(
            description="Clamped SwiGLU bound: gate at most this, up within +/- this.",
            dtype=DType.FLOAT32,
            interval=(7.0, 7.0),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The routed experts' weighted sum plus the shared expert's rows.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            # the shared half's floor, an MXFP8 MoE's: vLLM's path, which rounds the rows and the shared
            # intermediate to MXFP8, is at 28 dB on these draws (16 and 128 rows, in torch on the CPU), the routed
            # half alone (the shared rows dropped) at 3; the routed half's own error at bf16 activations is bf16
            # rounding alone, far inside it
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False)),
            # the shared expert's codes as vLLM's decode copies hold them (shuffle_weight (16, 16)), its scales
            # row-major as they hold those
            "shuffled_16x16": LayoutVariant(
                layouts={
                    "w1": Preshuffle(tile=(16, 16)),
                    "w2": Preshuffle(tile=(16, 16)),
                    "w1_scale": _SHUFFLED_SCALES,
                    "w2_scale": _SHUFFLED_SCALES,
                    "shared_w1": Preshuffle(tile=(16, 16)),
                    "shared_w2": Preshuffle(tile=(16, 16)),
                },
                detect_facts=_facts(True),
            ),
        }
    ),
    # bounded: stage 2 adds the top-k rows and the shared rows with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MinimaxM3RoutedSharedMoeReference(),
    baseline=MinimaxM3RoutedSharedMoeBaseline(),
)

CONTRACTS = (MINIMAX_M3_ROUTED_SHARED_MOE,)
