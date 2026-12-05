# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of Kimi-K3.1's latent MoE layer up to amd_kernels' 192 rows, as vLLM's Kimi-K3.1 image runs it
(``akr_moe.forward``, ``models/kimi_k3/amd/akr_moe.py``): amd_kernels' router and its latent down projection.

The layer's first two kernels read the same rows: the router (the gate's logits, aiter's biased top-k and the BM=16
sort of the chosen routes that amd_kernels' experts take, in aiter's presorted layout) and the routed experts' down
projection with aiter's MXFP4 quantizer in its epilogue (the experts' activations). The op is both: its outputs are
what ``akr_moe.forward`` hands the experts, in the same layouts."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    ToleranceBound,
    tolerance,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.baseline import KimiK3LatentMoeFrontSmallBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.reference import (
    KimiK3LatentMoeFrontSmallReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_LATENT_MOE_FRONT_SMALL"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_BYTES = DTypeSpec(any_of=(DType.UINT8,))
_FINITE = FiniteDistribution()
_WEIGHT = LecunNormalDistribution(fan_in="hidden_size")
# the reference's check holds each to what the kernel's own sums allow, then bit for bit
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _sorted(description: str, rows: str, dtype: DTypeSpec = _INT32) -> TensorSpec:
    return TensorSpec(description=description, shape=(rows,), dtype=dtype, error_bounds=_EXACT)


KIMI_K3_LATENT_MOE_FRONT_SMALL = OpContract(
    contract_id="kimi_k3_latent_moe_front_small@1.0",
    description=(
        "logits = float32(x @ gate_weight.T); s = 1 / (1 + 2^(float32(-log2(e) * logits))); each token's topk "
        "experts are those of the largest s + correction_bias, the largest first, equal ones by aiter's rank: "
        "topk_ids, and topk_weights their s times routed_scaling_factor / their sum (in slot order). The sort of "
        "the routes (token, slot) in aiter's presorted layout, blocks of 16 rows: the experts in order, each one's "
        "routes in (token, slot) order from a row that is a multiple of 16; a route's row holds token | slot << 24 "
        "in sorted_token_ids, its weight in sorted_weights and its token in m_indices, every other row n_tokens, 0 "
        "and n_tokens; sorted_expert_ids the expert of each block in use, 0 after; num_valid_ids (rows in use, "
        "n_tokens); reverse_sorted each route's row. latent = bf16(x @ down_weight.T), quantized per 32 columns: "
        "scales the e8m0 exponent of float32(amax * float32(1 / 6)) rounded up, at least 92; codes each value over "
        "2^(scale - 127) as e2m1 (to nearest, ties to even, at most 6, the sign kept), column 2i in a byte's low "
        "nibble and 2i + 1 in its high one. (amd_kernels' router with its sort and its latent down projection "
        "with aiter's MXFP4 quantizer.)"
    ),
    op_type="latent_moe_front_small",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "n_experts": axis("Routed experts the gate scores.", 1, 1024),
        "latent_size": axis("Width of the routed experts' latent rows.", 32, 8192, multiple_of=32),
        "topk": axis("Experts chosen per token.", 1, 1024),
        "n_routes": axis("Routes sorted: n_tokens * topk.", 1, 2**26, is_var=True),
        "n_rows": axis("Rows of the sorted arrays: aiter's presorted capacity.", 16, 2**27, is_var=True),
        "n_blocks": axis("Blocks of 16 sorted rows.", 1, 2**23, is_var=True),
        "n_counts": axis("Words of num_valid_ids.", 2, 2),
        "n_code_bytes": derived_axis("Bytes of a token's codes, two a byte.", "latent_size // 2"),
        "n_groups": derived_axis("Groups of 32 latent columns sharing a scale.", "latent_size // 32"),
    },
    constraints=(
        "topk <= n_experts",
        "n_routes == n_tokens * topk",
        # every route, and 15 padding rows for each expert that can be active, in whole blocks
        "n_rows == (n_routes + min(n_experts, n_routes) * 15 + 15) // 16 * 16",
        "n_blocks * 16 == n_rows",
    ),
    inputs={
        "x": TensorSpec(
            description="The layer's input rows (vLLM's hidden_states).",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "gate_weight": TensorSpec(
            description="The router's gate (vLLM's gate.weight), an expert a row.",
            shape=("n_experts", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=_WEIGHT,
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description="Per-expert bias added to the scores for the choice only (e_score_correction_bias).",
            shape=("n_experts",),
            dtype=_FLOAT32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "down_weight": TensorSpec(
            description="The routed experts' down projection (routed_expert_down_proj), in the checkpoint's rows.",
            shape=("latent_size", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=_WEIGHT,
            lifetime="weight",
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies every weight.",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
    },
    outputs={
        "topk_weights": TensorSpec(
            description="The chosen experts' unbiased scores, renormalized and scaled.",
            shape=("n_tokens", "topk"),
            dtype=_FLOAT32,
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts, by descending biased score.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            error_bounds=_EXACT,
        ),
        "sorted_token_ids": _sorted(
            "token | slot << 24 of each row's route; n_tokens in a padding row.", "n_rows"
        ),
        "sorted_weights": _sorted("Each row's route's weight; 0 in a padding row.", "n_rows", _FLOAT32),
        "sorted_expert_ids": _sorted("The expert of each block in use; 0 after.", "n_blocks"),
        "num_valid_ids": _sorted("(rows in use, n_tokens).", "n_counts"),
        "m_indices": _sorted("Each row's route's token; n_tokens in a padding row.", "n_rows"),
        "reverse_sorted": _sorted("The row of each route, by token * topk + slot.", "n_routes"),
        "codes": TensorSpec(
            description="The latent rows' e2m1 codes, two a byte.",
            shape=("n_tokens", "n_code_bytes"),
            dtype=_BYTES,
            error_bounds=_EXACT,
        ),
        "scales": TensorSpec(
            description="E8M0 exponent bytes at [token, group]; a group's scale is 2**(byte - 127).",
            shape=("n_tokens", "n_groups"),
            dtype=_BYTES,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3LatentMoeFrontSmallReference(),
    baseline=KimiK3LatentMoeFrontSmallBaseline(),
)

CONTRACTS = (KIMI_K3_LATENT_MOE_FRONT_SMALL,)
