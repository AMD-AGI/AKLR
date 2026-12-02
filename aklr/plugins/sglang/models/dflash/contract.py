# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a DFLASH draft's MLA layers run around their attention on sglang's ROCm path (srt/models/dflash.py's
DFlashMLAAttention on srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py), in sglang's
own layouts. Kimi-K3.1's draft: 96 query heads under decode context parallelism, 512 latent values and 64
rotated ones a head."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
    StridedRows,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.models.dflash.baseline import MlaQkRopeCatBaseline
from aklr.plugins.sglang.models.dflash.reference import NOPE_DIM, ROPE_DIM, MlaQkRopeCatReference

__all__ = ["CONTRACTS", "MLA_QK_ROPE_CAT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FINITE = FiniteDistribution()
# The copied columns are exact; a rotated value is two float32 products' sum rounded to bf16, which a
# kernel that contracts the sum into an fma (aiter's) rounds the other way at a tie.
_PACKED = SqnrBound(min_sqnr_db=60.0)
# FP8 keeps three mantissa bits: a rotated value a bf16 step off is rarely another FP8 value, then a step off.
_CAST = SqnrBound(min_sqnr_db=40.0)
_MAX_POSITIONS = 2**24


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


MLA_QK_ROPE_CAT = OpContract(
    contract_id="mla_qk_rope_cat@1.0",
    description=(
        "An absorbed MLA attention's inputs packed for its kernel, RoPE applied on the way: per token, each "
        f"query head as [q_nope | R(q_rope)] and the key as [k_nope | R(k_rope)], {NOPE_DIM} latent values "
        f"then {ROPE_DIM} rotated ones. R turns the interleaved pairs (2i, 2i + 1) by cos_cache and sin_cache "
        "at the token's position: (x0 cos - x1 sin, x1 cos + x0 sin). The key's two parts also as an FP8 KV cache "
        "stores them: torch's cast to float8_e4m3fn (round to nearest even; what rounds to 480 or more, NaN). The "
        "inputs stay as they are."
    ),
    op_type="dflash",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads of a token: every DCP rank's.", 1, 1024),
        "n_queries": axis(
            "Query heads of every token: the rows of q_nope and q_rope.", 1, 2**26, is_var=True
        ),
        "n_positions": axis("Rows of the rotary tables.", 1, _MAX_POSITIONS, is_var=True, any_size=True),
    },
    constraints=("n_queries == n_tokens * n_heads",),
    inputs={
        "q_nope": TensorSpec(
            description=(
                f"The absorbed queries, {NOPE_DIM} values a head, a head after a head: head h of token t at "
                "t * n_heads + h."
            ),
            shape=("n_queries", 1, NOPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_rope": TensorSpec(
            description=(
                f"The queries' RoPE part, {ROPE_DIM} values a head, laid out as q_nope (sglang's are the last "
                "columns of q_b_proj's heads)."
            ),
            shape=("n_queries", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "k_nope": TensorSpec(
            description="Each token's normalized latent key.",
            shape=("n_tokens", 1, NOPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "k_rope": TensorSpec(
            description="Each token's key RoPE part (sglang's is the last columns of the kv_a projection).",
            shape=("n_tokens", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "positions": TensorSpec(
            description="Each token's position: its row of the rotary tables.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "cos_cache": TensorSpec(
            description="The rotary cosines, a row per position and a column per RoPE pair.",
            shape=("n_positions", ROPE_DIM // 2),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "sin_cache": TensorSpec(
            description="The rotary sines, as cos_cache.",
            shape=("n_positions", ROPE_DIM // 2),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
    },
    outputs={
        "q": TensorSpec(
            description="Each token's query heads, packed.",
            shape=("n_tokens", "n_heads", NOPE_DIM + ROPE_DIM),
            dtype=_BF16,
            error_bounds=_PACKED,
        ),
        "k": TensorSpec(
            description="Each token's key, packed.",
            shape=("n_tokens", 1, NOPE_DIM + ROPE_DIM),
            dtype=_BF16,
            error_bounds=_PACKED,
        ),
        "k_nope_fp8": TensorSpec(
            description="k_nope cast to FP8.",
            shape=("n_tokens", 1, NOPE_DIM),
            dtype=_FP8,
            error_bounds=_CAST,
        ),
        "k_rope_fp8": TensorSpec(
            description="R(k_rope) cast to FP8.",
            shape=("n_tokens", 1, ROPE_DIM),
            dtype=_FP8,
            error_bounds=_CAST,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's: an input the columns of a wider projection's rows, or dense
            "strided_rows": LayoutVariant(
                layouts={name: StridedRows() for name in ("q_nope", "q_rope", "k_nope", "k_rope")},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    reference=MlaQkRopeCatReference(),
    baseline=MlaQkRopeCatBaseline(),
)

CONTRACTS = (MLA_QK_ROPE_CAT,)
