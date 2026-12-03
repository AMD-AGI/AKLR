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
    LecunNormalDistribution,
    SqnrBound,
    StridedRows,
    ToleranceBound,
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
)
from aklr.plugins.sglang.models.dflash.baseline import (
    MlaKvStoreFp8CastBaseline,
    MlaQkAbsorbRopeCatBaseline,
    MlaQkRopeCatBaseline,
)
from aklr.plugins.sglang.models.dflash.reference import (
    NOPE_DIM,
    ROPE_DIM,
    MlaKvStoreFp8CastReference,
    MlaQkAbsorbRopeCatReference,
    MlaQkRopeCatReference,
)

__all__ = ["CONTRACTS", "MLA_KV_STORE_FP8_CAST", "MLA_QK_ABSORB_ROPE_CAT", "MLA_QK_ROPE_CAT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FINITE = FiniteDistribution()
# The copied columns are exact; a rotated value is two float32 products' sum rounded to bf16, which a
# kernel that contracts the sum into an fma (aiter's) rounds the other way at a tie.
_PACKED = SqnrBound(min_sqnr_db=60.0)
# FP8 keeps three mantissa bits: a rotated value a bf16 step off is rarely another FP8 value, then a step off.
_CAST = SqnrBound(min_sqnr_db=40.0)
_MAX_POSITIONS = 2**24
# a query head's values before absorption
QUERY_DIM = 128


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

# Not mla_qk_rope_cat@1.0 with another q_nope: its baseline is sglang's launches with the bmm among them
MLA_QK_ABSORB_ROPE_CAT = OpContract(
    contract_id="mla_qk_absorb_rope_cat@1.0",
    description=(
        "mla_qk_rope_cat with the queries' absorption in the same call (sglang's torch.bmm of the replicated "
        f"queries on bf16 weights at unit scale): q_nope is the queries before absorption, {QUERY_DIM} values a "
        f"head, and a packed query head is [bf16(q_nope . w_kc^T) | R(q_rope)], {NOPE_DIM} absorbed values then "
        f"{ROPE_DIM} rotated ones; the key and every other operand as mla_qk_rope_cat's."
    ),
    op_type="dflash",
    axes=MLA_QK_ROPE_CAT.axes,
    constraints=MLA_QK_ROPE_CAT.constraints,
    inputs={
        "q_nope": TensorSpec(
            description=(
                f"The queries before absorption, {QUERY_DIM} values a head, a head after a head: head h of token "
                "t at t * n_heads + h (sglang's are the first columns of q_b_proj's heads)."
            ),
            shape=("n_queries", 1, QUERY_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "w_kc": TensorSpec(
            description=(
                f"Per head, kv_b_proj's key rows as the absorption's weights: {NOPE_DIM} rows of {QUERY_DIM} "
                f"values (sglang holds a DCP replica of them as their (heads, {QUERY_DIM}, {NOPE_DIM}) transpose, "
                "contiguous)."
            ),
            shape=("n_heads", NOPE_DIM, QUERY_DIM),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=QUERY_DIM),
            lifetime="weight",
        ),
        **{name: spec for name, spec in MLA_QK_ROPE_CAT.inputs.items() if name != "q_nope"},
    },
    outputs=MLA_QK_ROPE_CAT.outputs,
    layout_variants=MLA_QK_ROPE_CAT.layout_variants,
    reference=MlaQkAbsorbRopeCatReference(),
    baseline=MlaQkAbsorbRopeCatBaseline(),
)

MLA_KV_STORE_FP8_CAST = OpContract(
    contract_id="mla_kv_store_fp8_cast@1.0",
    description=(
        "An MLA KV-cache write of a bf16 key into a plain FP8 pool under decode context parallelism, in one call "
        "where sglang 0.5.24 makes three (a cast of k_nope, a cast of k_rope, then set_mla_kv_buffer's scatter): a "
        f"token's row is its {NOPE_DIM} k_nope values then its {ROPE_DIM} k_rope values, each as torch casts bf16 to "
        "float8_e4m3fn (round to nearest even; what rounds to 480 or more, NaN). A token's widened slot s is rank "
        "s % cp_world_size's, at row s // cp_world_size of kv_buffer: this rank's tokens' rows are stored there; "
        "slot 0 (sglang's graph padding) and the other ranks' tokens write nothing."
    ),
    op_type="dflash",
    axes={
        "n_tokens": axis("Tokens in this call, padding rows included.", 1, 65536, is_var=True),
        "n_slots": axis("Rows of this rank's KV buffer.", 1, 2**26, is_var=True, any_size=True),
    },
    attrs={
        "cp_world_size": attr(
            "Ranks of the decode context parallel group the KV cache is sharded over by token.",
            8,
            1,
            2,
            4,
            param_name="cp_world_size",
            abbrev="cp",
        ),
    },
    inputs={
        "k_nope": TensorSpec(
            description=f"Each token's latent key, {NOPE_DIM} values (rows any distance apart; the 1 a heads dimension).",
            shape=("n_tokens", 1, NOPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "k_rope": TensorSpec(
            description=f"Each token's rotated key, {ROPE_DIM} values (rows any distance apart).",
            shape=("n_tokens", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "loc": TensorSpec(
            description="Each token's widened slot; 0 is not written.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="cp_world_size * n_slots - 1", distinct=True),
        ),
        "kv_buffer": TensorSpec(
            description=(
                f"This rank's KV rows of the layer, {NOPE_DIM + ROPE_DIM} FP8 values each, as bytes. The tokens' "
                "rows are stored into it."
            ),
            shape=("n_slots", NOPE_DIM + ROPE_DIM),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            distribution=_FINITE,
            mutable=True,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "rank": ScalarSpec(
            description="This rank in the decode context parallel group.",
            dtype=DType.INT32,
            interval=(0, 7),
            default=0,
        ),
    },
    outputs={
        "no_values": TensorSpec(
            description="No values: the op's one result is kv_buffer, and a contract declares an output.",
            shape=(0,),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=SqnrBound(min_sqnr_db=0.0),
        ),
    },
    constraints=("n_tokens <= cp_world_size * n_slots",),
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's: k_nope and k_rope column slices of a projection's output
            "strided_rows": LayoutVariant(
                layouts={"k_nope": StridedRows(), "k_rope": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MlaKvStoreFp8CastReference(),
    baseline=MlaKvStoreFp8CastBaseline(),
)

CONTRACTS = (MLA_QK_ROPE_CAT, MLA_QK_ABSORB_ROPE_CAT, MLA_KV_STORE_FP8_CAST)
