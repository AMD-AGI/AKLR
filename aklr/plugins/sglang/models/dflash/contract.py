# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a DFLASH draft's MLA layers run around their attention on sglang's ROCm path (srt/models/dflash.py's
DFlashMLAAttention on srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py), in sglang's
own layouts. Kimi-K3.1's draft: 96 query heads under decode context parallelism, 512 latent values and 64
rotated ones a head."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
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
    DflashArgmaxPickBaseline,
    DflashCommitStepsBaseline,
    DflashConvKernelProjectionBaseline,
    DflashShardArgmaxBaseline,
    DflashShardTopkBaseline,
    DflashTopkPickBaseline,
    MlaKvStoreFp8CastBaseline,
    MlaQkAbsorbRopeCatBaseline,
    MlaQkRopeCatBaseline,
)
from aklr.plugins.sglang.models.dflash.reference import (
    NOPE_DIM,
    ROPE_DIM,
    SCORE_TABLE_SIZE,
    DflashArgmaxPickReference,
    DflashCommitStepsReference,
    DflashConvKernelProjectionReference,
    DflashShardArgmaxReference,
    DflashShardTopkReference,
    DflashTopkPickReference,
    MlaKvStoreFp8CastReference,
    MlaQkAbsorbRopeCatReference,
    MlaQkRopeCatReference,
)

__all__ = [
    "CONTRACTS",
    "DFLASH_ARGMAX_PICK",
    "DFLASH_COMMIT_STEPS",
    "DFLASH_CONV_KERNEL_PROJECTION",
    "DFLASH_SHARD_ARGMAX",
    "DFLASH_SHARD_TOPK",
    "DFLASH_TOPK_PICK",
    "MAX_COLUMNS",
    "MLA_KV_STORE_FP8_CAST",
    "MLA_QK_ABSORB_ROPE_CAT",
    "MLA_QK_ROPE_CAT",
]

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

_INT64 = DTypeSpec(any_of=(DType.INT64,))
_SAME = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# lengths small enough for the tracking grid's cases to all occur among a call's requests
_LENS = IntRangeDistribution(lo=0, hi=255)

DFLASH_COMMIT_STEPS = OpContract(
    contract_id="dflash_commit_steps@1.0",
    description=(
        "The two step indices a DFLASH verify commits a recurrent target's states by after its accept, in one "
        "call where sglang 0.5.24's ROCm path makes a dozen (elementwise torch calls in "
        "DFlashWorkerV2._update_target_mamba_state_after_verify; its fused kernel runs on CUDA only): "
        "last_steps = commit_lens - 1, a request's last accepted step; track_steps the step whose state lands "
        "on the tracking grid, max(seq_lens_post // track_interval * track_interval - seq_lens_pre - 1, 0) "
        "where seq_lens_pre // track_interval != seq_lens_post // track_interval and that step is below "
        "commit_lens, else -1. Lengths and the interval are below 2^31 and not negative."
    ),
    op_type="dflash",
    axes={"n_requests": axis("Requests of the verify step.", 1, 4096, is_var=True)},
    inputs={
        "seq_lens_pre": TensorSpec(
            description="Each request's length before the verify step.",
            shape=("n_requests",),
            dtype=_INT64,
            distribution=_LENS,
        ),
        "seq_lens_post": TensorSpec(
            description="Each request's length after it (sglang's is seq_lens_pre + commit_lens).",
            shape=("n_requests",),
            dtype=_INT64,
            distribution=_LENS,
        ),
        "commit_lens": TensorSpec(
            description="Tokens each request commits of the step.",
            shape=("n_requests",),
            dtype=DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=1, hi=8),
        ),
        "track_interval": ScalarSpec(
            description="The tracking grid's pitch in tokens.",
            dtype=DType.INT64,
            interval=(1, 2**31 - 1),
            default=16,
        ),
    },
    outputs={
        "last_steps": TensorSpec(
            description="Each request's last accepted step.",
            shape=("n_requests",),
            dtype=_INT64,
            error_bounds=_SAME,
        ),
        "track_steps": TensorSpec(
            description="Each request's step to track, -1 for none.",
            shape=("n_requests",),
            dtype=_INT64,
            error_bounds=_SAME,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DflashCommitStepsReference(),
    baseline=DflashCommitStepsBaseline(),
)

DFLASH_CONV_KERNEL_PROJECTION = OpContract(
    contract_id="dflash_conv_kernel_projection@1.0",
    description=(
        "The kernel projection of a DFLASH draft's grouped convolution (DFlashGroupedConv.kernel_projection, "
        "before each sublayer of a draft layer): hidden_states . weight^T, the per-token coefficients of the "
        "convolutions around the sublayer, an unbiased bf16 linear."
    ),
    op_type="dflash",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "hidden_size": axis("The draft's hidden size.", 128, 16384, multiple_of=64),
        "n_coefficients": axis(
            "Coefficients a token: 2 sides x the convolution's taps x its channel groups.",
            64,
            16384,
            multiple_of=64,
        ),
    },
    inputs={
        "hidden_states": TensorSpec(
            description="Each token's hidden states, the sublayer's normalized input.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "weight": TensorSpec(
            description="kernel_projection's weight.",
            shape=("n_coefficients", "hidden_size"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
        ),
    },
    outputs={
        "coefficients": TensorSpec(
            description="hidden_states . weight^T.",
            shape=("n_tokens", "n_coefficients"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DflashConvKernelProjectionReference(),
    baseline=DflashConvKernelProjectionBaseline(),
)

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
# a column's index is carried as a float32: exact below this
MAX_COLUMNS = 2**24

DFLASH_SHARD_ARGMAX = OpContract(
    contract_id="dflash_shard_argmax@1.0",
    description=(
        "A TP rank's part of a DFLASH target verify's greedy pick, on its own shard of the vocabulary: per row "
        "the best score of the shard's columns below valid_width and the first column that has it, where sglang "
        "0.5.24 gathers every rank's logits into the whole row, casts and softcaps it and takes torch.argmax. A "
        "logit's score is score_table at its 16 bits as an unsigned index: the float32 the served path makes of "
        "that bf16 value (its softcap, or the plain cast), so that scores equal where the served path's are "
        "equal. Order: a NaN score before every number, a greater number before a smaller, among equals the "
        "lower column, two zeros of either sign equal, as torch.argmax orders a row. out[r] = (that score, "
        "col_offset + its column as a float32, 0, 0), 16 bytes a row; a row without a column (valid_width 0) is "
        "(-inf, col_offset). valid_width counts no more than the shard's columns, and col_offset + shard_width "
        "is below 2^24."
    ),
    op_type="dflash",
    axes={
        "n_tokens": axis("Rows of the verify step: its requests' draft tokens.", 1, 65536, is_var=True),
        "shard_width": axis("The shard's columns, its padding included.", 8, MAX_COLUMNS - 8, multiple_of=8),
    },
    inputs={
        "logits": TensorSpec(
            description="This rank's logits of each row, its vocabulary columns in order.",
            shape=("n_tokens", "shard_width"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "score_table": TensorSpec(
            description="The score of each bf16 bit pattern, at the pattern as an unsigned index.",
            shape=(SCORE_TABLE_SIZE,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "valid_width": ScalarSpec(
            description="The shard's columns inside the vocabulary, from the first; the rest are padding.",
            dtype=DType.INT64,
            interval=(0, MAX_COLUMNS - 1),
            default=MAX_COLUMNS - 1,
        ),
        "col_offset": ScalarSpec(
            description="The vocabulary index of the shard's first column.",
            dtype=DType.INT64,
            interval=(0, MAX_COLUMNS - 1),
            default=0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each row's (best score, its vocabulary index, 0, 0).",
            shape=("n_tokens", 4),
            dtype=_FP32,
            error_bounds=_SAME,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DflashShardArgmaxReference(),
    baseline=DflashShardArgmaxBaseline(),
)

DFLASH_ARGMAX_PICK = OpContract(
    contract_id="dflash_argmax_pick@1.0",
    description=(
        "A DFLASH target verify's greedy tokens from the TP ranks' best of each row, gathered: gathered[q, r] = "
        "(rank q's score of row r, the token it stands for as a float32, two values not read), "
        "dflash_shard_argmax's rows of every rank in rank order. token_ids[r] is the token of the rank whose "
        "score goes first: a NaN before every number, a greater number before a smaller, among equals the lower "
        "rank, two zeros of either sign equal, as torch.argmax orders the ranks' scores (sglang 0.5.24's "
        "LogitsProcessor.deferred_argmax); the token cast to int64 as torch casts a float32, toward zero. With "
        "the ranks' shards in vocabulary order that is torch.argmax of the whole row. Tokens are integers below "
        "2^24."
    ),
    op_type="dflash",
    axes={
        "n_tokens": axis("Rows of the verify step.", 1, 65536, is_var=True),
        "tp_size": axis("Ranks whose rows are gathered.", 1, 64),
    },
    inputs={
        "gathered": TensorSpec(
            description="Every rank's (score, token, two values not read) of each row, rank-major.",
            shape=("tp_size", "n_tokens", 4),
            dtype=_FP32,
            distribution=_FINITE,
        ),
    },
    outputs={
        "token_ids": TensorSpec(
            description="Each row's token.",
            shape=("n_tokens",),
            dtype=_INT64,
            error_bounds=_SAME,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DflashArgmaxPickReference(),
    baseline=DflashArgmaxPickBaseline(),
)

# the order of a DFLASH2 draft's candidates, which torch.topk leaves open among equal logits
_CANDIDATE_ORDER = (
    "a NaN before every number, a greater number before a smaller, two zeros of either sign equal, and among "
    "equals the lower token"
)

DFLASH_SHARD_TOPK = OpContract(
    contract_id="dflash_shard_topk@1.0",
    description=(
        "A TP rank's part of a DFLASH2 draft's candidates (sglang 0.5.24 srt/models/dflash.py candidate_topk) on "
        "its own shard of the target's vocabulary: per row the top_k first of the shard's logits, in the order: "
        f"{_CANDIDATE_ORDER} (here the lower column). out[r, i] = (the i-th one's logit as a float32, col_offset "
        "+ its column as a float32). sglang takes torch.topk of the shard, which leaves the order of equal logits "
        "open, and gathers the values and the ids in two all-gathers; this one row of 2 x top_k float32 a row is "
        "what a rank sends in one. col_offset + shard_width is below 2^24."
    ),
    op_type="dflash",
    axes={
        "n_rows": axis(
            "Rows of the draft's candidate step: its requests' proposal slots.", 1, 65536, is_var=True
        ),
        "shard_width": axis("The shard's columns.", 2048, 32768, multiple_of=2048),
        "top_k": axis("Candidates a row.", 1, 64),
    },
    inputs={
        "logits": TensorSpec(
            description="This rank's logits of each row, its vocabulary columns in order.",
            shape=("n_rows", "shard_width"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "col_offset": ScalarSpec(
            description="The vocabulary index of the shard's first column.",
            dtype=DType.INT64,
            interval=(0, MAX_COLUMNS - 1),
            default=0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each row's candidates in order, (logit, its vocabulary index) each.",
            shape=("n_rows", "top_k", 2),
            dtype=_FP32,
            error_bounds=_SAME,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DflashShardTopkReference(),
    baseline=DflashShardTopkBaseline(),
)

DFLASH_TOPK_PICK = OpContract(
    contract_id="dflash_topk_pick@1.0",
    description=(
        "A DFLASH2 draft's candidates from the TP ranks' own, gathered: gathered[q, r, i] = (rank q's i-th "
        "candidate value of row r, its token as a float32), dflash_shard_topk's rows of every rank in rank order. "
        "token_ids[r, i] and values[r, i] are the i-th of the row's tp_size x top_k in the order: "
        f"{_CANDIDATE_ORDER}, and among equal tokens the earlier in gathered's order; the token cast to int64 as "
        "torch casts a float32 (toward zero). With the ranks' shards the vocabulary in rank order that is the "
        "top_k first of the whole row: sglang 0.5.24's torch.topk of the gathered values and the gather of their "
        "ids, but for the order of equal values, which torch.topk leaves open. Tokens are integers below 2^24."
    ),
    op_type="dflash",
    axes={
        "n_rows": axis("Rows of the draft's candidate step.", 1, 65536, is_var=True),
        "tp_size": axis("Ranks whose candidates are gathered.", 1, 16),
        "top_k": axis("Candidates a row, of each rank and picked.", 1, 64),
    },
    constraints=("tp_size * top_k <= 1024",),
    inputs={
        "gathered": TensorSpec(
            description="Every rank's candidates of each row, (value, token) each, rank-major.",
            shape=("tp_size", "n_rows", "top_k", 2),
            dtype=_FP32,
            distribution=_FINITE,
        ),
    },
    outputs={
        "token_ids": TensorSpec(
            description="Each row's candidates' tokens, in order.",
            shape=("n_rows", "top_k"),
            dtype=_INT64,
            error_bounds=_SAME,
        ),
        "values": TensorSpec(
            description="Their values.",
            shape=("n_rows", "top_k"),
            dtype=_FP32,
            error_bounds=_SAME,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DflashTopkPickReference(),
    baseline=DflashTopkPickBaseline(),
)

CONTRACTS = (
    MLA_QK_ROPE_CAT,
    MLA_QK_ABSORB_ROPE_CAT,
    MLA_KV_STORE_FP8_CAST,
    DFLASH_COMMIT_STEPS,
    DFLASH_CONV_KERNEL_PROJECTION,
    DFLASH_SHARD_ARGMAX,
    DFLASH_ARGMAX_PICK,
    DFLASH_SHARD_TOPK,
    DFLASH_TOPK_PICK,
)
