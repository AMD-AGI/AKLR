# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of an Ergo attention layer in a verify step, on a TP rank: the qkv projection, the q and k heads'
RMSNorm, the interleaved RoPE of a sliding-window layer, and the K / V write into the paged cache, with the query
left as the attention kernel reads it, its rows dense.

vLLM's Ergo path runs it as amd_kernels' one launch (``bf16_qkv_norm_rope_insert``), writing q, k and v side by side
into one ``[rows, 1280]`` output; a global layer's verify attention then copies the query out of it into a dense
tensor (``q.contiguous()``). Here the query is the output and k and v go to the cache alone.

A model is a scenario: Ergo at TP8 is hidden 8192, 8 query heads and 1 KV head of 128 a rank, a sliding-window layer
with a bf16 cache and RoPE, a global layer with an e4m3 cache and none."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    VerifyBatchDistribution,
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
from aklr.plugins.vllm.models.ergo.qkv_insert.baseline import ErgoQkvInsertBaseline
from aklr.plugins.vllm.models.ergo.qkv_insert.reference import ErgoQkvInsertReference

__all__ = ["CONTRACTS", "ERGO_QKV_INSERT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
# DSpark's 6 draft tokens and the bonus token: the rows of a request in a verify step
_STEPS = 7
# the drawn requests' contexts: the daily e2e's 8k prompts and 1k answers
_CONTEXT = 9216
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")


def _storage(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


def _batch(field: str) -> VerifyBatchDistribution:
    # each request's rows at the end of its context, each row its own KV slot
    return VerifyBatchDistribution(
        field=field,
        requests=f"n_rows // {_STEPS}",
        steps=_STEPS,
        context=_CONTEXT,
        kv_slots="n_blocks * block_size",
        # a request slot each: the step's requests are all distinct
        slots=f"n_rows // {_STEPS}",
    )


_CACHE = TensorSpec(
    description="The layer's paged KV cache as vLLM's AITER backend holds it: a block's tokens, each row its k then its v "
    "(bf16 on a sliding-window layer, e4m3 of value / scale on a global one). The kernel writes the step's rows and "
    "nothing else.",
    shape=("n_blocks", "n_kv_heads", "block_size", "kv_width"),
    dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT8_E4M3FN)),
    distribution=FiniteDistribution(),
    mutable=True,
    # bf16 rows one rounding of the projection apart; an e4m3 code one step
    error_bounds=SqnrBound(min_sqnr_db=30.0),
)


ERGO_QKV_INSERT = OpContract(
    contract_id="ergo_qkv_norm_rope_insert@1.0",
    description=(
        "qkv = x @ weight^T (bf16, one rounding); per q and k head h of 128: y = h * rsqrt(mean(h^2) + eps) * "
        "the head's norm weight in fp32, then on a sliding-window layer the interleaved RoPE of the pairs (2i, "
        "2i + 1) by cos_sin_cache[position] (cos in its first half, sin in its second), one bf16 rounding; v is the "
        "projection unchanged. q: the query heads' rows, dense. Row r's k and v go to slot slots[r] of the cache "
        "(block slot // block_size, token slot % block_size; k the row's first head_dim values, v the rest): bf16 as they are, or e4m3fn of fp32(value) / scale, "
        "round to nearest even, saturated at +-448, as vLLM's reshape_and_cache_flash; a slot below 0 is not "
        "written."
    ),
    op_type="qkv_insert",
    axes={
        "n_rows": axis(
            f"Verify rows: {_STEPS} a request (DSpark's drafts, then the bonus row).", 1, 4096, is_var=True
        ),
        "hidden_size": axis("Columns of x.", 1024, 16384),
        "qkv_rows": axis("The projection's rows: the query heads', then k's and v's.", 384, 16384),
        "n_kv_heads": axis("KV heads of the rank.", 1, 8),
        "head_dim": axis("Values of a head.", 128, 128),
        "kv_width": derived_axis("A cache row: its k, then its v.", "2 * head_dim"),
        "q_cols": derived_axis("The query's columns.", "qkv_rows - 2 * n_kv_heads * head_dim"),
        "block_size": axis("Tokens of a cache block.", 16, 32),
        "n_blocks": axis("Blocks of the cache.", 1, 2**26, is_var=True, any_size=True),
        "n_positions": axis("Rows of the RoPE table.", 1, 2**22, is_var=True, any_size=True),
    },
    attrs={
        "has_rope": attr("A sliding-window layer's RoPE: whether cos_sin_cache is passed.", False, True),
    },
    constraints=(
        f"n_rows % {_STEPS} == 0",
        "n_kv_heads == 1",
        "qkv_rows % head_dim == 0",
        "block_size == 16 or block_size == 32",
        f"(not has_rope) or {_CONTEXT} < n_positions",
        f"n_rows // {_STEPS} * {_CONTEXT} <= n_blocks * block_size",
    ),
    inputs={
        "x": TensorSpec(
            description="The layer's normed attention input.",
            shape=("n_rows", "hidden_size"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="wqkv of the rank: the q heads' rows, then k's, then v's.",
            shape=("qkv_rows", "hidden_size"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("n_rows",),
            dtype=_I64,
            distribution=_batch("positions"),
        ),
        "slots": TensorSpec(
            description="Each row's KV slot (vLLM's slot_mapping); below 0: not written.",
            shape=("n_rows",),
            dtype=_I64,
            distribution=_batch("out_cache_loc"),
        ),
        "cos_sin_cache": TensorSpec(
            description="The RoPE table: a position's cos values, then its sin values.",
            shape=("n_positions", "head_dim"),
            dtype=_FP32,
            present_when="has_rope",
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "q_norm_weight": TensorSpec(
            description="The query heads' RMSNorm weight.",
            shape=("head_dim",),
            dtype=_FP32,
            distribution=_NORM_WEIGHT,
            lifetime="weight",
        ),
        "k_norm_weight": TensorSpec(
            description="The key head's RMSNorm weight.",
            shape=("head_dim",),
            dtype=_FP32,
            distribution=_NORM_WEIGHT,
            lifetime="weight",
        ),
        "eps": ScalarSpec(
            description="The heads' RMSNorm epsilon (Ergo's rms_norm_eps).",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-12,
        ),
        "kv_cache": _CACHE,
        **{
            f"{side}_scale": TensorSpec(
                description=f"The {side} cache's e4m3 scale (vLLM's 0-d _{side}_scale as one element), read for an e4m3 "
                "cache alone.",
                shape=(1,),
                dtype=_FP32,
                distribution=LogUniformDistribution(log2_lo="-2", log2_hi="2"),
            )
            for side in ("k", "v")
        },
    },
    outputs={
        "q": TensorSpec(
            description="The query heads after the norm and RoPE, bf16, rows dense.",
            shape=("n_rows", "q_cols"),
            dtype=_BF16,
            # a bf16 rounding of the projection apart, through the norm and the rotation
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage("row_major")),
            # vLLM's Ergo path: wqkv packed at load (bf16_skinny_common's layout, aiter's shuffle_weight 16x16)
            "ergo_vllm": LayoutVariant(
                layouts={"weight": Preshuffle(tile=(16, 16))}, detect_facts=_storage("ergo_vllm")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=ErgoQkvInsertReference(),
    baseline=ErgoQkvInsertBaseline(),
)

CONTRACTS = (ERGO_QKV_INSERT,)
