# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimik3_dsa_front: a Kimi-K3.1 DSA layer's front under decode context parallelism, in SGLang's Daily path: from the
stream entering the layer to what SGLang's indexer scores with, what its core attends with and the output gate.

It has ``ranks="tp_size"``: every rank of the group (Kimi-K3.1's DCP group is its TP group) calls it once a layer, and
each rank's heads of the query are its own call's. A model is a scenario: Kimi-K3.1 at TP8 is model_dim 7168,
q_lora_rank 1536, kv_lora_rank 512, rope_dim 64, nope_dim 128, 12 heads a rank, 96 group heads, 32 indexer heads,
8 bank rows and 1536 gate rows."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    SqnrBound,
    ToleranceBound,
)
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
from aklr.plugins.sglang.layers.dsa_indexer.reference import HEAD_DIM, PAGE_SIZE
from aklr.plugins.sglang.models.kimi_k3.k31_dsa_front.baseline import KimiK3DsaFrontBaseline
from aklr.plugins.sglang.models.kimi_k3.k31_dsa_front.reference import KimiK3DsaFrontReference

__all__ = ["CONTRACTS", "KIMIK3_DSA_FRONT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# the query's chain is three bf16 hand-offs long (kimi_k3_mla_front's bound); the other rows are one rounding apart
_Q_BOUND = SqnrBound(min_sqnr_db=40.0)
_BF16_BOUND = SqnrBound(min_sqnr_db=50.0)
# dsa_indexer's: a query head may cross a power of two times 448 (its scale twice or half), and a key byte may sit one
# fp8 step and 2 below a row's largest values
_HEAD_BOUND = SqnrBound(min_sqnr_db=12.0)
_WEIGHTS_BOUND = SqnrBound(min_sqnr_db=10.0)
_CACHE_BOUND = ToleranceBound(absolute_tolerance=2.0, relative_tolerance=0.125 + 2**-3)


def _weight(description, shape, fan_in):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=_BF16,
        distribution=LecunNormalDistribution(fan_in=fan_in),
        lifetime="weight",
    )


def _norm(description, size, dtype=_BF16):
    return TensorSpec(
        description=description, shape=(size,), dtype=dtype, distribution=_NORM_WEIGHT, lifetime="weight"
    )


def _out(description, shape, bound=_BF16_BOUND, dtype=_BF16):
    return TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=bound)


KIMIK3_DSA_FRONT = OpContract(
    contract_id="kimik3_dsa_front@1.0",
    description=(
        "A Kimi-K3.1 DSA layer's front under decode context parallelism over the TP group, as SGLang 1.0.0 runs it in "
        "a verify step. x: the rows bank[:, :n_blocks] and prefix, each row r scoring (r . (res_proj_weight * "
        "res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by the softmax of the scores, the mix normalized by "
        "rsqrt(mean(mix**2) + eps) * in_norm_weight, rounded to bf16; with write_bank, bank[:, n_blocks] = prefix. "
        "latent = x qkv_a_weight^T rounded to bf16: q_lora_rank query columns, kv_lora_rank KV columns, rope_dim rope "
        "columns; k_pe = the rope columns. q_latent and k_nope: the query and KV columns normalized by their own "
        "rsqrt(mean(.**2) + eps) * q_a_norm_weight and kv_a_norm_weight, rounded to bf16. Rank r's heads: q_b = "
        "q_latent q_b_weight^T rounded to bf16, a head's nope_dim then rope_dim columns; q_nope[t, j] and q_pe[t, j] "
        "are head j of the group (rank r's heads from r * n_heads on, computed by rank r from its own call): q_b's "
        "nope columns times kc_weight[h]^T rounded to bf16, and its rope columns. gate = x g_weight^T rounded to "
        "bf16, this rank's heads. The indexer: key_gate = x k_gate_weight^T rounded to bf16 (a key's head_dim then "
        "indexer_heads gates), query = q_latent wq_b_weight^T rounded to bf16 [rows, indexer_heads, head_dim]; then "
        "dsa_indexer_nope_tail: q_fp8 the query over its fp8 scales, head_weights bf16(gate * indexer_heads^-0.5) "
        "times that scale times head_dim^-0.5, and this rank's keys, LayerNorm(key) by k_norm_weight and k_norm_bias "
        "rounded to bf16, stored in index_k_cache at their local slots (a widened slot s is rank s % tp_size's, at "
        "s // tp_size; slot 0 is no rank's). "
        "Premise: this op's launches on one GPU run one after another, replays of captured graphs included, on a "
        "stream with every CU and beside no other kernel whose workgroups wait for one another, and every rank calls "
        "it once a layer in the same order: its workgroups hand results to one another and to the other ranks."
    ),
    op_type="k31_dsa_front",
    axes={
        "n_tokens": axis("Rows in this call: the step's tokens.", 1, 1024, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "q_lora_rank": axis("The query latent's width.", 128, 4096, multiple_of=128),
        "kv_lora_rank": axis("The KV latent's width: a head's absorbed query.", 128, 1024, multiple_of=128),
        "rope_dim": axis("A head's rotary part.", 16, 128, multiple_of=16),
        "nope_dim": axis("A head's query part the absorb reads.", 16, 256, multiple_of=16),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "group_heads": axis("Query heads of the group: every rank's, in rank order.", 1, 1024),
        "indexer_heads": axis("The indexer's heads.", 1, 128),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        "gate_rows": axis("g_weight's rows: this rank's heads' gates.", 16, 16384, multiple_of=16),
        "n_pages": axis("Pages of the index-K cache.", 1, 2**24, is_var=True, any_size=True),
        "qkv_a_rows": derived_axis(
            "qkv_a_weight's rows: query, KV, then rope columns.", "q_lora_rank + kv_lora_rank + rope_dim"
        ),
        "q_b_rows": derived_axis("q_b_weight's rows.", "n_heads * (nope_dim + rope_dim)"),
        "index_cols": derived_axis(
            "wq_b's rows: the indexer's heads side by side.", f"indexer_heads * {HEAD_DIM}"
        ),
        "k_gate_rows": derived_axis("The merged [wk | weights_proj] rows.", f"{HEAD_DIM} + indexer_heads"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the TP group, which decode context parallelism spans.",
            8,
            1,
            2,
            4,
            default=8,
            param_name="tp_size",
        ),  # fmt: skip
        "n_blocks": attr(
            "Bank rows written so far, all of which the mix reads.",
            8,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            default=8,
            param_name="n_blocks",
            abbrev="blocks",
        ),  # fmt: skip
        "write_bank": attr(
            "Whether the prefix also becomes bank row n_blocks: the layer starts a block.",
            False,
            True,
            default=False,
            param_name="write_bank",
            abbrev="write",
        ),  # fmt: skip
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        "group_heads == n_heads * tp_size",
        "gate_rows % n_heads == 0",
    ),
    inputs={
        "prefix": TensorSpec(
            description="The stream entering the layer.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "bank": TensorSpec(
            description="Each token's attention-residual bank.",
            shape=("n_tokens", "n_bank_rows", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "res_proj_weight": _norm("The attention residual's score projection.", "model_dim"),
        "res_norm_weight": _norm("Its RMSNorm's weight.", "model_dim"),
        "in_norm_weight": _norm("input_layernorm's weight.", "model_dim"),
        "qkv_a_weight": _weight("fused_qkv_a.", ("qkv_a_rows", "model_dim"), "model_dim"),
        "q_a_norm_weight": _norm("q_a_layernorm's weight.", "q_lora_rank"),
        "kv_a_norm_weight": _norm("kv_a_layernorm's weight.", "kv_lora_rank"),
        "q_b_weight": _weight("q_b, this rank's heads.", ("q_b_rows", "q_lora_rank"), "q_lora_rank"),
        "kc_weight": TensorSpec(
            description="W_UK, this rank's heads: [head, kv_lora_rank, nope_dim].",
            shape=("n_heads", "kv_lora_rank", "nope_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="nope_dim"),
            lifetime="weight",
        ),
        "g_weight": _weight("g_proj, this rank's heads.", ("gate_rows", "model_dim"), "model_dim"),
        "k_gate_weight": _weight(
            "The indexer's merged [wk | weights_proj].", ("k_gate_rows", "model_dim"), "model_dim"
        ),
        "wq_b_weight": _weight("The indexer's wq_b.", ("index_cols", "q_lora_rank"), "q_lora_rank"),
        "k_norm_weight": _norm("The indexer's k_norm (LayerNorm) weight.", HEAD_DIM, _FP32),
        "k_norm_bias": TensorSpec(
            description="k_norm's bias.",
            shape=(HEAD_DIM,),
            dtype=_FP32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "out_cache_loc": TensorSpec(
            description="Each row's widened index-K slot; 0: SGLang's graph padding, written by no rank.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi=f"n_pages * {PAGE_SIZE} * 8 - 1", distinct=True),
        ),
        "index_k_cache": TensorSpec(
            description="The layer's index-K pages: 64 preshuffled fp8 keys a page, then their fp32 scales.",
            shape=("n_pages", PAGE_SIZE, HEAD_DIM + 4),
            dtype=_FP8,
            distribution=_FINITE,
            mutable=True,
            error_bounds=_CACHE_BOUND,
        ),
        "eps": ScalarSpec(
            description="The read's, input_layernorm's and the latent norms' epsilon.",
            dtype=DType.FLOAT32,
            interval=(2.0**-149, 1.0),
            default=1e-5,
        ),
        "k_norm_eps": ScalarSpec(
            description="k_norm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(2.0**-149, 1.0),
            default=1e-6,
        ),
    },
    outputs={
        "q_nope": _out("Every head's absorbed query.", ("n_tokens", "group_heads", "kv_lora_rank"), _Q_BOUND),
        "q_pe": _out("Every head's rope part of the query.", ("n_tokens", "group_heads", "rope_dim")),
        "q_latent": _out("The normed query latent.", ("n_tokens", "q_lora_rank")),
        "x": _out("The layer's normed input.", ("n_tokens", "model_dim")),
        "k_nope": _out("The KV write's latent rows.", ("n_tokens", "kv_lora_rank")),
        "k_pe": _out("The KV write's rope rows.", ("n_tokens", "rope_dim")),
        "gate": _out("The output gate, this rank's heads.", ("n_tokens", "gate_rows")),
        "q_fp8": _out(
            "The indexer's quantized query heads.", ("n_tokens", "indexer_heads", HEAD_DIM), _HEAD_BOUND, _FP8
        ),  # fmt: skip
        "head_weights": _out(
            "The indexer's head weights.", ("n_tokens", "indexer_heads"), _WEIGHTS_BOUND, _FP32
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=KimiK3DsaFrontReference(),
    baseline=KimiK3DsaFrontBaseline(),
)

CONTRACTS = (KIMIK3_DSA_FRONT,)
