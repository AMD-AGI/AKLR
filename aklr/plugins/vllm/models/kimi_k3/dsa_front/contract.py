# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3.1 DSA layer's front under decode context parallelism as vLLM 0.35.0 runs it on ROCm in a verify step
under the layer route (``layer_post.api``): the attention residual (``_apply_attn_res`` with the layer before's
reduced output), then ``MultiHeadLatentAttentionWrapper.forward`` of ``KimiK3DSAAttention`` up to its sparse
attention's decode kernel: fused_qkv_a (the query latent, the KV latent and the rope), the q_a and kv_a norms, q_b
for this rank's 12 heads, the absorb by W_UK_T, the concatenation of the absorbed query and its rope, and the DCP
all-gather of every rank's heads (ROCM_AITER_MLA_SPARSE reads the query of the group's 96 heads in bf16), with the
output gate's projection (``g_proj``) of the mixed rows. Its indexer reads two of the front's rows, the normed q
latent and the mixed rows: they are the op's outputs too (the indexer's projections stay vLLM's).

The DSA layer has the projections of Kimi-K3's MLA layer (``kimi_k3_mla_front``): this contract keeps that one's
names and bounds where the two agree, and differs where vLLM's DSA front does: the query in bf16 over the group's
heads (no fp8 cast, no tile to a verify kernel's heads), and the q latent and the mixed rows out.

It has ``ranks="tp_size"``: every rank of the group (Kimi-K3.1's DCP group is its TP group) calls it once a layer,
and each rank's heads of the query are its own call's.

A model is a scenario: Kimi-K3.1 at TP8 is model_dim 7168, q_lora_rank 1536, kv_lora_rank 512, rope_dim 64,
nope_dim 128, 12 heads a rank, 96 group heads, 8 bank rows and 1536 gate rows. So is a layer's place in the bank
(the rows its attention side reads, whether the layer starts a block): a launch is built for it."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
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
from aklr.plugins.vllm.models.kimi_k3.dsa_front.baseline import KimiK3DsaFrontBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_front.reference import KimiK3DsaFrontReference

__all__ = ["CONTRACTS", "KIMI_K3_DSA_FRONT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_OUT = DTypeSpec(same_as_tensor="prefix")
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# kimi_k3_mla_front's: the query's chain is three bf16 hand-offs long; the other rows are one rounding apart
_Q_BOUND = SqnrBound(min_sqnr_db=40.0)
_BF16_BOUND = SqnrBound(min_sqnr_db=50.0)


def _tensor(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _bf16_linear(description, rows, cols):
    return _tensor(description, (rows, cols), _BF16, LecunNormalDistribution(fan_in=cols), weight=True)


def _out(description, shape, bound=_BF16_BOUND):
    return TensorSpec(description=description, shape=shape, dtype=_OUT, error_bounds=bound)


KIMI_K3_DSA_FRONT = OpContract(
    contract_id="kimi_k3_dsa_front@1.0",
    description=(
        "A Kimi-K3.1 DSA layer's front under decode context parallelism over the TP group, from the stream entering "
        "it to what its sparse attention and its indexer read, as vLLM's layer route runs it in a verify step. p = "
        "bf16(prefix + delta), stored back to prefix; with write_bank, bank[:, n_blocks] = p. x: the rows "
        "bank[:, :n_blocks] and p, each row r scoring (r . (res_proj_weight * res_norm_weight)) * rsqrt(mean(r**2) "
        "+ eps), mixed by the softmax of the scores, the mix normalized by rsqrt(mean(mix**2) + eps) * "
        "in_norm_weight, rounded to bf16. latent = x qkv_a_weight^T rounded to bf16: q_lora_rank query columns, "
        "kv_lora_rank KV columns, rope_dim rope columns; k_pe = the rope columns. q_c and k_nope: the query and KV "
        "columns normalized by their own rsqrt(mean(.**2) + eps) * q_a_norm_weight and kv_a_norm_weight, rounded to "
        "bf16. Rank r's heads: q_b = q_c q_b_weight^T rounded to bf16, a head's nope_dim then rope_dim columns; head "
        "h's absorbed query q_b's nope columns kc_weight[h]^T rounded to bf16. q[t, j] is head j of the group, rank "
        "r's heads from r * n_heads on, computed by rank r from its own call: its absorbed query then its rope "
        "columns. gate = x g_weight^T rounded to bf16, this rank's heads."
    ),
    op_type="dsa_front",
    axes={
        "n_tokens": axis("Rows in this call: the step's tokens.", 1, 1024, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "q_lora_rank": axis("The query latent's width.", 128, 4096, multiple_of=128),
        "kv_lora_rank": axis(
            "The KV latent's width: a head's absorbed query, the KV cache's nope part.",
            128,
            1024,
            multiple_of=128,
        ),
        "rope_dim": axis("A head's rotary part, the query's and the shared key's.", 16, 128, multiple_of=16),
        "nope_dim": axis("A head's query part the absorb reads.", 16, 256, multiple_of=16),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "group_heads": axis("Query heads of the group: every rank's, in rank order.", 1, 1024),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        "gate_rows": axis(
            "g_weight's rows: this rank's heads' gates, a head's value width each.", 16, 16384, multiple_of=16
        ),
        "qkv_a_rows": derived_axis(
            "qkv_a_weight's rows: query, KV, then rope columns.", "q_lora_rank + kv_lora_rank + rope_dim"
        ),
        "q_b_rows": derived_axis(
            "q_b_weight's rows: a head's nope then rope columns.", "n_heads * (nope_dim + rope_dim)"
        ),
        "packed_dim": derived_axis(
            "A query head: the absorbed query, then the rope.", "kv_lora_rank + rope_dim"
        ),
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
        ),
        # a layer's place in the bank, which a launch is built for: a scenario, as attn_res's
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
        ),
        "write_bank": attr(
            "Whether p also becomes bank row n_blocks: the layer starts a block.",
            False,
            True,
            default=False,
            param_name="write_bank",
            abbrev="write",
        ),
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        "group_heads == n_heads * tp_size",
        "gate_rows % n_heads == 0",
    ),
    inputs={
        "prefix": _tensor(
            "The stream entering the layer: this block's layer outputs so far; p, stored back.",
            ("n_tokens", "model_dim"),
            _BF16,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "delta": _tensor(
            "The layer before's reduced output, added into the stream.", ("n_tokens", "model_dim"), _BF16
        ),
        "bank": _tensor(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            _BF16,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "res_proj_weight": _tensor(
            "self_attention_res_proj's weight: the score projection.",
            ("model_dim",),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "self_attention_res_norm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "in_norm_weight": _tensor(
            "input_layernorm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "qkv_a_weight": _bf16_linear(
            "fused_qkv_a_proj's weight: query, KV and rope rows.", "qkv_a_rows", "model_dim"
        ),
        "q_a_norm_weight": _tensor(
            "q_a_layernorm's weight.", ("q_lora_rank",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "kv_a_norm_weight": _tensor(
            "kv_a_layernorm's weight.", ("kv_lora_rank",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "q_b_weight": _bf16_linear("q_b_proj's weight on this rank: its heads.", "q_b_rows", "q_lora_rank"),
        "kc_weight": _tensor(
            "W_UK_T on this rank with its last two dimensions swapped: head h's [kv_lora_rank, nope_dim].",
            ("n_heads", "kv_lora_rank", "nope_dim"),
            _BF16,
            LecunNormalDistribution(fan_in="nope_dim"),
            weight=True,
        ),
        "g_weight": _bf16_linear("g_proj's weight on this rank: its heads' gates.", "gate_rows", "model_dim"),
        "eps": ScalarSpec(
            description="Added to every mean square: the scored rows', the mix's, the q_a and kv_a norms'.",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
    },
    outputs={
        "q": _out(
            "Every head's query of the group, as the sparse attention reads it.",
            ("n_tokens", "group_heads", "packed_dim"),
            _Q_BOUND,
        ),
        "q_c": _out(
            "The normed query latent: q_b's input and the indexer's query input.", ("n_tokens", "q_lora_rank")
        ),
        "x": _out(
            "The mixed rows: the projections' input and the indexer's key input.", ("n_tokens", "model_dim")
        ),
        "k_nope": _out(
            "The normed KV latent: the KV write's nope part, which vLLM's cache write casts.",
            ("n_tokens", "kv_lora_rank"),
        ),
        "k_pe": _out("The latent's rope columns: the KV write's rope part.", ("n_tokens", "rope_dim")),
        "gate": _out("The output gate's projection, this rank's heads.", ("n_tokens", "gate_rows")),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # Bounded, not bitwise: the projections' sums are in the kernels' order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=KimiK3DsaFrontReference(),
    baseline=KimiK3DsaFrontBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_FRONT,)
