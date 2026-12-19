# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA sparse MLA on ROCm over its fp8_ds_mla KV pool, as sglang 1.0.0 runs it on gfx950:
the prefill's ``sparse_mla_prefill_gfx950``, which ``triton_sparse_mla_fwd`` calls for a prefill or extend
wider than the GPU's CUs. On vLLM, ``kimi_k3_vllm_dsa_sparse_mla@1.0`` attends the same 656-byte rows.

A model is a scenario: Kimi-K3.1-Pro at TP8 has 12 heads a rank and a top-k of 2048."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CausalTopkDistribution,
    DType,
    FiniteDistribution,
    Fp8DsMlaRowsDistribution,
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
    axis,
)
from aklr.plugins.sglang.layers.dsa_backend_hip.baseline import DsaSparseMlaFp8DsPrefillBaseline
from aklr.plugins.sglang.layers.dsa_backend_hip.reference import DsaSparseMlaFp8DsPrefillReference

__all__ = ["CONTRACTS", "DSA_SPARSE_MLA_FP8_DS_PREFILL", "KV_ROW_BYTES"]

# an fp8_ds_mla row: 512 fp8 NoPE codes, an fp32 scale per 128 of them, 64 bf16 RoPE values
KV_ROW_BYTES = 656
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# sglang passes the layer's scaling, Kimi-K3.1's 192**-0.5 (a YaRN mscale on top keeps it under 1). Up to 1, the
# residual of the two-term fp8 query, its exponent clamped at e8m0's floor, moves no score by more than about
# 2**-100, and a score reaches the kernel's -1e20 floor on a row's maximum only where |q . key| is past 1e20
_SM_SCALES = (2.0**-149, 1.0)
# sglang's gfx950 kernel, the baseline, addresses the pool by 31-bit byte offsets
# (supports_sparse_mla_prefill_gfx950); a larger pool stays on triton, which the route leaves to sglang
_POOL_ROWS = (2**31 - 1) // KV_ROW_BYTES

# Not dsa_sparse_mla_prefill@1.0 (dsa_backend): that op reads 576-byte fp8 rows, unscaled, against one fp8 q,
# without the LSE.
DSA_SPARSE_MLA_FP8_DS_PREFILL = OpContract(
    contract_id="dsa_sparse_mla_fp8_ds_prefill@1.0",
    description=(
        "sglang's ROCm sparse MLA prefill on Kimi-K3.1's fp8_ds_mla pool (sparse_mla_prefill_gfx950, which "
        "triton_sparse_mla_fwd runs for a prefill or extend wider than the GPU's CUs): each head of each token "
        "attends the pool rows its top-k slots name (-1: none), a key being the row's 512 NoPE values, fp8 times "
        "their 128-group's fp32 scale, then its 64 bf16 RoPE values, with scores q . key * sm_scale, q a "
        "token's 512 latent-basis values then its 64 RoPE'd ones per head; output is the softmax-weighted sum "
        "of the keys' NoPE values and lse the natural log of the sum of exp(score); a token that reads no key "
        "gets 0 and -inf."
    ),
    op_type="dsa_backend_hip",
    axes={
        "n_tokens": axis("Query tokens of the prefill or extend.", 1, 65536, is_var=True),
        # the heads supports_sparse_mla_prefill_gfx950 takes
        "n_heads": axis("Query heads on this rank.", 1, 16),
        "topk": axis("Entries per token of indices: the indexer's top-k.", 1, 65536),
        "n_slots": axis("Rows of this rank's KV pool.", 1, _POOL_ROWS, is_var=True, any_size=True),
    },
    # a token has a slot of its own
    constraints=("topk <= n_slots", "n_tokens <= n_slots"),
    inputs={
        # without decode context parallelism sglang hands its kernel q_nope and q_rope as views of this one
        # tensor, which it reads in place; with it, as two tensors, which the route copies into this one
        "q": TensorSpec(
            description=(
                "Each token's query per head: 512 values in the latent's basis (q_nope times W_UK), then its 64 "
                "RoPE'd values."
            ),
            shape=("n_tokens", "n_heads", 576),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "kv_cache": TensorSpec(
            description=(
                "This rank's KV pool, a row a slot in the fp8_ds_mla layout: 512 fp8 e4m3 NoPE values, an "
                "fp32 scale per 128 of them, a power of two as Kimi-K3.1's ue8m0 cache writer keeps it, then "
                "64 bf16 RoPE values."
            ),
            shape=("n_slots", KV_ROW_BYTES),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            distribution=Fp8DsMlaRowsDistribution(),
        ),
        "indices": TensorSpec(
            description=(
                "Each token's top-k slots in the pool; -1 names no key. Drawn as sglang's indexer picks them for a "
                "new sequence: a token's positions while it has at most topk, then -1, else topk of them."
            ),
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=CausalTopkDistribution(hi="n_slots - 1"),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score: Kimi-K3.1's 192**-0.5.",
            dtype=DType.FLOAT32,
            interval=_SM_SCALES,
            default=192**-0.5,
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each head's softmax-weighted sum of its keys' NoPE values.",
            shape=("n_tokens", "n_heads", 512),
            dtype=_BF16,
            # What bounds the output is P, kept as fp16 with the key's value scale folded in (a weight within
            # 2^-11), and the bf16 rounding of the row on both sides: sglang's own kernel, which rounds P to
            # bf16, is about 55 dB from the reference; a kernel whose scores are the unrounded q's is 64 dB on
            # these inputs, no token under 60 dB. A query rounded to one fp8 term is not within this. Outside the
            # drawn inputs the fp16 P drops a key whose P * scale is under 2**-24 (a row whose every other key
            # is that far below its peak, and whose peak key's values are zero, comes out zero), and q's two fp8
            # terms per (head, 128) drop a coordinate under about 2**-17 of its group's largest.
            error_bounds=SqnrBound(min_sqnr_db=50.0),
        ),
        "lse": TensorSpec(
            description="Natural log of each head's sum of exp(score).",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # the float32 standard of an attention's LSE (mla_decode_fwd@1.0's): q's two-term fp8 rounding per
            # (head, 128), as aiter's FlyDSL sparse MLA does it, moves the LSE by under 1e-6 (CPU, these inputs)
            error_bounds=ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-3),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DsaSparseMlaFp8DsPrefillReference(),
    baseline=DsaSparseMlaFp8DsPrefillBaseline(),
)

CONTRACTS = (DSA_SPARSE_MLA_FP8_DS_PREFILL,)
