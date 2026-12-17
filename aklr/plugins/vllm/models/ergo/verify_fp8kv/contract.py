# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's global-layer verify attention on one rank: the 16 global layers' causal attention of a
decode step's draft and bonus rows over each request's whole context in a paged e4m3 cache, as
vLLM's Ergo attention backend hook (``ErgoAttentionKernels.decode``) serves it with
``amd_kernels``' ``verify_fp8kv``."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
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
    derived_axis,
)
from aklr.plugins.vllm.models.ergo.verify_fp8kv.baseline import ErgoVerifyFp8kvBaseline
from aklr.plugins.vllm.models.ergo.verify_fp8kv.reference import ErgoVerifyFp8kvReference

__all__ = ["CONTRACTS", "ERGO_VERIFY_FP8KV"]

_I32 = DTypeSpec(any_of=(DType.INT32,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))

ERGO_VERIFY_FP8KV = OpContract(
    contract_id="ergo_verify_fp8kv@1.0",
    description=(
        "Request r's rows r * query_len .. (r + 1) * query_len are the last positions of its sequence: "
        "row t sits at p = seq_lens[r] - query_len + t and attends the keys k <= p, key k at slot k % "
        "page_size of page block_table[r][k // page_size]; query head h reads KV head h // (n_heads / "
        "n_kv_heads); a key's 128 e4m3 K values then 128 V values per KV head, K times k_scale and V "
        "times v_scale. output = softmax(q K^T * sm_scale) V, rounded to bf16; a request with "
        "seq_lens[r] < query_len (graph padding) is not written."
    ),
    op_type="verify_fp8kv",
    axes={
        "n_reqs": axis("Requests of the step.", 1, 512, is_var=True),
        "n_rows": axis(
            "Rows of the step: each request's draft rows and its bonus row.", 1, 4608, is_var=True
        ),
        "n_heads": axis("Query heads on this rank.", 8, 128, multiple_of=8),
        "n_kv_heads": axis("KV heads on this rank.", 1, 16),
        "head_dim": axis("Head size.", 128, 128),
        "kv_width": derived_axis("K then V of a KV head.", "2 * head_dim"),
        "page_size": axis("Tokens a page.", 16, 64, multiple_of=16),
        "n_pages": axis("Pages of the cache.", 1, 1 << 22, is_var=True, any_size=True),
        "max_blocks": axis("Block table width.", 1, 1 << 16, is_var=True, any_size=True),
        "one": axis("A per-tensor scale's one element.", 1, 1),
    },
    constraints=(
        "n_rows % n_reqs == 0",
        "n_heads % n_kv_heads == 0",
        "max_blocks * page_size >= 9216",
    ),
    inputs={
        "q": TensorSpec(
            description="The rows' queries after QK-norm and RoPE, contiguous.",
            shape=("n_rows", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "kv_cache": TensorSpec(
            description="vLLM's paged e4m3 cache of the layer: per token and KV head, K then V.",
            shape=("n_pages", "n_kv_heads", "page_size", "kv_width"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
        ),
        "block_table": TensorSpec(
            description="Each request's pages in key order.",
            shape=("n_reqs", "max_blocks"),
            dtype=_I32,
            # distinct pages a request (the bench's pool holds more pages than a table is wide; vLLM's
            # 1M-token table may be wider than its pool)
            distribution=IntRangeDistribution(lo=0, hi="n_pages - 1", distinct=True),
        ),
        # Ergo's daily e2e: 8192-token prompts and up to 1024 tokens out
        "seq_lens": TensorSpec(
            description="Each request's keys, its rows' included.",
            shape=("n_reqs",),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=8199, hi=9216),
        ),
        "k_scale": TensorSpec(
            description="The K cache's per-tensor scale.",
            shape=("one",),
            dtype=_FP32,
            distribution=LogUniformDistribution(log2_lo="-4", log2_hi="2"),
        ),
        "v_scale": TensorSpec(
            description="The V cache's per-tensor scale.",
            shape=("one",),
            dtype=_FP32,
            distribution=LogUniformDistribution(log2_lo="-4", log2_hi="2"),
        ),
        "query_len": ScalarSpec(description="Rows a request.", dtype=DType.INT32, interval=(1, 9), default=7),
        "sm_scale": ScalarSpec(
            description="The softmax scale (Ergo: 1 / sqrt(128)).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=0.08838834764831845,
        ),
    },
    outputs={
        # e4m3 K / V widened exactly, bf16 P, fp16 partial O, a bf16 output against the float64
        # reference; the check reads each request's cosine and relative L2 as amd_kernels' tests do
        "output": TensorSpec(
            description="The rows' attention output.",
            shape=("n_rows", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=ToleranceBound(absolute_tolerance=8e-3, relative_tolerance=1e-2),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoVerifyFp8kvReference(),
    baseline=ErgoVerifyFp8kvBaseline(),
)

CONTRACTS = (ERGO_VERIFY_FP8KV,)
