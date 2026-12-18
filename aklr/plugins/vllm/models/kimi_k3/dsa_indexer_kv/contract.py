# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer key and head weights on vLLM 0.35 (``KimiK3DSAIndexer.forward``): its two unquantized
``ReplicatedLinear`` projections of the layer's normed input, wk_index (the shared key, 128 wide) and wv_index (a
weight a head, 32 wide), as vLLM runs them: two GEMMs reading the same rows. The op reads the rows once for both."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import GEMM_BF16_SNR, DType, FiniteDistribution
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_indexer_kv.baseline import KimiK3DsaIndexerKvBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_indexer_kv.reference import KimiK3DsaIndexerKvReference

__all__ = ["CONTRACTS", "KIMI_K3_DSA_INDEXER_KV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))

KIMI_K3_DSA_INDEXER_KV = OpContract(
    contract_id="kimi_k3_dsa_indexer_kv@1.0",
    description=(
        "k = bf16(x @ wk^T) and v = bf16(x @ wv^T), each summed in float32 and rounded once: the DSA indexer's "
        "shared key and per-head weights from the layer's normed rows (vLLM's wk_index and wv_index)."
    ),
    op_type="dsa_indexer_kv",
    axes={
        "n_rows": axis("Rows of the step.", 1, 65536, is_var=True),
        "hidden": axis("Width of a row (the model's hidden size).", 256, 16384, multiple_of=256),
        "k_dim": axis("Width of the key (the indexer's head dim).", 8, 1024, multiple_of=8),
        "v_heads": axis("Weights a row (the indexer's heads).", 8, 1024, multiple_of=8),
    },
    inputs={
        "x": TensorSpec(
            description="The layer's normed rows, the indexer's input.",
            shape=("n_rows", "hidden"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "wk": TensorSpec(
            description="wk_index's weight, a row an output column.",
            shape=("k_dim", "hidden"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "wv": TensorSpec(
            description="wv_index's weight, a row an output column.",
            shape=("v_heads", "hidden"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "k": TensorSpec(
            description="The key of every row.",
            shape=("n_rows", "k_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
        "v": TensorSpec(
            description="The heads' weights of every row.",
            shape=("n_rows", "v_heads"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3DsaIndexerKvReference(),
    baseline=KimiK3DsaIndexerKvBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_INDEXER_KV,)
