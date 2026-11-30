# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer before the scores of a decode step, with an MXFP4 index cache, as vLLM runs it on ROCm
(``models/kimi_k3/amd/dsa.py``, ``_fp4_indexer``, a step of decodes alone): the step's keys stored into the index
cache, the top-k rows reset, and the queries quantized with their head weights scaled. vLLM runs them as three
launches (``store_keys``, ``out.fill_(-1)``, ``quantize_queries_and_weights``); this op is the three in one. The
scores and the top-k stay vLLM's, which takes what the op returns as ``_fp4_indexer``'s ``q_payload``, ``q_scales``
and ``q_weights``.

vLLM keeps each layer's index cache in the pages of its merged MLA cache, a page of 64 keys any distance from the
next (``strided_rows``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.baseline import (
    KimiK3Fp4IndexerDecodePrepBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import (
    HEAD_DIM,
    HEAD_SLOTS,
    KEY_BYTES,
    KEYS_PER_PAGE,
    MXFP4_GROUP,
    SCALE_FLOOR,
    KimiK3Fp4IndexerDecodePrepReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_FP4_INDEXER_DECODE_PREP"]

# Kimi-K3.1's weight scale, n_heads^-0.5 * HEAD_DIM^-0.5 at 32 heads: 2^-6 in float32
_WEIGHT_SCALE = 0.015625
# the index cache's pages: 2^30 keys
_MAX_PAGES = 2**24
_GROUPS = HEAD_DIM // MXFP4_GROUP

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
_FINITE = FiniteDistribution()
# every byte and id is vLLM's: the quantization is exact integer and power-of-two arithmetic, the weight one
# float32 product
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

_QUANTIZATION = (
    "A key and a query head are quantized as vLLM's _quantize does, per group of 32 values: the scale is "
    f"2^ceil(log2(max(amax / 6, {SCALE_FLOOR:g}))) (amax / 6 in float32, its biased exponent at most 254), stored "
    "as that biased exponent (E8M0); each value divided by the scale takes the nearest E2M1 code (0, 0.5, 1, 1.5, "
    "2, 3, 4, 6), a tie the even code, with the sign bit where it is negative and its code is not 0; two codes a "
    "byte, the lower nibble first."
)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_FP4_INDEXER_DECODE_PREP = OpContract(
    contract_id="kimi_k3_fp4_indexer_decode_prep@1.0",
    description=(
        "vLLM's Kimi-K3.1 DSA indexer before the scores of a decode step on one rank, with an MXFP4 index cache "
        "(_fp4_indexer's key store, top-k reset and query quantization). Key i is stored at slot s = slots[i] of "
        f"cache, nothing for a negative slot (vLLM's padding): of page s // {KEYS_PER_PAGE}'s "
        f"{KEYS_PER_PAGE * KEY_BYTES} bytes, with o = s % {KEYS_PER_PAGE}, the 16 bytes from g * 1024 + o * 16 "
        "hold the key's group g (its values 32g .. 32g + 31) and byte 4096 + g * 64 + (o % 16) * 4 + o // 16 "
        "that group's scale (aiter's row-group layout); every other byte of cache is left as it is. Every "
        "element of indices becomes -1. q_payload[r, h] holds head h of row r, its four groups in turn; "
        "q_scales[r, 0, g, h % 16, h // 16] its group g's scale, and 0 in the slots of no head; q_weights is "
        f"float32(weights) * float32(weight_scale), one float32 product. {_QUANTIZATION}"
    ),
    op_type="fp4_indexer_decode_prep",
    axes={
        "n_rows": axis(
            "Query rows of the step: its decode tokens, graph padding included.", 1, 65536, is_var=True
        ),
        "n_keys": axis("Keys the step stores: one per token of vLLM's slot mapping.", 1, 65536, is_var=True),
        "n_heads": axis(
            "Index heads: 16, 32 or 64 (aiter's row-group tiles).", 16, HEAD_SLOTS, multiple_of=16
        ),
        "topk": axis("Top-k entries per row.", 1, 65536),
        # the kernel reaches its pages through slots: any cache size serves
        "n_pages": axis(
            f"Pages of {KEYS_PER_PAGE} keys of the index cache.", 1, _MAX_PAGES, is_var=True, any_size=True
        ),
    },
    constraints=(
        "n_heads != 48",
        # distinct slots: a token stores its own key
        f"n_keys <= {KEYS_PER_PAGE} * n_pages",
    ),
    inputs={
        "q": TensorSpec(
            description="Each row's index query heads, wq_index's output.",
            shape=("n_rows", "n_heads", HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "keys": TensorSpec(
            description="Each token's index key after its LayerNorm (k_index_norm's output).",
            shape=("n_keys", HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "slots": TensorSpec(
            description=(
                f"Each key's slot of the index cache (page slot // {KEYS_PER_PAGE}, offset slot % "
                f"{KEYS_PER_PAGE}), the ones that are not negative distinct."
            ),
            shape=("n_keys",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            # drawn in the cache, so that every timed key is stored: the skipped negative slot is the
            # reference's and the unit tests'
            distribution=IntRangeDistribution(lo=0, hi=f"{KEYS_PER_PAGE} * n_pages - 1", distinct=True),
        ),
        "weights": TensorSpec(
            description="Each row's head weights, wv_index's output.",
            shape=("n_rows", "n_heads"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "cache": TensorSpec(
            description=(
                f"This layer's index cache, as vLLM views it: pages of {KEYS_PER_PAGE} keys, a page's "
                f"{KEYS_PER_PAGE * KEY_BYTES} bytes its keys' E2M1 values group by group, then their E8M0 "
                "scales. The step's keys are stored into it."
            ),
            shape=("n_pages", KEYS_PER_PAGE, KEY_BYTES),
            dtype=_UINT8,
            # the bytes before the call: any
            distribution=IntRangeDistribution(lo=0, hi=255),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "indices": TensorSpec(
            description="The rows' top-k ids (vLLM's topk_indices_buffer rows), reset to -1 before the scores.",
            shape=("n_rows", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # the bytes before the call: the ids an earlier step left, or -1
            distribution=IntRangeDistribution(lo=-1, hi=f"{KEYS_PER_PAGE} * n_pages - 1"),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "weight_scale": ScalarSpec(
            description="The head and softmax scales folded into every weight.",
            dtype=DType.FLOAT32,
            interval=(2.0**-60, 2.0**60),
            default=_WEIGHT_SCALE,
        ),
    },
    outputs={
        "q_payload": TensorSpec(
            description="Each row's query heads' E2M1 values, a head's 64 bytes its four groups in turn.",
            shape=("n_rows", "n_heads", HEAD_DIM // 2),
            dtype=_UINT8,
            error_bounds=_EXACT,
        ),
        "q_scales": TensorSpec(
            description=(
                f"Each row's query heads' E8M0 scales, a group's {HEAD_SLOTS} head slots in aiter's "
                "transposed 16 x 4 order."
            ),
            shape=("n_rows", 1, _GROUPS, 16, HEAD_SLOTS // 16),
            dtype=_UINT8,
            error_bounds=_EXACT,
        ),
        "q_weights": TensorSpec(
            description="Each row's head weights in float32, times weight_scale.",
            shape=("n_rows", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: each page a dense run of the merged MLA cache's block, the next page a block's bytes on
            "strided_rows": LayoutVariant(
                layouts={"cache": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3Fp4IndexerDecodePrepReference(),
    baseline=KimiK3Fp4IndexerDecodePrepBaseline(),
)

CONTRACTS = (KIMI_K3_FP4_INDEXER_DECODE_PREP,)
