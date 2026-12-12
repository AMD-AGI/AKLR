# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer before the scores of a decode step, with an MXFP4 index cache, as vLLM runs it on ROCm
(``models/kimi_k3/amd/dsa.py``, ``_fp4_indexer``, a step of decodes alone): the step's keys stored into the index
cache, the top-k rows reset, and the queries quantized with their head weights scaled. vLLM runs them as three
launches (``store_keys``, ``out.fill_(-1)``, ``quantize_queries_and_weights``); this op is the three in one. The
scores and the top-k stay vLLM's, which takes what the op returns as ``_fp4_indexer``'s ``q_payload``, ``q_scales``
and ``q_weights``.

``kimi_k3_fp4_indexer_decode`` is the whole of that call for a step of decodes alone: the key store, then each row's
scores of its sequence's keys on this rank and its top-k keys with their scores, which vLLM runs after the
preparation as aiter's scorer (``score_paged``) and aiter's per-row top-k (``_select``), a launch each. Under decode
context parallelism a rank holds an eighth of a sequence's keys, so up to 16K tokens of context every row has at most
its top-k of 2048 keys and the top-k is a format conversion: the keys in order, their scores beside them.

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
    KimiK3Fp4IndexerDecodeBaseline,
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
    KimiK3Fp4IndexerDecodeReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_FP4_INDEXER_DECODE", "KIMI_K3_FP4_INDEXER_DECODE_PREP"]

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

# a served row's keys on a rank at 8K-10K tokens of context under DCP 8: its sequence's 18th page (1089..1152 keys),
# every row's bound within that page, as a request's verify rows' are (aiter's scorer walks a sequence to its last
# row's page); a table of fewer pages: every row all of its keys
_SERVED_PAGES = 18
_SERVED_KEYS = f"{KEYS_PER_PAGE} * min(n_table_pages, {_SERVED_PAGES})"
_PREP = KIMI_K3_FP4_INDEXER_DECODE_PREP

KIMI_K3_FP4_INDEXER_DECODE = OpContract(
    contract_id="kimi_k3_fp4_indexer_decode@1.0",
    description=(
        "vLLM's Kimi-K3.1 DSA indexer of a decode step on one rank, with an MXFP4 index cache (the whole of "
        "_fp4_indexer for a step of decodes alone): the step's keys stored, then each row's scores of its "
        "sequence's keys and its top-k keys with their scores. Key i is stored at slot slots[i] of cache as "
        "kimi_k3_fp4_indexer_decode_prep@1.0 stores it, nothing for a negative slot. The rows are n_seqs sequences "
        "of n_rows / n_seqs rows each, in order. Row r of sequence s has the keys j < row_ends[r] (none below 1, at "
        f"most {KEYS_PER_PAGE} * n_table_pages), key j the cache's slot block_table[s, j // {KEYS_PER_PAGE}] * "
        f"{KEYS_PER_PAGE} + j % {KEYS_PER_PAGE} as the store leaves it, its scale bytes E8M0 codes other than 255. "
        "The row's score of key j is the sum over heads h of relu(q_h . k_j) * (float32(weights[r, h]) * "
        "float32(weight_scale)), q_h the row's MXFP4 head and k_j the MXFP4 key, both decoded exactly, in float32. "
        "A row of at most topk keys holds indices[r, j] = j and scores[r, j] = its score for each key j in order, "
        "then -1 and -inf (what aiter's top-k leaves of such a row: every key, in order). A row of more keys holds "
        "its topk highest-scoring keys and their scores, in any order, any of the keys that tie the topk-th. "
        f"{_QUANTIZATION}"
    ),
    op_type="fp4_indexer_decode_prep",
    axes={
        "n_rows": axis("Query rows of the step: its decode tokens.", 1, 65536, is_var=True),
        "n_seqs": axis(
            "Sequences (requests) of the step, each of n_rows / n_seqs rows.", 1, 65536, is_var=True
        ),
        "n_keys": _PREP.axes["n_keys"],
        "n_heads": _PREP.axes["n_heads"],
        "topk": axis("Top-k entries per row: whole pages.", KEYS_PER_PAGE, 65536, multiple_of=KEYS_PER_PAGE),
        "n_pages": _PREP.axes["n_pages"],
        # a row reads the table up to its own keys' pages: any width serves
        "n_table_pages": axis(
            "Pages of a sequence's block table (vLLM's width: the model's longest sequence on a rank).",
            1,
            _MAX_PAGES,
            is_var=True,
            any_size=True,
        ),
    },
    constraints=(
        "n_heads != 48",
        "n_rows % n_seqs == 0",
        "n_keys <= n_rows",
        f"n_keys <= {KEYS_PER_PAGE} * n_pages",
    ),
    inputs={
        "q": _PREP.inputs["q"],
        "keys": _PREP.inputs["keys"],
        "slots": _PREP.inputs["slots"],
        "weights": _PREP.inputs["weights"],
        "cache": TensorSpec(
            description=(
                f"This layer's index cache, as vLLM views it: pages of {KEYS_PER_PAGE} keys, a page's "
                f"{KEYS_PER_PAGE * KEY_BYTES} bytes its keys' E2M1 values group by group, then their E8M0 "
                "scales. The step's keys are stored into it, and the rows' keys read from it."
            ),
            shape=("n_pages", KEYS_PER_PAGE, KEY_BYTES),
            dtype=_UINT8,
            # any E2M1 codes, the scales 2^-63 .. 1: a product of a query and a key stays a normal float32
            distribution=IntRangeDistribution(lo=64, hi=127),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "block_table": TensorSpec(
            description="Each sequence's pages of the index cache, in key order (vLLM's block table rows).",
            shape=("n_seqs", "n_table_pages"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="n_pages - 1"),
        ),
        "row_ends": TensorSpec(
            description="Each row's key count on this rank: its causal bound, localized (vLLM's row_ends).",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(
                lo=f"{_SERVED_KEYS} - {KEYS_PER_PAGE - 1} * min(1, n_table_pages // {_SERVED_PAGES})",
                hi=_SERVED_KEYS,
            ),
        ),
        "weight_scale": _PREP.inputs["weight_scale"],
    },
    outputs={
        "indices": TensorSpec(
            description="Each row's top-k keys (vLLM's topk_indices_buffer rows), -1 past a short row's keys.",
            shape=("n_rows", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # exact once the reference's check has put a full row in one order and taken a tied key for the
            # reference's
            error_bounds=_EXACT,
        ),
        "scores": TensorSpec(
            description="The scores of indices' keys (vLLM's DCP score rows), -inf past a short row's keys.",
            shape=("n_rows", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # exact once the reference's check has taken a score within its tolerance for the reference's
            error_bounds=_EXACT,
        ),
    },
    layout_variants=_PREP.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3Fp4IndexerDecodeReference(),
    baseline=KimiK3Fp4IndexerDecodeBaseline(),
)

CONTRACTS = (KIMI_K3_FP4_INDEXER_DECODE_PREP, KIMI_K3_FP4_INDEXER_DECODE)
