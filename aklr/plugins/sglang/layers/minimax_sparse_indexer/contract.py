# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    PrefillBatchDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.layers.minimax_sparse_indexer.baseline import (
    MinimaxDecodeIndexTopkBaseline,
    MinimaxPrefillIndexTopkBaseline,
)
from aklr.plugins.sglang.layers.minimax_sparse_indexer.reference import MinimaxIndexTopkReference

__all__ = ["CONTRACTS", "MINIMAX_DECODE_INDEX_TOPK", "MINIMAX_PREFILL_INDEX_TOPK"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# a table of 16384 blocks of 128 keys: the widest sglang's JIT radix top-k selects over
_KV_LIMIT = 16384 * 128
_SELECTION = (
    "A row's blocks are its keys 128 at a time; block b's score is the most q . k of a key in it the row sees "
    "(bf16 q, fp8 k, the same up to a positive scale as sglang's sm_scale * log2e * max). Its last block (the one "
    "it is in) is selected first, then the highest of the others (ties: the lower block), 16 in all; a row of at "
    "most 16 blocks takes them all. out holds the blocks ascending, then -1. Where two float32 accumulations can "
    "rank two blocks either way (scores within 2 * head_dim * 2^-24 * |q| * the larger |k| of each block), the "
    "choice between them is the kernel's."
)


def _shared_inputs(rows):
    """q, the index-K pool and the request table, as minimax_sparse hands them for M3's one index head."""
    return {
        "q": TensorSpec(
            description="Each row's index query: normed and RoPE'd, one head.",
            shape=(rows, 1, "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "k_cache": TensorSpec(
            description=(
                "This layer's index keys, a slot a token: fp8 e4m3, unscaled (sglang's gfx950 default, "
                "SGLANG_OPT_MINIMAX_M3_FP8_INDEX_CACHE, stored at a unit scale)."
            ),
            shape=("n_slots", 1, "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "req_to_token": TensorSpec(
            description="Each request slot's key slot per position (sglang's page size 1: any slot).",
            shape=("max_reqs", "max_kv_len"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1"),
        ),
    }


def _out(rows):
    """sglang's topk_idx: [index heads, rows, topk]."""
    return {
        "out": TensorSpec(
            description="Each row's 16 blocks, ascending, then -1.",
            shape=(1, rows, "topk"),
            dtype=_INT32,
            # equal up to blocks whose scores float32 rounding cannot rank: the reference's check
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    }


_COMMON_AXES = {
    "head_dim": axis("Values of the index head.", 128, 128),
    "n_slots": axis("Slots of the index-K pool.", 1, 2**26, is_var=True, any_size=True),
    "max_reqs": axis("Request slots of the table.", 1, 65536, is_var=True, any_size=True),
    "topk": axis("Blocks a row selects.", 16, 16),
}

MINIMAX_DECODE_INDEX_TOPK = OpContract(
    contract_id="minimax_decode_index_topk@1.0",
    description=(
        "MiniMax-M3's sparse-attention block index for decode rows, as sglang 1.0.0's flash_decode_with_topk_idx "
        "computes it for the index head (block 128, top 16, no init block, one local block, max scores, no index "
        "value): row r is request slot_ids[r]'s next token, and sees its first seq_lens[r] keys, the slots "
        "req_to_token[slot_ids[r]] names. " + _SELECTION
    ),
    op_type="minimax_sparse_indexer",
    axes={
        "n_rows": axis("Decode rows: a request each.", 1, 4096, is_var=True),
        **_COMMON_AXES,
        "max_kv_len": axis("Table width: the longest context.", 1, _KV_LIMIT, is_var=True),
    },
    constraints=("n_rows <= max_reqs",),
    inputs={
        **_shared_inputs("n_rows"),
        "seq_lens": TensorSpec(
            description=(
                "Each row's context length, the table's width at most; drawn as long contexts, at least half "
                "the table."
            ),
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT64, DType.INT32)),
            distribution=DrawnIntRangeDistribution(
                lo=0, hi="max_kv_len", draw_lo="max_kv_len // 2", draw_hi="max_kv_len"
            ),
        ),
        "slot_ids": TensorSpec(
            description="Each row's request slot, distinct.",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="max_reqs - 1", distinct=True),
        ),
    },
    outputs=_out("n_rows"),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MinimaxIndexTopkReference(),
    baseline=MinimaxDecodeIndexTopkBaseline(),
)

MINIMAX_PREFILL_INDEX_TOPK = OpContract(
    contract_id="minimax_prefill_index_topk@1.0",
    description=(
        "MiniMax-M3's sparse-attention block index for prefill rows, as sglang 1.0.0's "
        "flash_prefill_with_topk_index computes it for the index head (a query block of one token, key block "
        "128, top 16, no init block, one local block, max scores, no index value): request b's new tokens are "
        "rows cu_seqlens[b] .. cu_seqlens[b + 1] - 1, after its prefix_lens[b] cached ones, its slots "
        "req_to_token[slot_ids[b]]; its row i is at position prefix_lens[b] + i and sees the keys up to it "
        "(seq_lens[b] = prefix_lens[b] + its new tokens). " + _SELECTION
    ),
    op_type="minimax_sparse_indexer",
    axes={
        "n_tokens": axis("Rows: the new tokens of the batch.", 1, 2**17, is_var=True),
        "batch": axis("Requests.", 1, 4096, is_var=True),
        "n_offsets": axis("Offsets in cu_seqlens: batch + 1.", 2, 4097, is_var=True),
        **_COMMON_AXES,
        "max_kv_len": axis("Table width: the longest sequence.", 1, _KV_LIMIT, is_var=True),
    },
    constraints=(
        "n_offsets == batch + 1",
        "batch <= n_tokens",
        "batch <= max_reqs",
        "n_tokens <= batch * max_kv_len",
    ),
    inputs={
        **_shared_inputs("n_tokens"),
        "slot_ids": TensorSpec(
            description="Each request's slot, distinct.",
            shape=("batch",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="max_reqs - 1", distinct=True),
        ),
        # the three drawn together: a chunk of a max_kv_len-token sequence, then new prompts
        "cu_seqlens": TensorSpec(
            description="Where each request's rows start, then n_tokens.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=PrefillBatchDistribution(
                field="cu_seqlens", tokens="n_tokens", context="max_kv_len"
            ),
        ),
        "seq_lens": TensorSpec(
            description="Each request's sequence length, its new tokens included; the table's width at most.",
            shape=("batch",),
            dtype=_INT32,
            distribution=PrefillBatchDistribution(field="seq_lens", tokens="n_tokens", context="max_kv_len"),
        ),
        "prefix_lens": TensorSpec(
            description="Each request's tokens cached before its new ones.",
            shape=("batch",),
            dtype=_INT32,
            distribution=PrefillBatchDistribution(
                field="prefix_lens", tokens="n_tokens", context="max_kv_len"
            ),
        ),
    },
    outputs=_out("n_tokens"),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MinimaxIndexTopkReference(),
    baseline=MinimaxPrefillIndexTopkBaseline(),
)

CONTRACTS = (MINIMAX_DECODE_INDEX_TOPK, MINIMAX_PREFILL_INDEX_TOPK)
