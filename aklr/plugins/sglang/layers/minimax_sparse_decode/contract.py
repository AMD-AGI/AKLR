# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's sparse decode attention, as sglang runs it after the indexer's block top-k
(minimax_sparse_decode in srt/layers/attention/minimax_sparse_ops/minimax_sparse.py, which calls
flash_decode_with_gqa_share_sparse in kernels/ops/attention/minimax_sparse/decode/topk_sparse.py): each query
row attends the positions of the KV blocks its KV head's top-k selects, read through its request's
req_to_token row.

The top-k is sglang 1.0.0's decode radix top-k (JIT): a set of the context's blocks, its selected blocks first in
no particular order, then -1. The scale is sglang's default, head_dim ** -0.5: MiniMax-M3's decode passes no
sm_scale, and unit q, k and v scales."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    BlockTopkDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
    VisibleLengthDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.layers.minimax_sparse_decode.baseline import MinimaxSparseDecodeBaseline
from aklr.plugins.sglang.layers.minimax_sparse_decode.reference import MinimaxSparseDecodeReference

__all__ = ["CONTRACTS", "MINIMAX_SPARSE_DECODE"]

_FINITE = FiniteDistribution()

MINIMAX_SPARSE_DECODE = OpContract(
    contract_id="minimax_sparse_decode@1.0",
    description=(
        "sglang's MiniMax-M3 sparse decode attention (flash_decode_with_gqa_share_sparse): query row r reads its "
        "request's row req_to_token[req_pool_indices[r]]. KV head g's top-k entries for the row, "
        "topk_indices[g, r], name KV blocks: block b names positions block_size*b .. block_size*b + "
        "block_size - 1, of which those below the row's visible length, min(seq_lens[r], max_context), are "
        "read from KV pool slot req_to_token[req, p], once per time the block is named; -1 names none. A row's "
        "named blocks come first, distinct and in any order. Each query head h attends with KV head h // "
        "(n_q_heads / n_kv_heads): softmax over the attended tokens of q . k * head_dim ** -0.5, weights "
        "applied to their v; the pool's values are read as they are (fp8 unscaled). A row that attends no "
        "token outputs 0."
    ),
    op_type="minimax_sparse_decode",
    axes={
        "n_rows": axis("Query rows: one decode token each, padding rows included.", 1, 65536, is_var=True),
        "n_q_heads": axis("Query heads on this rank.", 1, 256),
        "n_kv_heads": axis("KV heads on this rank.", 1, 64),
        "head_dim": axis("Dims of a query, key and value head.", 16, 512),
        "topk": axis("Entries of a row's top-k list, per KV head.", 1, 4096),
        "n_slots": axis("Slots of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_reqs": axis("Rows of req_to_token: the request pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_context": axis(
            "Positions a request row of req_to_token holds.", 1, 2**31 - 1, is_var=True, any_size=True
        ),
    },
    attrs={
        "block_size": attr(
            "Positions a KV block holds: the sparse attention's block_size_k.",
            128,
            16,
            32,
            64,
            256,
            default=128,
            param_name="block_size",
            abbrev="block",
        ),
    },
    constraints=("n_q_heads % n_kv_heads == 0",),
    inputs={
        "q": TensorSpec(
            description="Each row's query, per query head.",
            shape=("n_rows", "n_q_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "k_cache": TensorSpec(
            description="This layer's key pool, a key per slot and KV head; fp8 holds no scale.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN, DType.BFLOAT16)),
            distribution=_FINITE,
        ),
        "v_cache": TensorSpec(
            description="This layer's value pool, as the key pool.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="k_cache"),
            distribution=_FINITE,
        ),
        "req_to_token": TensorSpec(
            description="Each request's pool slot per logical position.",
            shape=("n_reqs", "max_context"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1"),
        ),
        "req_pool_indices": TensorSpec(
            description="Each row's request: its row of req_to_token (sglang's slot_ids).",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT64, DType.INT32)),
            distribution=IntRangeDistribution(lo=0, hi="n_reqs - 1"),
        ),
        "topk_indices": TensorSpec(
            description=(
                "Each KV head's selected blocks of each row's context, as sglang's decode radix top-k leaves "
                "them: distinct blocks first, in any order, then -1. Drawn as long contexts': distinct blocks "
                "of the context's lower half, which the long lengths drawn make valid, every fourth row fewer "
                "of them; every 64th row, drawn short, block 0 alone, or none for a length of 0."
            ),
            shape=("n_kv_heads", "n_rows", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=BlockTopkDistribution(hi="(max_context - 1) // block_size"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each row's visible length: its query's position + 1. Drawn as long contexts', the upper half "
                "of max_context, but every 64th row short (0 to 7)."
            ),
            shape=("n_rows",),
            dtype=DTypeSpec(same_as_tensor="req_pool_indices"),
            distribution=VisibleLengthDistribution(hi="max_context"),
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each row's attention output per query head.",
            shape=("n_rows", "n_q_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="q"),
            # sglang's Triton kernel rounds the softmax weights to bf16: about 51 dB at MiniMax-M3's shapes
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=MinimaxSparseDecodeReference(),
    baseline=MinimaxSparseDecodeBaseline(),
)

CONTRACTS = (MINIMAX_SPARSE_DECODE,)
