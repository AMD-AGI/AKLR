# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen sparse attention (QSA) for decode and speculative verify, as sglang's QwenSparseAttnBackend runs it
in _forward_paged_attention (srt/layers/attention/qwen_sparse_attn_backend.py): each query row attends the KV
pool tokens its top-k list selects, read through the request's req_to_token row.

The list is either logical token positions or, as the backend hands it over by default for decode and
target_verify (defer_block_expansion), the indexer's compressed blocks of compress_ratio tokens, which sglang
expands before the attention (_expand_block_indices). Every query row of decode and verify sits at position
seq_len - 1 of its request (the backend's decode_logical_positions), so the blocks' expansion here reads the
row's seq_len for that position."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SparseTopkDistribution,
    SqnrBound,
    VisibleLengthDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.layers.qsa_sparse_decode.baseline import QsaSparseDecodeBaseline
from aklr.plugins.sglang.layers.qsa_sparse_decode.reference import QsaSparseDecodeReference

__all__ = ["CONTRACTS", "QSA_SPARSE_DECODE"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# Qwen3.8's softmax scale, 1 / sqrt(256)
_SM_SCALE = 0.0625

QSA_SPARSE_DECODE = OpContract(
    contract_id="qsa_sparse_decode@1.0",
    description=(
        "sglang's QSA sparse attention for decode and speculative verify (QwenSparseAttnBackend."
        "_forward_paged_attention): query row r reads its request's row req_to_token[req_pool_indices[r]]. "
        "Its top-k entries name logical positions (compress_ratio 1) or compressed blocks (compress_ratio "
        "c > 1: block b names positions c*b .. c*b + c - 1, and the row also attends the positions of its "
        "incomplete last block, c * (seq_len[r] // c) .. seq_len[r] - 1); -1 names none. A position p is "
        "valid when 0 <= p < seq_len[r] and is read from KV pool slot req_to_token[req, p], once per time it "
        "is named; with compress_ratio 1 only the valid entries among the row's first n columns count, n "
        "being the row's number of valid entries (sglang packs the row as if they were a prefix). Each query head h attends with KV head h // (n_q_heads / n_kv_heads): softmax over the "
        "attended tokens of q . k * sm_scale, weights applied to their v; the pool's values are read as "
        "they are (fp8 unscaled). A row that attends no token outputs 0."
    ),
    op_type="qsa_sparse_decode",
    axes={
        "n_rows": axis(
            "Query rows: one token each (decode, or a verify draft token), padding rows included.",
            1,
            65536,
            is_var=True,
        ),
        "n_q_heads": axis("Query heads on this rank.", 1, 256),
        "n_kv_heads": axis("KV heads on this rank.", 1, 64),
        "head_dim": axis("Dims of a query, key and value head.", 16, 512),
        "topk": axis("Entries of a row's top-k list.", 1, 65536),
        "n_slots": axis("Slots of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_reqs": axis("Rows of req_to_token: the request pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_context": axis(
            "Positions a request row of req_to_token holds.", 1, 2**31 - 1, is_var=True, any_size=True
        ),
    },
    attrs={
        "compress_ratio": attr(
            "Positions a top-k entry names: 1, a logical position; else a compressed block of that many "
            "positions, expanded as the backend's _expand_block_indices does.",
            1,
            4,
            default=1,
            param_name="compress_ratio",
            abbrev="ratio",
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
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT8_E4M3FN)),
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
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1"),
        ),
        "req_pool_indices": TensorSpec(
            description="Each row's request: its row of req_to_token.",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_reqs - 1"),
        ),
        "topk_indices": TensorSpec(
            description=(
                "Each row's top-k positions or blocks (compress_ratio) of its request's context, in any order "
                "and number, -1 for none. A decode or verify row holds its valid entries first; an MTP "
                "draft-decode row holds its request's frozen selection, padded with -1, then the drafted tail. "
                "Drawn as a long context's: distinct entries of the context's lower half, which the long "
                "lengths drawn make valid (every 64th row, drawn short, starts with the entries 0 to 7); then "
                "two entries of three rows in four are made -1, the last of the context, or repeats."
            ),
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=SparseTopkDistribution(hi="(max_context - 1) // compress_ratio"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each row's visible length: its query's position + 1; 0 for a row that sees nothing. Drawn "
                "as long contexts', the upper half of max_context, but every 64th row short (0 to 7)."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=VisibleLengthDistribution(hi="max_context"),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=_SM_SCALE,
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each row's attention output per query head.",
            shape=("n_rows", "n_q_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="q"),
            # sglang's kernel rounds the softmax weights to bf16: about 45 dB on the schema's workloads
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=QsaSparseDecodeReference(),
    baseline=QsaSparseDecodeBaseline(),
)

CONTRACTS = (QSA_SPARSE_DECODE,)
