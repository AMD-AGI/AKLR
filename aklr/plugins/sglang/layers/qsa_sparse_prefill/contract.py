# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen sparse attention (QSA) for prefill, as sglang's QwenSparseAttnBackend runs it in forward_extend's
non-speculative branch (srt/layers/attention/qwen_sparse_attn_backend.py): a chunk of requests, each a run of query
rows at the end of its context; each row attends the context tokens its top-k list names, read from the KV pool
through the request's req_to_token row (sglang packs every request's whole context first, pack_qsa_prefill_kv,
then runs its Triton kernel on the packed copy)."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    CuSeqlensDistribution,
    DrawnIntRangeDistribution,
    DrawnSparseTopkDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.layers.qsa_sparse_prefill.baseline import QsaSparsePrefillBaseline
from aklr.plugins.sglang.layers.qsa_sparse_prefill.reference import QsaSparsePrefillReference

__all__ = ["CONTRACTS", "QSA_SPARSE_PREFILL"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# Qwen3.8's softmax scale, 1 / sqrt(256)
_SM_SCALE = 0.0625

QSA_SPARSE_PREFILL = OpContract(
    contract_id="qsa_sparse_prefill@1.0",
    description=(
        "sglang's QSA sparse attention for prefill (QwenSparseAttnBackend.forward_extend, non-speculative): "
        "request b holds query rows cu_seqlens_q[b] .. cu_seqlens_q[b + 1] - 1, the last q_len of its seq_lens[b] "
        "context tokens, so row r sits at position seq_lens[b] - q_len + (r - cu_seqlens_q[b]); its context is "
        "req_to_token row req_pool_indices[b]. Row r attends the logical positions p its top-k list names among its "
        "first min(topk, position + 1) columns with 0 <= p < seq_lens[b]; -1 names none, and a position named more "
        "than once counts once. Position p is read from KV pool slot req_to_token[req, p]. Each query head h attends "
        "with KV head h // (n_q_heads / n_kv_heads): softmax over the attended tokens of q . k * sm_scale, weights "
        "applied to their v; the pool's values are read as they are (fp8 unscaled). A row that attends no token "
        "outputs 0."
    ),
    op_type="qsa_sparse_prefill",
    axes={
        "n_rows": axis(
            "Query rows of the chunk, every request's.",
            1,
            1 << 20,
            is_var=True,
            any_size=True,
        ),
        "n_q_heads": axis("Query heads on this rank.", 1, 256),
        "n_kv_heads": axis("KV heads on this rank.", 1, 64),
        "head_dim": axis("Dims of a query, key and value head.", 16, 512),
        "topk": axis("Entries of a row's top-k list.", 1, 65536),
        "n_seqs": axis("Requests in the chunk.", 1, 65536, is_var=True, any_size=True),
        "n_starts": axis("Request boundaries: n_seqs + 1.", 2, 65537, is_var=True, any_size=True),
        "n_slots": axis("Slots of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_reqs": axis("Rows of req_to_token: the request pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_context": axis(
            "Positions a request row of req_to_token holds: sglang's context length and a few.",
            1,
            2**31 - 1,
            is_var=True,
            any_size=True,
        ),
    },
    constraints=("n_q_heads % n_kv_heads == 0", "n_starts == n_seqs + 1", "n_seqs <= n_rows"),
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
            description="Each request's row of req_to_token.",
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_reqs - 1", distinct=True),
        ),
        "cu_seqlens_q": TensorSpec(
            description="Each request's first query row; the last entry is n_rows.",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_rows"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each request's context length, its cached prefix and its query rows; at least its query rows, at "
                "most max_context. Drawn long: at least n_rows + (max_context - n_rows) // 2, so every row sees past "
                "the top-k entries drawn."
            ),
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=1, hi="max_context", draw_lo="n_rows + (max_context - n_rows) // 2", draw_hi="max_context"
            ),
        ),
        "topk_indices": TensorSpec(
            description=(
                "Each row's top-k logical positions of its request's context, in any order and number, -1 for "
                "none: any position of a req_to_token row; sglang's indexer names distinct positions the row sees, "
                "valid ones first. Drawn below every row's position: distinct entries of one run of the cached "
                "prefix (every 64th row starts with the entries 0 to 7), then two entries of three rows in four made "
                "-1, the last of that range, or repeats."
            ),
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=DrawnSparseTopkDistribution(
                draw_hi="(max_context - n_rows) // 2", hi="max_context - 1"
            ),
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
            # sglang's kernel rounds the scaled queries and the softmax weights to bf16: about 51 dB on its own
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=QsaSparsePrefillReference(),
    baseline=QsaSparsePrefillBaseline(),
)

CONTRACTS = (QSA_SPARSE_PREFILL,)
