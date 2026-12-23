# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's block-sparse prefill attention, the step after the indexer in sglang's minimax_sparse_prefill
(srt/layers/attention/minimax_sparse_ops/minimax_sparse.py): each new query row attends, causally, the 128-token
key blocks of its request's context its top-k list names. One request or a ragged batch of them: the requests are
an axis. sglang 1.0.0 runs it on gfx950 as the Gluon prefill (gluon_sparse_prefill), else as the Triton kernel
flash_prefill_with_gqa_share_sparse; one query row a query block (block_size_q 1), as the backend runs it."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    SparsePrefillBatchDistribution,
    SqnrBound,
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
from aklr.plugins.sglang.layers.minimax_sparse_prefill.baseline import MinimaxSparsePrefillBaseline
from aklr.plugins.sglang.layers.minimax_sparse_prefill.reference import MinimaxSparsePrefillReference

__all__ = ["CONTRACTS", "MINIMAX_SPARSE_PREFILL"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# MiniMax-M3's softmax scale, 1 / sqrt(128)
_SM_SCALE = 128**-0.5


def _batch(field: str):
    """The batch's ``field``: a fresh batch's without prefixes."""
    return tuple(
        (
            when,
            SparsePrefillBatchDistribution(
                field=field,
                requests="batch",
                rows="n_rows",
                context="max_context",
                kv_slots="n_slots",
                slots="n_reqs",
                fresh=fresh,
            ),
        )  # fmt: skip
        for when, fresh in (("fresh", True), (None, False))
    )


MINIMAX_SPARSE_PREFILL = OpContract(
    contract_id="minimax_sparse_prefill@1.0",
    description=(
        "MiniMax-M3's block-sparse prefill attention (sglang's minimax_sparse_prefill after its indexer): "
        "request b's new rows are rows cu_seqlens[b] .. cu_seqlens[b + 1] - 1; row j of them is the token at "
        "position prefix_lens[b] + j of its context of seq_lens[b] tokens, whose token at position p is KV pool "
        "slot req_to_token[slot_ids[b], p]. Query head h reads KV head g = h // (n_q_heads / n_kv_heads), and "
        "attends, of the context, the keys at positions up to its own that lie in a 128-token block "
        "(positions 128 * e .. 128 * e + 127) named by an entry e >= 0 of its row's list topk_idx[g, row]: "
        "softmax over them of q . k * k_scale * sm_scale, weights applied to v * v_scale (fp8 keys and values "
        "decoded as they are, then scaled). A row that attends no key outputs 0. A list holds its valid "
        "entries first, distinct, in any order (as sglang's indexer top-k hands them over), then -1. Each "
        "request holds at least one row."
    ),
    op_type="minimax_sparse_prefill",
    axes={
        "n_rows": axis("New query rows of every request, request after request.", 1, 2**20, is_var=True),
        "batch": axis("Requests.", 1, 4096, is_var=True),
        "n_offsets": axis("Offsets in cu_seqlens: batch + 1.", 2, 4097, is_var=True),
        "n_q_heads": axis("Query heads on this rank.", 1, 128),
        "n_kv_heads": axis("KV heads on this rank.", 1, 16),
        "head_dim": axis("Dims of a query, key and value head.", 16, 256),
        "topk": axis("Entries of a row's block list.", 1, 256),
        "n_slots": axis("Slots of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_reqs": axis("Rows of req_to_token: the request pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "max_context": axis(
            "Positions a request row of req_to_token holds.", 1, 2**31 - 1, is_var=True, any_size=True
        ),
    },
    attrs={
        "fresh": attr(
            "Whether every request is new, no prefix cached (every prefix_lens 0), as sglang's host lengths "
            "say before the call.",
            False,
            True,
            default=False,
            param_name="fresh",
        ),
    },
    constraints=(
        "n_offsets == batch + 1",
        "batch <= n_rows",
        "batch <= n_reqs",
        "n_q_heads % n_kv_heads == 0",
    ),
    inputs={
        "q": TensorSpec(
            description="Each new row's query, per query head.",
            shape=("n_rows", "n_q_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "k_cache": TensorSpec(
            description="This layer's key pool, a key per slot and KV head, the new rows' included.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "v_cache": TensorSpec(
            description="This layer's value pool, as the key pool.",
            shape=("n_slots", "n_kv_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="k_cache"),
            distribution=_FINITE,
        ),
        "req_to_token": TensorSpec(
            description="Each request row's pool slot per position (pages of 64 slots, as drawn).",
            shape=("n_reqs", "max_context"),
            dtype=_INT32,
            distribution=_batch("req_to_token"),
        ),
        "slot_ids": TensorSpec(
            description="Each request's row of req_to_token, distinct.",
            shape=("batch",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=_batch("slot_ids"),
        ),
        "topk_idx": TensorSpec(
            description=(
                "Each row's list of key blocks per KV head: valid entries first, distinct, in any order, then "
                "-1. Drawn as an indexer picks them: every block up to the row's own when they fit, else its "
                "own, the first and the one before its own, then the best by a score, shuffled."
            ),
            shape=("n_kv_heads", "n_rows", "topk"),
            dtype=_INT32,
            distribution=_batch("topk_idx"),
        ),
        "cu_seqlens": TensorSpec(
            description="Where each request's rows start, then n_rows; rising.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=_batch("cu_seqlens"),
        ),
        "seq_lens": TensorSpec(
            description="Each request's context: its prefix, then its new rows.",
            shape=("batch",),
            dtype=_INT32,
            distribution=_batch("seq_lens"),
        ),
        "prefix_lens": TensorSpec(
            description="Each request's tokens cached before this prefill: 0 in a fresh batch; drawn 0 but for the last "
            "request's otherwise.",
            shape=("batch",),
            dtype=_INT32,
            distribution=_batch("prefix_lens"),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=_SM_SCALE,
        ),
        "k_scale": ScalarSpec(
            description="The key pool's dequantization scale.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=1.0,
        ),
        "v_scale": ScalarSpec(
            description="The value pool's dequantization scale.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=1.0,
        ),
        "context_tokens": ScalarSpec(
            description=(
                "The tokens of the batch's contexts, each request's seq_lens rounded up to whole 128-token "
                "blocks, or more: what the caller knows of seq_lens on the host. Scratch that holds the "
                "contexts is sized by it, or by req_to_token's width where that is less."
            ),
            dtype=DType.INT32,
            interval=(128, 2**31 - 1),
            default=2**21,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each row's attention output per query head.",
            shape=("n_rows", "n_q_heads", "head_dim"),
            dtype=DTypeSpec(same_as_tensor="q"),
            # sglang's Gluon prefill: about 53 dB on the schemas' workloads; fp8 QK products about 50 dB
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=MinimaxSparsePrefillReference(),
    baseline=MinimaxSparsePrefillBaseline(),
)

CONTRACTS = (MINIMAX_SPARSE_PREFILL,)
