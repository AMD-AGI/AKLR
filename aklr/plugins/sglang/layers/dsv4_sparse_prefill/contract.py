# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's sparse prefill attention as sglang 1.0.0 runs it on gfx950 (DeepseekV4HipRadixBackend.
_forward_prefill_opus): each head of each query attends bf16 rows of 512 values named by a CSR list, the
compressed history's top-k for the layers with a compressor (ratios 1 and 2) and then the request's SWA rows, or
the SWA rows alone; keys and values are the same rows; a per-head sink sits in the softmax's denominator only.

sglang dequantizes the rows into workspaces and turns its padded per-query lists into the CSR lists before the
call; the index buffers keep that capacity (queries x list width), only their first indptr[n_tokens] entries read."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.layers.dsv4_sparse_prefill.baseline import Dsv4SparsePrefillBaseline
from aklr.plugins.sglang.layers.dsv4_sparse_prefill.reference import Dsv4SparsePrefillReference

__all__ = ["CONTRACTS", "DSV4_SPARSE_PREFILL", "HEAD_DIM"]

HEAD_DIM = 512  # a row and a query head: 448 latent values, then 64 RoPE'd ones
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
_ROW_LIMIT = 2**31 - 1  # rows and entries are int32


def _rows(description: str, rows: str) -> TensorSpec:
    return TensorSpec(description=description, shape=(rows, HEAD_DIM), dtype=_BF16, distribution=_FINITE)


def _indices(description: str, entries: str, rows: str) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=(entries,),
        dtype=_INT32,
        distribution=IntRangeDistribution(lo="0", hi=f"{rows} - 1"),
    )


def _indptr(description: str, entries: str) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=("n_offsets",),
        dtype=_INT32,
        # a query may read no row of a source: the first of a sequence has no compressed history
        distribution=CuSeqlensDistribution(min_seqlen=0, total=entries),
    )


DSV4_SPARSE_PREFILL = OpContract(
    contract_id="dsv4_sparse_prefill@1.0",
    description=(
        "DeepSeek-V4's sparse prefill attention on bf16 rows (sglang's DeepseekV4HipRadixBackend."
        "_forward_prefill_opus, the call it makes of opus_sparse_prefill): query t reads the rows "
        "kv[indices[indptr[t]:indptr[t + 1]]] and, with an extend source, then the rows "
        "extend_kv[extend_indices[extend_indptr[t]:extend_indptr[t + 1]]], each once a time it is named; a row is "
        "a key and its value. Each head's scores are q . row * sm_scale; its softmax has the head's attn_sink as "
        "one more logit in the denominator only; the output is the softmax-weighted sum of the rows, 0 for a "
        "query that reads none."
    ),
    op_type="dsv4_sparse_prefill",
    axes={
        "n_tokens": axis("Queries in this call: the extend's tokens.", 1, 131072, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "n_rows": axis("Rows of the first source.", 1, _ROW_LIMIT, is_var=True, any_size=True),
        "n_indices": axis(
            "Entries of indices; the first indptr[n_tokens] are read.",
            1,
            _ROW_LIMIT,
            is_var=True,
            any_size=True,
        ),
        "n_extend_rows": axis("Rows of the extend source.", 1, _ROW_LIMIT, is_var=True, any_size=True),
        "n_extend_indices": axis(
            "Entries of extend_indices; the first extend_indptr[n_tokens] are read.",
            1,
            _ROW_LIMIT,
            is_var=True,
            any_size=True,
        ),
        "n_offsets": axis("Entries of each indptr: n_tokens + 1.", 2, 131073, is_var=True),
    },
    attrs={
        # the extend source comes whole: its rows and their CSR
        "has_extend_kv": attr(
            "Whether the extend source is passed: the SWA rows after the compressed top-k (ratios 1 and 2).",
            False,
            True,
            default=False,
            abbrev="extend",
        ),
        "has_extend_indices": attr(
            "Whether extend_indices is passed.", False, True, default=False, abbrev="ext_idx"
        ),
        "has_extend_indptr": attr(
            "Whether extend_indptr is passed.", False, True, default=False, abbrev="ext_ptr"
        ),
    },
    constraints=(
        "n_offsets == n_tokens + 1",
        "has_extend_kv == has_extend_indices",
        "has_extend_kv == has_extend_indptr",
    ),
    inputs={
        "q": TensorSpec(
            description="Each query per head: the latent's 448 values, then 64 RoPE'd values.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "kv": _rows(
            "The first source's rows: the compressed history (ratios 1 and 2), or the SWA rows (ratio 0).",
            "n_rows",
        ),
        "indices": _indices("Rows of kv, each query's back to back.", "n_indices", "n_rows"),
        "indptr": _indptr(
            "Where each query's entries start in indices, then where the last ends.", "n_indices"
        ),
        "attn_sink": TensorSpec(
            description="Per-head logit in each softmax's denominator only.",
            shape=("n_heads",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
            lifetime="weight",
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score; DeepSeek-V4's is 512 ** -0.5.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=HEAD_DIM**-0.5,
        ),
        "extend_kv": TensorSpec(
            description="The extend source's rows: the SWA rows of the step's requests.",
            shape=("n_extend_rows", HEAD_DIM),
            dtype=_BF16,
            present_when="has_extend_kv",
            distribution=_FINITE,
        ),
        "extend_indices": TensorSpec(
            description="Rows of extend_kv, each query's back to back.",
            shape=("n_extend_indices",),
            dtype=_INT32,
            present_when="has_extend_indices",
            distribution=IntRangeDistribution(lo="0", hi="n_extend_rows - 1"),
        ),
        "extend_indptr": TensorSpec(
            description="Where each query's entries start in extend_indices, then where the last ends.",
            shape=("n_offsets",),
            dtype=_INT32,
            present_when="has_extend_indptr",
            distribution=CuSeqlensDistribution(min_seqlen=0, total="n_extend_indices"),
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each head's softmax-weighted sum of the rows it reads, 0 for a query that reads none.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_BF16,
            # bf16 rows weighed by bf16-rounded probabilities, split-K partials merged in float32
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=Dsv4SparsePrefillReference(),
    baseline=Dsv4SparsePrefillBaseline(),
)

CONTRACTS = (DSV4_SPARSE_PREFILL,)
