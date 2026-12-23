# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.mla_sparse_prefill.baseline import (
    MlaSparsePrefillBaseline,
    MlaSparsePrefillV4Baseline,
)
from aklr.plugins.aiter.ops.mla_sparse_prefill.initializer import MlaSparsePrefillInitializer
from aklr.plugins.aiter.ops.mla_sparse_prefill.reference import (
    MlaSparsePrefillReference,
    MlaSparsePrefillV4Reference,
)

n_tokens = Axis(name="n_tokens", description="query tokens")
n_heads = Axis(name="n_heads", description="query heads")
head_dim = Axis(name="head_dim", description="values per head or bytes per packed NoPE row")
rope_dim = Axis(name="rope_dim", description="RoPE components")
prefix_rows = Axis(name="prefix_rows", description="prefix KV rows")
extend_rows = Axis(name="extend_rows", description="extend KV rows")
prefix_nnz = Axis(name="prefix_nnz", description="prefix CSR entries")
extend_nnz = Axis(name="extend_nnz", description="extend CSR entries")
n_offsets = Axis(name="n_offsets", description="one CSR offset per token and a final end offset")

_FP8 = (torch.float8_e4m3fn,)
_BF16 = (torch.bfloat16,)
_INT32 = (torch.int32,)
_OUTPUT = (n_tokens, n_heads, head_dim)
_MAX_SPLITS = 32


@aiter_op(
    target="mla_sparse_prefill",
    op_version=2,
    version=">=0.1.30",
    path="aiter/ops/mla_sparse_prefill.py",
)
class MlaSparsePrefill(Operator):
    """BF16 sparse MLA prefill over prefix and extend KV pools, returning a new tensor."""

    name = "aiter.mla_sparse_prefill@2"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description="Attend to the prefix and extend CSR rows, including any sink only in normalization.",
        inputs={
            "q": Tensor(shape=_OUTPUT, dtypes=_BF16, description="queries"),
            "unified_kv": Tensor(shape=(prefix_rows, head_dim), dtypes=_BF16, description="prefix KV pool"),
            "kv_indices_prefix": Tensor(shape=(prefix_nnz,), dtypes=_INT32, description="prefix row indices"),
            "kv_indptr_prefix": Tensor(shape=(n_offsets,), dtypes=_INT32, description="prefix row offsets"),
            "kv": Tensor(shape=(extend_rows, head_dim), dtypes=_BF16, description="extend KV pool"),
            "kv_indices_extend": Tensor(shape=(extend_nnz,), dtypes=_INT32, description="extend row indices"),
            "kv_indptr_extend": Tensor(shape=(n_offsets,), dtypes=_INT32, description="extend row offsets"),
            "attn_sink": Tensor(
                shape=(n_heads,), dtypes=(torch.float32,), description="softmax sink logits", optional=True
            ),
            # aiter requires it, but no required input may follow an optional one: supports rejects None
            "softmax_scale": Scalar(type=float, description="scale of the query-key scores", optional=True),
            "num_kv_splits": Scalar(type=int, description="parts per KV sequence", optional=True),
        },
        outputs={"out": Tensor(shape=_OUTPUT, dtypes=_BF16, description="attention result", mutable=True)},
    )
    reference = MlaSparsePrefillReference
    baseline = MlaSparsePrefillBaseline
    initializer = MlaSparsePrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        tokens, _, width = call["q"].shape
        splits = call["num_kv_splits"]
        return (
            width == 512
            and call["softmax_scale"] is not None
            and call["kv_indptr_prefix"].numel() == tokens + 1
            and (splits is None or 1 <= splits <= _MAX_SPLITS)
        )


@aiter_op(
    target="mla_sparse_prefill_v4",
    op_version=1,
    version=">=0.1.30,<0.1.32",
    path="aiter/ops/mla_sparse_prefill.py",
)
class MlaSparsePrefillV4(Operator):
    """Sparse MLA prefill with MXFP8 NoPE, BF16 RoPE and an optional sink per head."""

    name = "aiter.mla_sparse_prefill_v4@1"
    requires = {"aiter": ">=0.1.30,<0.1.32"}
    definition = Definition(
        description="Attend to the prefix and extend CSR rows, including any sink only in normalization.",
        inputs={
            "q_nope": Tensor(shape=_OUTPUT, dtypes=_FP8, description="packed NoPE queries"),
            "q_rope": Tensor(shape=(n_tokens, n_heads, rope_dim), dtypes=_BF16, description="RoPE queries"),
            "unified_kv_nope": Tensor(
                shape=(prefix_rows, head_dim), dtypes=_FP8, description="packed NoPE prefix pool"
            ),
            "unified_kv_rope": Tensor(shape=(prefix_rows, rope_dim), dtypes=_BF16, description="RoPE prefix"),
            "kv_indices_prefix": Tensor(shape=(prefix_nnz,), dtypes=_INT32, description="prefix row indices"),
            "kv_indptr_prefix": Tensor(shape=(n_offsets,), dtypes=_INT32, description="prefix row offsets"),
            "kv_nope": Tensor(
                shape=(extend_rows, head_dim), dtypes=_FP8, description="packed NoPE extend pool"
            ),
            "kv_rope": Tensor(shape=(extend_rows, rope_dim), dtypes=_BF16, description="RoPE extend pool"),
            "kv_indices_extend": Tensor(shape=(extend_nnz,), dtypes=_INT32, description="extend row indices"),
            "kv_indptr_extend": Tensor(shape=(n_offsets,), dtypes=_INT32, description="extend row offsets"),
            "attn_sink": Tensor(
                shape=(n_heads,), dtypes=(torch.float32,), description="softmax sink logits", optional=True
            ),
            "softmax_scale": Scalar(type=float, description="scale of the query-key scores"),
            "out": Tensor(
                shape=_OUTPUT, dtypes=_BF16, description="caller-provided output", optional=True, mutable=True
            ),
            "num_kv_splits": Scalar(type=int, description="parts per KV sequence", optional=True),
        },
        outputs={"out": Tensor(shape=_OUTPUT, dtypes=_BF16, description="attention result", mutable=True)},
    )
    reference = MlaSparsePrefillV4Reference
    baseline = MlaSparsePrefillV4Baseline
    initializer = MlaSparsePrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        tokens, _, width = call["q_nope"].shape
        splits = call["num_kv_splits"]
        return (
            width == 512
            and call["q_rope"].shape[-1] == 64
            and call["kv_indptr_prefix"].numel() == tokens + 1
            and (splits is None or 1 <= splits <= _MAX_SPLITS)
        )
