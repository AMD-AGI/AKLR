# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.mla_sparse_prefill.baseline import MlaSparsePrefillV4Baseline
from aklr.plugins.aiter.ops.mla_sparse_prefill.initializer import MlaSparsePrefillV4Initializer
from aklr.plugins.aiter.ops.mla_sparse_prefill.reference import MlaSparsePrefillV4Reference

n_tokens = Axis(name="n_tokens", description="query tokens")
n_heads = Axis(name="n_heads", description="query heads")
head_dim = Axis(name="head_dim", description="bytes per NoPE row and values per output head")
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
_POOLS = ("unified_kv_nope", "unified_kv_rope", "kv_nope", "kv_rope")
_LISTS = ("kv_indices_prefix", "kv_indptr_prefix", "kv_indices_extend", "kv_indptr_extend")
_MAX_SPLITS = 32
_MIN_SCALE = torch.finfo(torch.float32).tiny
_MAX_SCALE = 8.0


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
            "softmax_scale": Scalar(type=float, description="scale of the combined query-key scores"),
            "out": Tensor(
                shape=_OUTPUT, dtypes=_BF16, description="caller-provided output", optional=True, mutable=True
            ),
            "num_kv_splits": Scalar(type=int, description="parts per KV sequence", optional=True),
        },
        outputs={"out": Tensor(shape=_OUTPUT, dtypes=_BF16, description="attention result", mutable=True)},
    )
    reference = MlaSparsePrefillV4Reference
    baseline = MlaSparsePrefillV4Baseline
    initializer = MlaSparsePrefillV4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """aiter's own checks, and where its kernels compute something else: heads for any token; no sink with
        32 heads or fewer only when split, as the unsplit kernel for those heads gets it wrong; and a scale
        that is a normal FP32 number up to _MAX_SCALE, beyond which the probabilities it rounds to BF16 for
        the value product leave the tolerance as the softmax sharpens.
        """
        if not super().supports(call):
            return False
        q = call["q_nope"]
        tokens, heads, width = q.shape
        sink, out, splits = call["attn_sink"], call["out"], call["num_kv_splits"]
        pools = [call[name] for name in _POOLS]
        return (
            (tokens == 0 or heads >= 1)
            and width == 512
            and call["q_rope"].shape[-1] == 64
            and call["kv_indptr_prefix"].numel() == tokens + 1
            and _MIN_SCALE <= call["softmax_scale"] <= _MAX_SCALE
            and (splits is None or 1 <= splits <= _MAX_SPLITS)
            and (splits is None or splits == 1 or tokens * splits * heads * 512 * 4 <= 2**31 - 1)
            and (tokens == 0 or sink is not None or heads > 32 or (splits is not None and splits > 1))
            and all(t.device == q.device for t in call.values() if isinstance(t, torch.Tensor))
            and q.stride()[1:] == (512, 1)
            and call["q_rope"].stride()[1:] == (64, 1)
            and all(t.stride(1) == 1 for t in pools)
            and (out is None or out.stride(2) == 1)
            and all(call[name].is_contiguous() for name in _LISTS)
            and (sink is None or sink.is_contiguous())
            and (
                tokens == 0
                or (pools[0].stride(0) == pools[2].stride(0) and pools[1].stride(0) == pools[3].stride(0))
            )
        )
