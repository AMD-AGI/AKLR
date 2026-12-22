# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.topk.baseline import TopKPerRowDecodeBaseline
from aklr.plugins.aiter.ops.topk.initializer import TopKPerRowDecodeInitializer
from aklr.plugins.aiter.ops.topk.reference import TopKPerRowDecodeReference

batch = Axis(name="batch", description="sequence length entries")
logit_rows = Axis(name="logit_rows", description="physical score rows")
width = Axis(name="width", description="scores per physical row")
rows = Axis(name="rows", description="rows in the output buffers")
topk = Axis(name="topk", description="physical width of the output buffers")
packed_rows = Axis(name="packed_rows", description="row starts in a packed buffer")


class _TopKDefinition(Definition):
    """Give flat packed logits a two-dimensional view without changing the call's scalars."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        logits = call["logits"]
        if call["row_starts"] is not None and isinstance(logits, torch.Tensor) and logits.ndim == 1:
            # AKLR requires a fixed rank, so view the flat packed buffer as one row of 2D logits.
            call["logits"] = logits.unsqueeze(0)
        return call


@aiter_op(target="top_k_per_row_decode", op_version=1, version=">=0.1.30,<0.1.31", path="aiter/ops/topk.py")
class TopKPerRowDecode(Operator):
    """Select row-relative positions within each decode query's causal context."""

    name = "aiter.top_k_per_row_decode@1"
    requires = {"aiter": ">=0.1.30,<0.1.31"}
    definition = _TopKDefinition(
        description="Write top-k indices and optional scores per row, padding short rows with -1 and -inf.",
        inputs={
            "logits": Tensor(
                shape=(logit_rows, width), dtypes=(torch.float32,), description="candidate scores"
            ),
            "next_n": Scalar(type=int, description="consecutive queries per sequence"),
            "seqLens": Tensor(shape=(batch,), dtypes=(torch.int32,), description="lengths including queries"),
            "indices": Tensor(
                shape=(rows, topk), dtypes=(torch.int32,), description="selected column indices", mutable=True
            ),
            "numRows": Scalar(type=int, description="number of query rows to process"),
            "stride0": Scalar(type=int, description="row stride of unpacked logits"),
            "stride1": Scalar(type=int, description="column stride of unpacked logits"),
            "k": Scalar(type=int, description="positions per row", optional=True, default=2048),
            "stable": Scalar(
                type=bool,
                description="break ties by smaller index and emit in index order",
                optional=True,
                default=False,
            ),
            "values": Tensor(
                shape=(rows, topk),
                dtypes=(torch.float32,),
                description="scores paired with indices",
                optional=True,
                mutable=True,
            ),
            "row_starts": Tensor(
                shape=(packed_rows,), dtypes=(torch.int32,), description="packed row offsets", optional=True
            ),
            "plane_width": Scalar(type=int, description="unpacked width of packed rows", optional=True),
        },
        outputs={},
    )
    reference = TopKPerRowDecodeReference
    baseline = TopKPerRowDecodeBaseline
    initializer = TopKPerRowDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        count, queries, k = call["numRows"], call["next_n"], call["k"]
        logits, starts = call["logits"], call["row_starts"]
        if starts is None and count <= 0:
            return True
        if queries <= 0 or count > call["seqLens"].numel() * queries:
            return False
        if k is None or k <= 0 or call["indices"].numel() < count * k:
            return False
        if starts is None:
            return count <= logits.shape[0]
        return starts.numel() == count and call["plane_width"] is not None and logits.is_contiguous()
