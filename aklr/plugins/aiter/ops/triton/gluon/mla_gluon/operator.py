# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.gluon.mla_gluon.baseline import MlaPagedDecodeBaseline
from aklr.plugins.aiter.ops.triton.gluon.mla_gluon.initializer import MlaPagedDecodeInitializer
from aklr.plugins.aiter.ops.triton.gluon.mla_gluon.reference import MlaPagedDecodeReference

BF16 = (torch.bfloat16,)
KV = (torch.bfloat16, torch.float8_e4m3fn)
FLOATS = (torch.bfloat16, torch.float16, torch.float32)
INTS = (torch.int32, torch.int64)

LATENT = 512  # values of the latent part of a query and of a KV row
ROPE = 64  # values of their RoPE part

batch = Axis(name="batch", description="requests")
queries = Axis(name="queries", description="queries of a request, its last tokens")
heads = Axis(name="heads", description="query heads")
d_latent = Axis(name="d_latent", description="values of the latent part, and of an output")
d_rope = Axis(name="d_rope", description="values of the RoPE part")
kv_rows = Axis(name="kv_rows", description="rows of the KV cache, a token each")
kv_columns = Axis(name="kv_columns", description="values of a row of kv_c: the latent, then others")
rope_columns = Axis(name="rope_columns", description="values of a row of k_pe")
table_rows = Axis(name="table_rows", description="with use_2d_view the requests or more, else any: 1 if flat")
table_columns = Axis(name="table_columns", description="row numbers in a row of page_table")
n_lengths = Axis(name="n_lengths", description="with use_2d_view the requests or more, else more than them")


class _MlaPagedDecodeDefinition(Definition):
    """Reads a call of one query a request, whose tensors have no axis for it, as one with that axis, and a
    flat page_table as a table of one row. Each is a view; the scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("q_nope", "q_pe", "o"):
            if isinstance(call[name], torch.Tensor) and call[name].dim() == 3:
                call[name] = call[name].unsqueeze(1)
        table = call["page_table"]
        if isinstance(table, torch.Tensor) and table.dim() == 1:
            call["page_table"] = table.unsqueeze(0)
        return call


@aiter_op(
    target="mla_paged_decode",
    op_version=1,
    version=">=0.1.30,<0.1.31",
    path="aiter/ops/triton/gluon/mla_gluon.py",
)
class MlaPagedDecode(Operator):
    """aiter's MLA decode over the KV rows a page table names, a token a page."""

    name = "aiter.mla_paged_decode@1"
    requires = {"aiter": ">=0.1.30,<0.1.31"}
    definition = _MlaPagedDecodeDefinition(
        description=(
            "o = softmax(s) @ latent * kv_scale per query and head, s = (q_nope @ latent.T + q_pe @ rope.T) *"
            " sm_scale * kv_scale, over the KV rows page_table names for the request. latent is the first 512"
            " columns of kv_c, rope 64 columns from kv_pe_offset of k_pe, or of kv_c without it. Query i of n"
            " reads the first length - n + i + 1 rows. Returns lse, the log of the sum of exp(s), or an empty"
            " tensor. A kernel gets the tensors as the caller passed them: q_nope, q_pe and o without the"
            " queries axis where a request has one query, page_table with one axis where it is flat"
        ),
        inputs={
            "q_nope": Tensor(
                shape=(batch, queries, heads, d_latent), dtypes=BF16, description="latent part of the queries"
            ),
            "q_pe": Tensor(
                shape=(batch, queries, heads, d_rope), dtypes=BF16, description="RoPE part of the queries"
            ),
            "kv_c": Tensor(shape=(kv_rows, kv_columns), dtypes=KV, description="the KV cache"),
            "o": Tensor(
                shape=(batch, queries, heads, d_latent),
                dtypes=FLOATS,
                description="the output, written; zeros for a query that reads no row",
                mutable=True,
            ),
            "page_table": Tensor(
                shape=(table_rows, table_columns),
                dtypes=INTS,
                description="row numbers: a row of them a request, or every request's back to back",
            ),
            "seq_info": Tensor(
                shape=(n_lengths,),
                dtypes=INTS,
                description="each request's length, or where each starts in the flat page_table and the end",
            ),
            "sm_scale": Scalar(type=float, description="factor of the scores"),
            "k_pe": Tensor(
                shape=(kv_rows, rope_columns),
                dtypes=KV,
                description="the RoPE part of the KV cache, where it is not in kv_c",
                optional=True,
            ),
            "kv_pe_offset": Scalar(
                type=int, description="first column of the RoPE part", optional=True, default=LATENT
            ),
            "use_2d_view": Scalar(
                type=bool, description="whether page_table has a row a request", optional=True, default=True
            ),
            "kv_scale": Scalar(
                type=float, description="scale of the KV cache's values", optional=True, default=1.0
            ),
            "min_kv_seq_len": Scalar(
                type=int, description="the caller's promise: no request is shorter", optional=True, default=1
            ),
            "return_lse": Scalar(type=bool, description="whether lse is made", optional=True, default=False),
        },
        outputs={
            "lse": Tensor(
                shape=(batch, queries, heads),
                dtypes=(torch.float32,),
                description="log-sum-exp of the scores, -inf for a query that reads no row; without"
                " return_lse, of shape (0,)",
                mutable=True,
            )
        },
    )

    reference = MlaPagedDecodeReference
    baseline = MlaPagedDecodeBaseline
    initializer = MlaPagedDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the sizes of the latent and RoPE parts, that the KV rows hold
        both in one dtype, and that page_table and seq_info have the batch's requests in the layout
        use_2d_view says.
        """
        if not super().supports(call) or call["kv_pe_offset"] is None:
            return False
        latent = call["kv_c"]
        rope = latent if call["k_pe"] is None else call["k_pe"]
        return (
            call["q_nope"].shape[-1] == LATENT
            and call["q_pe"].shape[-1] == ROPE
            and latent.dtype == rope.dtype
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        shape = call["q_nope"].shape[:3] if call["return_lse"] else (0,)
        return {"lse": torch.empty(shape, dtype=torch.float32, device="meta")}
