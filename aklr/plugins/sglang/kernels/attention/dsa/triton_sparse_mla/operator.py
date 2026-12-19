# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.attention.dsa.triton_sparse_mla.baseline import SparseMlaFwdBaseline
from aklr.plugins.sglang.kernels.attention.dsa.triton_sparse_mla.initializer import SparseMlaFwdInitializer
from aklr.plugins.sglang.kernels.attention.dsa.triton_sparse_mla.reference import SparseMlaFwdReference

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)  # gfx950's fp8, and gfx942's

rows = Axis(
    name="rows", description="query tokens, a row each, of a step verifying MTP's tokens or a prefill"
)
heads = Axis(name="heads", description="query heads")
d_v = Axis(name="d_v", description="values of a latent: a query's and a KV entry's first part, and an output")
d_rope = Axis(name="d_rope", description="values of a RoPE part: a query's and a KV entry's second part")
d_qk = Axis(name="d_qk", description="values of a KV entry: d_v + d_rope")
pages = Axis(name="pages", description="entries of the KV cache, every request's")
topk = Axis(name="topk", description="room in a row's list of entries")
one = Axis(name="one", description="1, where the function's tensors have an axis of it")


@sgl_kernel(
    target="sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    version="==1.0.0",
)
class SparseMlaFwd(Operator):
    """sglang's sparse MLA attention, triton_sparse_mla_fwd."""

    name = "sglang.triton_sparse_mla_fwd@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "MLA attention of one query token per row over the KV entries listed for it, sglang's sparse"
            " attention (GLM-5.3) with its triton backend, in prefill and where MTP's tokens are verified:"
            " out[0, i, h] = softmax(sm_scale * q[i, h] @ kv_i.T) @ kv_i[:, :d_v], q the latent then the RoPE"
            " part and kv_i the entries of row i, fp8 values as they are, with no scale. Of the function's"
            " other ways (bf16 queries, which its kernel rounds to fp8; KV entries of bf16, or of fp8 with"
            " scales, 656 bytes each; topk_length given; lse returned) none is taken"
        ),
        inputs={
            "q_nope": Tensor(
                shape=(rows, heads, d_v), dtypes=FP8, description="the queries' latents, a row a token"
            ),
            "q_rope": Tensor(
                shape=(rows, heads, d_rope),
                dtypes=FP8,
                description="their RoPE parts",
            ),
            "kv": Tensor(
                shape=(pages, one, d_qk),
                dtypes=FP8,
                description="the KV cache: all of it, whatever the call reads",
            ),
            "indices": Tensor(
                shape=(rows, one, topk),
                dtypes=(torch.int32,),
                description="row i's entries of kv: first those it lists, then -1",
            ),
            "sm_scale": Scalar(type=float, description="the scores' factor before the softmax"),
            "d_v": Scalar(type=int, description="q_nope's last axis", optional=True, default=512),
            "topk_length": Tensor(
                shape=(rows,),
                dtypes=(torch.int32,),
                description="how many each row lists, for the caller that knows: taken only left out",
                optional=True,
            ),
            "max_topk_length": Scalar(
                type=int,
                description="no row lists more, where the caller knows: a hint, the result is the same",
                optional=True,
                default=None,
            ),
            "return_lse": Scalar(
                type=bool, values=(False,), description="lse not asked for", optional=True, default=False
            ),
            "bf16_dot": Scalar(
                type=bool,
                values=(False,),
                description="a way of sglang's kernel for bf16 queries",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(one, rows, heads, d_v),
                dtypes=(torch.bfloat16,),
                description="the output",
                mutable=True,
            ),
        },
    )

    reference = SparseMlaFwdReference
    baseline = SparseMlaFwdBaseline
    initializer = SparseMlaFwdInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the axis of 1, a KV entry a latent and a RoPE part and no
        more, d_v the latent's, one fp8 for all three, and topk_length left out.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["one"] == 1
            and sizes["d_qk"] == sizes["d_v"] + sizes["d_rope"]
            and call["d_v"] == sizes["d_v"]
            and call["q_nope"].dtype == call["q_rope"].dtype == call["kv"].dtype
            and call["topk_length"] is None
        )
