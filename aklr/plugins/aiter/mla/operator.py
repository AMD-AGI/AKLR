# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.mla.baseline import MlaDecodeFwdBaseline
from aklr.plugins.aiter.mla.initializer import MlaDecodeFwdInitializer
from aklr.plugins.aiter.mla.reference import MlaDecodeFwdReference

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)  # gfx950's fp8, and gfx942's: aiter takes an arch's own
BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
INT32 = (torch.int32,)

n_tokens = Axis(name="n_tokens", description="query tokens, a row each, a request's back to back")
requests = Axis(name="requests", description="requests: n_tokens where each has one query, as sparse calls")
requests_plus_one = Axis(name="requests_plus_one", description="requests + 1")
heads = Axis(name="heads", description="query heads")
d_qk = Axis(name="d_qk", description="values of a query or a KV entry: the latent, then the RoPE part")
d_v = Axis(name="d_v", description="values of an output: the latent, the first d_v of d_qk")
pages = Axis(name="pages", description="pages of the KV cache, every request's")
page_tokens = Axis(name="page_tokens", description="KV entries a page holds: page_size")
kv_heads = Axis(name="kv_heads", description="KV heads: nhead_kv")
kv_entries = Axis(name="kv_entries", description="room for page numbers, at least the sum over the rows")
splits = Axis(name="splits", description="parts a row's KV is computed in")

# aiter's schedule, sized by get_mla_metadata_info_v1 for the most rows the engine batches
work_meta = Axis(name="work_meta", description="values of work_meta_data")
work_groups = Axis(name="work_groups", description="entries of work_indptr")
works = Axis(name="works", description="rows of work_info_set")
work_fields = Axis(name="work_fields", description="values of a row of work_info_set")
reduce_groups = Axis(name="reduce_groups", description="entries of reduce_indptr")
reduce_rows = Axis(name="reduce_rows", description="rows of reduce_final_map")
reduce_fields = Axis(name="reduce_fields", description="values of a row of reduce_final_map")
partials = Axis(name="partials", description="entries of reduce_partial_map")

SCHEDULE = "aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its own may ignore it: "


def fixed_scalar(value: object, description: str) -> Scalar:
    """A switch of the function taken at one value: at another the function computes otherwise, or by
    another kernel, which this operator has no reference for.
    """
    return Scalar(type=type(value), values=(value,), description=description, optional=True, default=value)


def unused_scalar(description: str) -> Scalar:
    """A parameter of the function taken only left out, None: what it is for, this operator does not do."""
    return Scalar(type=type(None), values=(None,), description=description, optional=True, default=None)


@aiter_op(target="mla_decode_fwd", op_version=1, version=">=0.1.30", path="aiter/mla.py")
class MlaDecodeFwd(Operator):
    """aiter's MLA attention of a decode step."""

    name = "aiter.mla_decode_fwd@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "MLA attention of each query token over the KV entries its request lists, causal: o[t, h] ="
            " softmax(sm_scale * q[t, h] @ kv_t.T) @ kv_t[:, :d_v], fp8 q and KV times their scales, and lse"
            " the log of the softmax's sum where return_lse. Request b has G tokens and n queries, the last"
            " n of them; its i-th query sits at G - n + i and kv_t is the request's entries at no later"
            " place. Without context parallel G is the entries listed and entry j sits at j; with it, the"
            " entries are this rank's round-robin share of the request's, entry j at j * cp_world_size +"
            " cp_rank, and G is from g_kv_indptr. One query a request sees all of its entries: sparse"
            " attention (GLM-5.3) and plain decode; several are the verify of draft tokens under context"
            " parallel. Of the function's other ways (larger pages, the shuffled KV layout, nvfp4, logits"
            " returned) none is taken"
        ),
        inputs={
            "q": Tensor(shape=(n_tokens, heads, d_qk), dtypes=FP8, description="queries, a row a token"),
            "kv_buffer": Tensor(
                shape=(pages, page_tokens, kv_heads, d_qk),
                dtypes=FP8,
                description="the KV cache: all of it, whatever the call reads",
            ),
            "o": Tensor(
                shape=(n_tokens, heads, d_v), dtypes=BF16, description="the output, written", mutable=True
            ),
            "qo_indptr": Tensor(
                shape=(requests_plus_one,),
                dtypes=INT32,
                description="request b's queries: rows qo_indptr[b]:qo_indptr[b + 1] of q, at least one",
            ),
            "kv_indptr": Tensor(
                shape=(requests_plus_one,),
                dtypes=INT32,
                description="request b's page numbers: kv_indices[kv_indptr[b]:kv_indptr[b + 1]]",
            ),
            "kv_indices": Tensor(
                shape=(kv_entries,),
                dtypes=INT32,
                description="page numbers, request after request; past kv_indptr[requests] not read",
            ),
            "kv_last_page_lens": Tensor(
                shape=(requests,),
                dtypes=INT32,
                description="entries in each request's last page: 1, a page being one",
            ),
            "max_seqlen_q": Scalar(type=int, description="the most queries of a request"),
            # with pages of 64, aiter's kernel for these calls (fp8, 16 heads, gfx950, 0.1.30) reads each
            # page's first entry and no more
            "page_size": fixed_scalar(1, "KV entries a page holds"),
            "nhead_kv": fixed_scalar(1, "KV heads"),
            "sm_scale": Scalar(
                type=float,
                description="the scores' factor before the softmax; None is d_qk ** -0.5",
                optional=True,
                default=None,
            ),
            "logit_cap": fixed_scalar(0.0, "no cap on the scores"),
            "num_kv_splits": Scalar(
                type=int,
                description=SCHEDULE + "the most parts a request's KV is computed in",
                optional=True,
                default=None,
            ),
            "num_kv_splits_indptr": unused_scalar("with num_kv_splits"),
            "work_meta_data": Tensor(
                shape=(work_meta,), dtypes=(torch.uint64,), description=SCHEDULE + "its header", optional=True
            ),
            "work_indptr": Tensor(
                shape=(work_groups,), dtypes=INT32, description=SCHEDULE + "its works by group", optional=True
            ),
            "work_info_set": Tensor(
                shape=(works, work_fields), dtypes=INT32, description=SCHEDULE + "its works", optional=True
            ),
            "reduce_indptr": Tensor(
                shape=(reduce_groups,), dtypes=INT32, description=SCHEDULE + "the parts by row", optional=True
            ),
            "reduce_final_map": Tensor(
                shape=(reduce_rows, reduce_fields),
                dtypes=INT32,
                description=SCHEDULE + "where a row's parts are merged to",
                optional=True,
            ),
            "reduce_partial_map": Tensor(
                shape=(partials,), dtypes=INT32, description=SCHEDULE + "the parts to merge", optional=True
            ),
            "q_scale": Tensor(shape=(), dtypes=FP32, description="q's scale: q is q * q_scale"),
            "kv_scale": Tensor(shape=(), dtypes=FP32, description="kv_buffer's scale"),
            "intra_batch_mode": fixed_scalar(False, "a mode of aiter's schedule"),
            "return_logits": fixed_scalar(False, "logits not asked for"),
            "return_lse": Scalar(
                type=bool,
                values=(False, True),
                description="whether lse is returned",
                optional=True,
                default=False,
            ),
            "g_kv_indptr": Tensor(
                shape=(requests_plus_one,),
                dtypes=INT32,
                description="context parallel: request b's tokens on every rank, its queries' included, are"
                " g_kv_indptr[b + 1] - g_kv_indptr[b]; None without it",
                optional=True,
            ),
            "cp_world_size": Scalar(
                type=int,
                values=(1, 2, 4, 8),
                description="context parallel: the ranks the KV is dealt round robin to; 1 is off",
                optional=True,
                default=1,
            ),
            "cp_rank": Scalar(
                type=int,
                values=tuple(range(8)),
                description="context parallel: this rank",
                optional=True,
                default=0,
            ),
            "causal": fixed_scalar(
                True, "a query sees the KV up to its own; one query a request sees all of its request's"
            ),
            "kv_layout": fixed_scalar(
                "token_major", "the KV entries' byte layout: an entry's values in order"
            ),
            "seq_lens": unused_scalar("with the kv_shuffled layout"),
            "page_table": unused_scalar("with the kv_shuffled layout"),
            "kv_csr_layout": fixed_scalar("page", "kv_indices holds page numbers"),
            "fast_mode": fixed_scalar(True, "a mode of aiter's schedule"),
            "q_aux": unused_scalar("nvfp4"),
            "kv_aux": unused_scalar("nvfp4"),
            "nvfp4_params": unused_scalar("nvfp4"),
            "nvfp4_lse": unused_scalar("nvfp4"),
        },
        outputs={
            "logits": Tensor(
                shape=(n_tokens, splits, heads, d_v),
                dtypes=FP32,
                description="each part's output before the merge, where return_logits: here None",
                optional=True,
                mutable=True,
            ),
            "lse": Tensor(
                shape=(n_tokens, heads),
                dtypes=FP32,
                description="log of the sum of the scores' exponentials, where return_lse; else None",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = MlaDecodeFwdReference
    baseline = MlaDecodeFwdBaseline
    initializer = MlaDecodeFwdInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: g_kv_indptr is given with context parallel and only with
        it, and cp_rank is one of its ranks.
        """
        if not super().supports(call) or call["cp_world_size"] is None or call["cp_rank"] is None:
            return False
        ranks = call["cp_world_size"]
        return call["cp_rank"] < ranks and (call["g_kv_indptr"] is None) == (ranks == 1)
