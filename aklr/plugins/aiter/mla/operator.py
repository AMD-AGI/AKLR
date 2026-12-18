# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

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

n_tokens = Axis(name="n_tokens", description="query tokens, a row each, of a decode step or a prefill")
n_tokens_plus_one = Axis(name="n_tokens_plus_one", description="n_tokens + 1")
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


@aiter_op(target="mla_decode_fwd", op_version=1, version=">=0.1.30")
class MlaDecodeFwd(Operator):
    """aiter's MLA attention of a decode step."""

    name = "aiter.mla_decode_fwd@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "MLA attention of one query token per row over the KV entries listed for it, as vLLM calls it for"
            " sparse attention (GLM-5.3): o[i, h] = softmax(sm_scale * q[i, h] @ kv_i.T) @ kv_i[:, :d_v],"
            " kv_i the entries of row i, fp8 q and KV times their scales. Of the function's other ways"
            " (several queries a row, larger pages, the shuffled KV layout, context parallel, nvfp4, logits"
            " or lse returned) none is taken"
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
                shape=(n_tokens_plus_one,),
                dtypes=INT32,
                description="row i's queries: 0, 1, ..., n_tokens, one each",
            ),
            "kv_indptr": Tensor(
                shape=(n_tokens_plus_one,),
                dtypes=INT32,
                description="row i's page numbers: kv_indices[kv_indptr[i]:kv_indptr[i + 1]], at least one",
            ),
            "kv_indices": Tensor(
                shape=(kv_entries,),
                dtypes=INT32,
                description="page numbers, row after row; past kv_indptr[n_tokens] not read",
            ),
            "kv_last_page_lens": Tensor(
                shape=(n_tokens,),
                dtypes=INT32,
                description="entries in each row's last page: 1, a page being one",
            ),
            "max_seqlen_q": Scalar(type=int, values=(1,), description="the most queries of a row"),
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
            "num_kv_splits": unused_scalar("the parts to compute a row's KV in, for aiter's own kernels"),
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
            "return_lse": fixed_scalar(False, "lse not asked for"),
            "g_kv_indptr": unused_scalar("context parallel: the rows' global KV lengths"),
            "cp_world_size": fixed_scalar(1, "context parallel: off"),
            "cp_rank": fixed_scalar(0, "context parallel: off"),
            "causal": fixed_scalar(
                True, "a query sees the KV up to its own; one query a row sees all of its row's"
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
                description="log of the sum of the scores' exponentials, where return_lse: here None",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = MlaDecodeFwdReference
    baseline = MlaDecodeFwdBaseline
    initializer = MlaDecodeFwdInitializer
