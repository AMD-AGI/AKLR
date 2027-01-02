# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.mla.baseline import (
    MlaDecodeFwdBaseline,
    MlaDecodeFwdV4NmBaseline,
    MlaDecodeFwdV4NmPsBaseline,
)
from aklr.plugins.aiter.mla.initializer import (
    MlaDecodeFwdInitializer,
    MlaDecodeFwdV4NmInitializer,
    MlaDecodeFwdV4NmPsInitializer,
)
from aklr.plugins.aiter.mla.reference import (
    MlaDecodeFwdReference,
    MlaDecodeFwdV4NmPsReference,
    MlaDecodeFwdV4NmReference,
)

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

# the v4 nm layout: a query or a KV entry is a row of fp8 with its scales and a row of its RoPE part
d_packed = Axis(name="d_packed", description="bytes of a packed row: 448 values, 14 of scales, padding")
d_out = Axis(name="d_out", description="values of an output, 512: 448, then the 64 of the RoPE part")
d_rope = Axis(name="d_rope", description="values of the RoPE part: 64")
output_rows = Axis(name="output_rows", description="rows of the output, at least the queries")
kv_offsets = Axis(name="kv_offsets", description="entries of kv_indptr, at least the requests + 1")
split_offsets = Axis(name="split_offsets", description="entries of split_indptr")
last_pages = Axis(name="last_pages", description="entries of kv_last_page_lens")
scratch_values = Axis(name="scratch_values", description="values of the scratch of the outputs, 0 with gaps")
scratch_lse = Axis(name="scratch_lse", description="values of the scratch of their lse, 0 with gaps")
d_lse = Axis(name="d_lse", description="values of a part's lse: 1")

PACKED = 512
ROPE = 64
PS_HEADS = 128
PS_MAX_ROWS = 32768


def fixed_scalar(value: object, description: str) -> Scalar:
    """A switch of the function taken at one value: at another the function computes otherwise, or by
    another kernel, which this operator has no reference for.
    """
    return Scalar(type=type(value), values=(value,), description=description, optional=True, default=value)


def unused_scalar(description: str) -> Scalar:
    """A parameter of the function taken only left out, None: what it is for, this operator does not do."""
    return Scalar(type=type(None), values=(None,), description=description, optional=True, default=None)


def _is_dense(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.is_contiguous()


def _flat(tensor: Any) -> Any:
    """A view with one axis, or the tensor as it is where it has gaps."""
    return tensor.view(-1) if _is_dense(tensor) else tensor


def _flat_scratch(tensor: Any) -> Any:
    """As _flat, but one with gaps reads as of no values: a kernel has no room to count on there."""
    if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
        return tensor.new_empty(0)
    return _flat(tensor)


def _flatten_leading_axes(tensor: Any) -> Any:
    """A view of the rows, the axes before the last as one, or the tensor as it is where it has gaps."""
    return tensor.flatten(0, -2) if _is_dense(tensor) and tensor.dim() > 1 else tensor


def _match_leading_axes(packed: Any, tensor: Any, *last: int) -> Any:
    """A view of the tensor that belongs to packed's rows: packed's axes before its last, then last. The
    tensor as it is where it has gaps or another number of values.
    """
    if not isinstance(packed, torch.Tensor) or not _is_dense(tensor):
        return tensor
    shape = (*packed.shape[:-1], *last)
    return tensor.view(shape) if tensor.numel() == math.prod(shape) else tensor


class _MlaDecodeDefinition(Definition):
    """Reads a scale passed with one axis of one value, as sglang passes its own, as one without axes."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("q_scale", "kv_scale"):
            if isinstance(call[name], torch.Tensor) and call[name].shape == (1,):
                call[name] = call[name].view(())
        return call


@aiter_op(target="mla_decode_fwd", op_version=1, version=">=0.1.30", path="aiter/mla.py")
class MlaDecodeFwd(Operator):
    """aiter's MLA attention of a decode step."""

    name = "aiter.mla_decode_fwd@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _MlaDecodeDefinition(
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
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: the most parts a request's KV is computed in",
                optional=True,
                default=None,
            ),
            "num_kv_splits_indptr": unused_scalar("with num_kv_splits"),
            "work_meta_data": Tensor(
                shape=(work_meta,),
                dtypes=(torch.uint64,),
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: its header",
                optional=True,
            ),
            "work_indptr": Tensor(
                shape=(work_groups,),
                dtypes=INT32,
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: its works by group",
                optional=True,
            ),
            "work_info_set": Tensor(
                shape=(works, work_fields),
                dtypes=INT32,
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: its works",
                optional=True,
            ),
            "reduce_indptr": Tensor(
                shape=(reduce_groups,),
                dtypes=INT32,
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: the parts by row",
                optional=True,
            ),
            "reduce_final_map": Tensor(
                shape=(reduce_rows, reduce_fields),
                dtypes=INT32,
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: where a row's parts are merged to",
                optional=True,
            ),
            "reduce_partial_map": Tensor(
                shape=(partials,),
                dtypes=INT32,
                description="aiter's schedule of this call, made by get_mla_metadata_v1; a kernel with its"
                " own may ignore it: the parts to merge",
                optional=True,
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


class _V4NmDefinition(Definition):
    """aiter goes by a tensor's last axis or by how many values it has, not by all of its axes. So one passed
    with other axes than its input is defined with reads as one with these. A kernel gets it as passed.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("sink", "kv_indptr", "kv_page_indices", "split_indptr", "kv_last_page_lens"):
            call[name] = _flat(call[name])
        for name in ("logits", "attn_lse"):
            call[name] = _flat_scratch(call[name])
        call["qrope"] = _match_leading_axes(call["q"], call["qrope"], ROPE)
        call["kvrope"] = _match_leading_axes(call["kv_buffer"], call["kvrope"], ROPE)
        return call


class _V4NmPsDefinition(Definition):
    """As _V4NmDefinition. An lse without return_lse reads as none: aiter drops it unread."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("sink", "kv_indptr", "kv_page_indices"):
            call[name] = _flat(call[name])
        for name in ("kv_packed", "kv_rope"):
            call[name] = _flatten_leading_axes(call[name])
        call["q_rope"] = _match_leading_axes(call["q_packed"], call["q_rope"], ROPE)
        call["lse"] = _match_leading_axes(call["q_packed"], call["lse"]) if call["return_lse"] else None
        return call


@aiter_op(target="mla_decode_fwd_v4_nm", op_version=1, version=">=0.1.30,<0.1.32", path="aiter/mla.py")
class MlaDecodeFwdV4Nm(Operator):
    """aiter's MLA attention of a decode step with an attention sink, over packed fp8 KV."""

    name = "aiter.mla_decode_fwd_v4_nm@1"
    requires = {"aiter": ">=0.1.30,<0.1.32"}
    definition = _V4NmDefinition(
        description=(
            "output[t, h] = the sum over the entries of t's request of p * entry, p being the softmax of q[t,"
            " h] @ entry / sqrt(512) with sink[h] as one more score, whose p is of no entry. A query sees"
            " every entry of its request. What the rows of a request of no entry hold is not defined."
            " A row of the packed fp8 is 448 values, then the e8m0 scale of each 64 of them, twice over; the"
            " 64 bf16 of the RoPE part, kept apart, come after them, 512 values in all, and a KV entry is"
            " its own value. Returns output[:, None], the output as of one part, which a caller may read in"
            " its place, and None. aiter where it splits the KV returns its scratch of the parts instead. A"
            " kernel gets the tensors with the axes and the gaps the caller passed them with: output may"
            " have gaps"
        ),
        inputs={
            "q": Tensor(shape=(n_tokens, heads, d_packed), dtypes=FP8, description="queries, packed"),
            "qrope": Tensor(shape=(n_tokens, heads, d_rope), dtypes=BF16, description="their RoPE part"),
            "kv_buffer": Tensor(
                shape=(pages, page_tokens, kv_heads, d_packed),
                dtypes=FP8,
                description="the KV cache, packed: all of it, whatever the call reads. An entry is a row,"
                " counted through the pages whatever they hold",
            ),
            "kvrope": Tensor(
                shape=(pages, page_tokens, kv_heads, d_rope), dtypes=BF16, description="its RoPE part"
            ),
            "output": Tensor(
                shape=(output_rows, heads, d_out),
                dtypes=BF16,
                description="the output, written: row t for row t of q, and no row that qo_indptr leaves out",
                mutable=True,
            ),
            "qo_indptr": Tensor(
                shape=(requests_plus_one,),
                dtypes=INT32,
                description="request b's queries: rows qo_indptr[b]:qo_indptr[b + 1] of q; it may have more",
            ),
            "kv_indptr": Tensor(
                shape=(kv_offsets,),
                dtypes=INT32,
                description="request b's entries: kv_page_indices[kv_indptr[b]:kv_indptr[b + 1]]",
            ),
            "kv_page_indices": Tensor(
                shape=(kv_entries,), dtypes=INT32, description="rows of the KV cache, request after request"
            ),
            "max_seqlen_q": Scalar(type=int, description="the most queries of a request"),
            "sink": Tensor(shape=(heads,), dtypes=FP32, description="score of each head's sink"),
            "split_indptr": Tensor(
                shape=(split_offsets,),
                dtypes=INT32,
                description="for aiter's kernel: the parts of each request's KV; it does not set the result",
                optional=True,
            ),
            "sm_scale": Scalar(
                type=float, description="not read: the scores' factor is 1 / sqrt(512)", optional=True
            ),
            "out_16_nosplit": Scalar(type=int, description="not read", optional=True, default=0),
            "num_kv_splits": Scalar(
                type=int,
                description="for aiter's kernel: the most parts of a request's KV; it does not set the"
                " result",
                optional=True,
            ),
            "logits": Tensor(
                shape=(scratch_values,),
                dtypes=(*FP32, *BF16),
                description="scratch of aiter's kernel",
                optional=True,
                mutable=True,
            ),
            "attn_lse": Tensor(
                shape=(scratch_lse,),
                dtypes=FP32,
                description="scratch of aiter's kernel",
                optional=True,
                mutable=True,
            ),
            "kv_last_page_lens": Tensor(
                shape=(last_pages,),
                dtypes=INT32,
                description="not read: kv_indptr counts entries",
                optional=True,
            ),
        },
        outputs={
            "partial_output": Tensor(
                shape=(output_rows, splits, heads, d_out),
                dtypes=(*BF16, *FP32),
                description="of one part, the output again; of more, scratch",
                mutable=True,
            ),
            "partial_lse": Tensor(
                shape=(output_rows, splits, heads, d_lse),
                dtypes=FP32,
                description="scratch: the lse of each part",
                optional=True,
                mutable=True,
            ),
        },
    )
    reference = MlaDecodeFwdV4NmReference
    baseline = MlaDecodeFwdV4NmBaseline
    initializer = MlaDecodeFwdV4NmInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the queries and the KV are of the packed layout, without gaps,
        the KV of one head.
        """
        if not super().supports(call):
            return False
        packed = ("q", "qrope", "kv_buffer", "kvrope", "sink")
        return (
            (call["q"].shape[2], call["qrope"].shape[2]) == (PACKED, ROPE)
            and call["kv_buffer"].shape[2] == 1
            and all(call[name].is_contiguous() for name in packed)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The output as of one part, without the scratch."""
        rows, n_heads, columns = call["output"].shape
        return {"partial_output": torch.empty(rows, 1, n_heads, columns, dtype=torch.bfloat16, device="meta")}


@aiter_op(target="mla_decode_fwd_v4_nm_ps", op_version=1, version=">=0.1.30,<0.1.32", path="aiter/mla.py")
class MlaDecodeFwdV4NmPs(Operator):
    """aiter's MLA attention of a decode step with an attention sink, over packed fp8 KV, in one launch."""

    name = "aiter.mla_decode_fwd_v4_nm_ps@1"
    requires = {"aiter": ">=0.1.30,<0.1.32"}
    definition = _V4NmPsDefinition(
        description=(
            "out[t, h] = the sum over the entries of query t of p * entry, p being the softmax of q[t, h] @"
            " entry / sqrt(512) with sink[h] as one more score, whose p is of no entry; lse[t, h] is the log"
            " of the softmax's sum, the sink's part included. A query of no entry has its rows not written."
            " A row of the packed fp8 is 448 values, then the e8m0 scale of each 64 of them, twice over; the"
            " 64 bf16 of the RoPE part, kept apart, come after them, 512 values in all, and a KV entry is"
            " its own value. Returns out, or (out, lse) with return_lse, each the one given or a new tensor."
            " A kernel gets the tensors with the axes the caller passed them with"
        ),
        inputs={
            "q_packed": Tensor(shape=(n_tokens, heads, d_packed), dtypes=FP8, description="queries, packed"),
            "q_rope": Tensor(shape=(n_tokens, heads, d_rope), dtypes=BF16, description="their RoPE part"),
            "kv_packed": Tensor(shape=(pages, d_packed), dtypes=FP8, description="the KV cache, packed"),
            "kv_rope": Tensor(shape=(pages, d_rope), dtypes=BF16, description="its RoPE part"),
            "kv_indptr": Tensor(
                shape=(kv_offsets,),
                dtypes=INT32,
                description="query t's entries: kv_page_indices[kv_indptr[t]:kv_indptr[t + 1]]",
            ),
            "kv_page_indices": Tensor(
                shape=(kv_entries,), dtypes=INT32, description="rows of the KV cache, query after query"
            ),
            "sink": Tensor(shape=(heads,), dtypes=FP32, description="score of each head's sink"),
            # an object of the caller's; int because torch.compile takes only types of torch's schemas
            "workspace": Scalar(
                type=int, description="scratch of aiter's kernel: a workload does not write it", optional=True
            ),
            "out": Tensor(
                shape=(n_tokens, heads, d_out),
                dtypes=BF16,
                description="where the output goes; None is a new tensor",
                optional=True,
                mutable=True,
            ),
            "return_lse": Scalar(
                type=bool, description="whether lse is returned", optional=True, default=False
            ),
            "lse": Tensor(
                shape=(n_tokens, heads),
                dtypes=FP32,
                description="where lse goes with return_lse, None a new tensor; not read without: a workload"
                " then writes None",
                optional=True,
                mutable=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(n_tokens, heads, d_out), dtypes=BF16, description="the output", mutable=True
            ),
            "lse": Tensor(
                shape=(n_tokens, heads),
                dtypes=FP32,
                description="log of the sum of the scores' exponentials, with return_lse",
                optional=True,
                mutable=True,
            ),
        },
    )
    reference = MlaDecodeFwdV4NmPsReference
    baseline = MlaDecodeFwdV4NmPsBaseline
    initializer = MlaDecodeFwdV4NmPsInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # its type: it holds tensors, which are not hashable by what they are
        return super().fingerprint(call | {"workspace": type(call["workspace"])})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the rows are of the packed layout and of 128 heads, no more
        than aiter takes, no tensor has gaps, and there are offsets for each query.
        """
        if not super().supports(call):
            return False
        rows, n_heads, columns = call["q_packed"].shape
        out = call["out"]
        return (
            (n_heads, columns, call["q_rope"].shape[2]) == (PS_HEADS, PACKED, ROPE)
            and (call["kv_packed"].shape[1], call["kv_rope"].shape[1]) == (PACKED, ROPE)
            and (out is None or out.shape[2] == PACKED)
            and rows <= PS_MAX_ROWS
            and all(value.is_contiguous() for value in call.values() if isinstance(value, torch.Tensor))
            and call["kv_indptr"].shape[0] >= rows + 1
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """lse is among them with return_lse only."""
        rows, n_heads, columns = call["q_packed"].shape
        outputs = {"out": torch.empty(rows, n_heads, columns, dtype=torch.bfloat16, device="meta")}
        if call["return_lse"]:
            outputs["lse"] = torch.empty(rows, n_heads, dtype=torch.float32, device="meta")
        return outputs
