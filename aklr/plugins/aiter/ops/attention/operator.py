# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.attention.baseline import MlaPrefillPsBaseline, MlaReduceBaseline, PaFwdBaseline
from aklr.plugins.aiter.ops.attention.initializer import (
    MlaPrefillPsInitializer,
    MlaReduceInitializer,
    PaFwdInitializer,
)
from aklr.plugins.aiter.ops.attention.reference import (
    MlaPrefillPsReference,
    MlaReduceReference,
    PaFwdReference,
)

BF16 = (torch.bfloat16,)
F16 = (torch.bfloat16, torch.float16)
FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
INT8 = (torch.int8, torch.uint8)
FP32 = (torch.float32,)
INT32 = (torch.int32,)

WORK_FIELDS = 8  # values of a work
FINAL_FIELDS = 2  # values of a row of reduce_final_map

n_queries = Axis(name="n_queries", description="query tokens of every sequence, back to back")
heads = Axis(name="heads", description="query heads")
head_dim = Axis(name="head_dim", description="values of a head")
kv_heads = Axis(name="kv_heads", description="heads of the KV cache, each for heads / kv_heads query heads")
n_seqs = Axis(name="n_seqs", description="sequences")
n_offsets = Axis(name="n_offsets", description="sequences + 1")

n_blocks = Axis(name="n_blocks", description="blocks of the KV cache")
block_tokens = Axis(name="block_tokens", description="tokens of a block")
lanes = Axis(name="lanes", description="values kept together: 16 bytes of them")
key_chunks = Axis(name="key_chunks", description="head_dim / lanes")
value_chunks = Axis(name="value_chunks", description="block_tokens / lanes")
table_rows = Axis(
    name="table_rows", description="rows of block_tables: one a sequence, and with max_qlen 1 any after them"
)
table_columns = Axis(name="table_columns", description="block numbers in a row of block_tables")

d_qk = Axis(name="d_qk", description="values of a query or a key")
d_v = Axis(name="d_v", description="values of a KV entry's value, and of an output")
n_pages = Axis(name="n_pages", description="entries of the KV cache, one a page")
n_entries = Axis(name="n_entries", description="page numbers of every sequence, back to back")
n_workers_plus_one = Axis(name="n_workers_plus_one", description="workers of the schedule + 1")
n_works = Axis(name="n_works", description="room for works")
work_fields = Axis(name="work_fields", description="values of a work: 8")
partial_rows = Axis(name="partial_rows", description="rows of the partial outputs")

n_groups_plus_one = Axis(name="n_groups_plus_one", description="room for groups of partials + 1")
map_rows = Axis(name="map_rows", description="rows of reduce_final_map")
map_fields = Axis(name="map_fields", description="values of a row of reduce_final_map: 2")
n_partials = Axis(name="n_partials", description="room for partials to merge")
final_rows = Axis(name="final_rows", description="rows of the merged output")


def _as_rows(tensor: Any, *row: int) -> Any:
    """The tensor as rows of that shape, a view, where its memory is such rows back to back; else as it is."""
    size = math.prod(row)
    if not isinstance(tensor, torch.Tensor) or tensor.shape[1:] == row or size == 0:
        return tensor
    return tensor.view(-1, *row) if tensor.is_contiguous() and tensor.numel() % size == 0 else tensor


class _PaFwdDefinition(Definition):
    """Reads V and the scales by how their values lie in memory, whatever their axes. Each is a view; the
    scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        key = call["K"]
        if isinstance(key, torch.Tensor) and key.dim() == 5 and key.shape[4] > 0:
            _, cached, chunks, tokens, together = key.shape
            call["V"] = _as_rows(call["V"], cached, tokens // together, chunks * together, together)
            for name in ("K_QScale", "V_QScale"):
                call[name] = _as_rows(call[name], cached, tokens)
        return call


class _MlaPrefillPsDefinition(Definition):
    """Reads the works and the partial outputs by how their values lie in memory, whatever their axes, and a
    scale of one value with axes as one without. Each is a view; the scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("q_scale", "k_scale", "v_scale"):
            scale = call[name]
            if isinstance(scale, torch.Tensor) and scale.dim() > 0 and scale.numel() == 1:
                call[name] = scale.reshape(())
        call["work_info_set"] = _as_rows(call["work_info_set"], WORK_FIELDS)
        query, value = call["Q"], call["V"]
        if all(isinstance(tensor, torch.Tensor) and tensor.dim() == 3 for tensor in (query, value)):
            call["splitData"] = _as_rows(call["splitData"], query.shape[1], value.shape[2])
            call["splitLse"] = _as_rows(call["splitLse"], query.shape[1])
        return call


class _MlaReduceDefinition(Definition):
    """Reads the axes of an output before the heads as one, the rows, and an lse and reduce_final_map by how
    their values lie in memory, whatever their axes. Each is a view; the scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        call["reduce_final_map"] = _as_rows(call["reduce_final_map"], FINAL_FIELDS)
        partial = call["partial_output"]
        if not isinstance(partial, torch.Tensor) or partial.dim() < 3:
            return call
        for name in ("partial_output", "final_output"):
            output = call[name]
            if isinstance(output, torch.Tensor) and output.dim() > 3 and output.is_contiguous():
                call[name] = output.flatten(0, -3)
        for name in ("partial_lse", "final_lse"):
            call[name] = _as_rows(call[name], partial.shape[-2])
        return call


@aiter_op(target="pa_fwd", op_version=2, version=">=0.1.30", path="aiter/ops/attention.py")
class PaFwd(Operator):
    """aiter's attention over a paged KV cache."""

    name = "aiter.pa_fwd@2"
    requires = {"aiter": ">=0.1.30"}
    definition = _PaFwdDefinition(
        description=(
            "out = softmax(q @ k.T * head_dim ** -0.5) @ v per sequence and head, k and v the first"
            " context_lens tokens of the blocks block_tables names for the sequence, an 8-bit cache times"
            " the scales given. V is read as of K's dtype. With qo_indptr and max_qlen above 1 a sequence has"
            " several queries, its last tokens, and each sees the tokens up to its own; else it has one,"
            " which sees all. Returns a new tensor. A kernel gets V and the scales with the axes the caller"
            " passed them with. There is no reference where the axes are not of the sizes they say, so a"
            " workload writes ones that are"
        ),
        inputs={
            "Q": Tensor(shape=(n_queries, heads, head_dim), dtypes=F16, description="queries"),
            "K": Tensor(
                shape=(n_blocks, kv_heads, key_chunks, block_tokens, lanes),
                dtypes=(*F16, *FP8, *INT8),
                description="keys: value c * lanes + l of token t is at (c, t, l); uint8 holds int8's bytes",
            ),
            "V": Tensor(
                shape=(n_blocks, kv_heads, value_chunks, head_dim, lanes),
                dtypes=(*F16, *FP8, *INT8),
                description="values: value d of token c * lanes + l is at (c, d, l); uint8 as in K",
            ),
            "block_tables": Tensor(
                shape=(table_rows, table_columns), dtypes=INT32, description="block numbers of each sequence"
            ),
            "context_lens": Tensor(shape=(n_seqs,), dtypes=INT32, description="tokens of each sequence"),
            "block_tables_stride0": Scalar(
                type=int, description="numbers from a row of block_tables to the next"
            ),
            "max_qlen": Scalar(
                type=int, description="the most queries of a sequence", optional=True, default=1
            ),
            "K_QScale": Tensor(
                shape=(n_blocks, kv_heads, block_tokens),
                dtypes=FP32,
                description="scale of each token's keys, for an 8-bit cache",
                optional=True,
            ),
            "V_QScale": Tensor(
                shape=(n_blocks, kv_heads, block_tokens),
                dtypes=FP32,
                description="scale of each token's values, for an 8-bit cache",
                optional=True,
            ),
            "qo_indptr": Tensor(
                shape=(n_offsets,),
                dtypes=INT32,
                description="with max_qlen above 1, sequence s has queries qo_indptr[s]:qo_indptr[s + 1]",
                optional=True,
            ),
            "high_precision": Scalar(
                type=int,
                description="how precisely aiter's kernels compute with an 8-bit cache: 0, 1 or 2, the most",
                optional=True,
                default=1,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(n_queries, heads, head_dim), dtypes=F16, description="the output", mutable=True
            )
        },
    )
    reference = PaFwdReference
    baseline = PaFwdBaseline
    initializer = PaFwdInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: max_qlen may be left out, but not None."""
        return super().supports(call) and call["max_qlen"] is not None

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty(call["Q"].shape, dtype=call["Q"].dtype, device="meta")}


@aiter_op(target="mla_prefill_ps", op_version=1, version=">=0.1.30", path="aiter/ops/attention.py")
class MlaPrefillPs(Operator):
    """aiter's MLA attention of a prefill, in the works of a schedule."""

    name = "aiter.mla_prefill_ps@1"
    requires = {"aiter": ">=0.1.30"}
    # An input after work_info_set that aiter requires is optional here: a torch custom op takes no required
    # input after an optional one. supports refuses it left out.
    definition = _MlaPrefillPsDefinition(
        description=(
            "Each work is the attention of some queries of a sequence, in some heads, over a part of its KV"
            " entries: softmax(q @ k.T * softmax_scale) @ v, q, k and v times their scales. With is_causal"
            " the last query sees every entry of the sequence and each one before it an entry less. A work"
            " that names no row of the partials writes its queries' rows of output; any other writes rows of"
            " splitData, and the log of the softmax's sum to splitLse, for mla_reduce to merge: zeros and"
            " -inf where the query sees none of the part. Returns None. A kernel gets work_info_set, the"
            " partial outputs and the scales with the axes the caller passed them with. There is no reference"
            " without a schedule, for V in another dtype than K, or where kv_heads does not divide heads: a"
            " workload writes none of these"
        ),
        inputs={
            "Q": Tensor(shape=(n_queries, heads, d_qk), dtypes=(*FP8, *BF16), description="queries"),
            "K": Tensor(shape=(n_pages, kv_heads, d_qk), dtypes=(*FP8, *BF16), description="keys"),
            "V": Tensor(shape=(n_pages, kv_heads, d_v), dtypes=(*FP8, *BF16), description="values"),
            "qo_indptr": Tensor(
                shape=(n_offsets,),
                dtypes=INT32,
                description="sequence s has queries qo_indptr[s]:qo_indptr[s + 1]",
            ),
            "kv_indptr": Tensor(
                shape=(n_offsets,),
                dtypes=INT32,
                description="and the entries kv_page_indices[kv_indptr[s]:kv_indptr[s + 1]]",
            ),
            "kv_page_indices": Tensor(shape=(n_entries,), dtypes=INT32, description="rows of K and V"),
            "work_indptr": Tensor(
                shape=(n_workers_plus_one,),
                dtypes=INT32,
                description="worker w has works work_indptr[w]:work_indptr[w + 1]",
                optional=True,
            ),
            "work_info_set": Tensor(
                shape=(n_works, work_fields),
                dtypes=INT32,
                description="a work: its sequence; its first row of the partials, or -1 to write output; its"
                " first query and their end; its first place in kv_page_indices and their end; how many of"
                " the sequence's entries come after them, or 0 for its last work; its first query head, and"
                " their end times 65536",
                optional=True,
            ),
            "max_seqlen_q": Scalar(type=int, description="the most queries of a sequence", optional=True),
            "softmax_scale": Scalar(type=float, description="factor of the scores", optional=True),
            "is_causal": Scalar(
                type=bool, description="whether a query sees only entries up to its own", optional=True
            ),
            "splitData": Tensor(
                shape=(partial_rows, heads, d_v),
                dtypes=FP32,
                description="partial outputs",
                optional=True,
                mutable=True,
            ),
            "splitLse": Tensor(
                shape=(partial_rows, heads),
                dtypes=FP32,
                description="their lse",
                optional=True,
                mutable=True,
            ),
            "output": Tensor(
                shape=(n_queries, heads, d_v),
                dtypes=BF16,
                description="the output",
                optional=True,
                mutable=True,
            ),
            "q_scale": Tensor(shape=(), dtypes=FP32, description="Q's scale; None is 1", optional=True),
            "k_scale": Tensor(shape=(), dtypes=FP32, description="K's scale; None is 1", optional=True),
            "v_scale": Tensor(shape=(), dtypes=FP32, description="V's scale; None is 1", optional=True),
        },
        outputs={},
    )
    reference = MlaPrefillPsReference
    baseline = MlaPrefillPsBaseline
    initializer = MlaPrefillPsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: of the inputs, only the schedule may be left out."""
        required = ("max_seqlen_q", "softmax_scale", "is_causal", "splitData", "splitLse", "output")
        return super().supports(call) and all(call[name] is not None for name in required)


@aiter_op(target="mla_reduce", op_version=1, version=">=0.1.30", path="aiter/ops/attention.py")
class MlaReduce(Operator):
    """aiter's merge of the partial outputs of an attention whose KV was split."""

    name = "aiter.mla_reduce@1"
    requires = {"aiter": ">=0.1.30"}
    # An input after reduce_final_map that aiter requires is optional here: a torch custom op takes no
    # required input after an optional one. supports refuses it left out.
    definition = _MlaReduceDefinition(
        description=(
            "Group g has the partials that start at rows reduce_partial_map[reduce_indptr[g]:reduce_indptr[g"
            " + 1]], each with a row a query. For query i of the group, lse = logsumexp of the partials' lse"
            " at row start + i, and output = the sum of exp(partial lse - lse) * partial output, or zeros"
            " and an lse of inf where no partial has any weight. Query i goes to row reduce_final_map[g, 0]"
            " + i, the queries being reduce_final_map[g, 1] - reduce_final_map[g, 0]; without the map, to"
            " row g * n + i of n queries, n being how far the group's second partial starts from its first."
            " A group of no partial, or of one that starts at -1, writes nothing. Returns None. A kernel"
            " gets the outputs, the lse and reduce_final_map with the axes the caller passed them with"
        ),
        inputs={
            "partial_output": Tensor(
                shape=(partial_rows, heads, d_v), dtypes=FP32, description="partial outputs"
            ),
            "partial_lse": Tensor(
                shape=(partial_rows, heads), dtypes=FP32, description="log of the sum of each one's weights"
            ),
            "reduce_indptr": Tensor(
                shape=(n_groups_plus_one,), dtypes=INT32, description="where each group's partials are"
            ),
            "reduce_final_map": Tensor(
                shape=(map_rows, map_fields),
                dtypes=INT32,
                description="each group's first row of the output, and their end",
                optional=True,
            ),
            "reduce_partial_map": Tensor(
                shape=(n_partials,), dtypes=INT32, description="each partial's first row", optional=True
            ),
            "max_seqlen_q": Scalar(type=int, description="the most queries of a group", optional=True),
            "num_kv_splits": Scalar(
                type=int,
                description="the most partials of a group, which sizes aiter's scratch; 0 leaves it to aiter",
                optional=True,
            ),
            "final_output": Tensor(
                shape=(final_rows, heads, d_v),
                dtypes=F16,
                description="the merged output",
                optional=True,
                mutable=True,
            ),
            "final_lse": Tensor(
                shape=(final_rows, heads),
                dtypes=FP32,
                description="the merged lse; None is not written",
                optional=True,
                mutable=True,
            ),
        },
        outputs={},
    )
    reference = MlaReduceReference
    baseline = MlaReduceBaseline
    initializer = MlaReduceInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the inputs aiter requires are given."""
        required = ("reduce_partial_map", "max_seqlen_q", "num_kv_splits", "final_output")
        return super().supports(call) and all(call[name] is not None for name in required)
