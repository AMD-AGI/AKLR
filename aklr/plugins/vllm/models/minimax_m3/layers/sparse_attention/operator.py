# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.sparse_attention.baseline import (
    MiniMaxM3SparseDecodeBaseline,
)
from aklr.plugins.vllm.models.minimax_m3.layers.sparse_attention.initializer import (
    MiniMaxM3SparseDecodeInitializer,
)
from aklr.plugins.vllm.models.minimax_m3.layers.sparse_attention.reference import (
    MiniMaxM3SparseDecodeReference,
)
from aklr.plugins.vllm.models.minimax_m3.layout import is_dense

m = Axis(name="m", description="query rows: b * query_len")
b = Axis(name="b", description="requests, those of padding among them")
heads = Axis(name="heads", description="query heads of this rank")
d = Axis(name="d", description="width of a head, of the index's too")
max_blocks = Axis(name="max_blocks", description="blocks of 128 tokens a request may have")
pages = Axis(name="pages", description="16-token pages of the keys' view, 16 a cache block")
v_pages = Axis(name="v_pages", description="pages of the values' view: all but the first 8")
index_blocks = Axis(name="index_blocks", description="blocks of the index cache")
tokens = Axis(name="tokens", description="tokens of a block: 128")
one = Axis(name="one", description="1")
d_16ths = Axis(name="d_16ths", description="d / 16")
page = Axis(name="page", description="tokens of a page, and columns of a key's 16th: 16")
kept = Axis(name="kept", description="blocks a row attends to: 16")


class MiniMaxM3SparseDecode(Operator):
    """MiniMax-M3's sparse attention for the rows of decoding requests, from the queries to the output."""

    name = "vllm.minimax_m3_sparse_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Row r is of request r // query_len, at position p = seq_lens[request] - query_len +"
            " r % query_len; one at p < 0 is padding, and its out is zeros. A block c of the request, its"
            " tokens 128 c to 128 c + 127, scores the largest index_q[r] @ key over its index keys,"
            " index_k_cache[index_block_table[request, c]]. The row keeps its own block, p // 128, and"
            " those of the highest scores before it, 16 in all or as many as there are, and attends to their"
            " tokens up to p: out = softmax(q @ key * k_scale * sm_scale) @ value * v_scale, every query head"
            " on the one KV head. Token t of block c is token t % 16 of page 16 * block_table[request, c] +"
            " t // 16 of either view, a page's keys laid out [d // 16, token, 16] and its values [d, token]."
            " topk_ids is the blocks kept, the row's own first, then -1. This is the decode part of vLLM's"
            " MiniMaxM3SparseAttention._run_attention (vllm/models/minimax_m3/amd/model.py) with its MSA"
            " indexer and aiter's attention at one KV head a rank"
        ),
        inputs={
            "q": Tensor(
                shape=(m, heads, d), dtypes=(torch.bfloat16,), description="queries, normed and rotated"
            ),
            "index_q": Tensor(
                shape=(m, d), dtypes=(torch.float8_e4m3fn,), description="the index's queries, likewise"
            ),
            "index_k_cache": Tensor(
                shape=(index_blocks, tokens, d), dtypes=(torch.float8_e4m3fn,), description="the index's keys"
            ),
            "k_cache": Tensor(
                shape=(pages, one, d_16ths, page, page),
                dtypes=(torch.float8_e4m3fn,),
                description="the keys' view of the cache",
            ),
            "v_cache": Tensor(
                shape=(v_pages, one, one, d, page),
                dtypes=(torch.float8_e4m3fn,),
                description="the values' view of the same buffer, 8 pages on",
            ),
            "index_block_table": Tensor(
                shape=(b, max_blocks),
                dtypes=(torch.int32,),
                description="each request's blocks in the index cache",
            ),
            "block_table": Tensor(
                shape=(b, max_blocks),
                dtypes=(torch.int32,),
                description="each request's blocks in the KV cache",
            ),
            "seq_lens": Tensor(
                shape=(b,),
                dtypes=(torch.int32,),
                description="each request's tokens, those of this step included; 0 for padding",
            ),
            "k_scale": Tensor(shape=(one,), dtypes=(torch.float32,), description="the keys' scale"),
            "v_scale": Tensor(shape=(one,), dtypes=(torch.float32,), description="the values' scale"),
            "query_len": Scalar(type=int, description="the rows of a request"),
            "sm_scale": Scalar(type=float, description="multiplies every score: d ** -0.5"),
        },
        outputs={
            "out": Tensor(
                shape=(m, heads, d),
                dtypes=(torch.bfloat16,),
                description="the attention's output",
                mutable=True,
            ),
            "topk_ids": Tensor(
                shape=(m, kept), dtypes=(torch.int32,), description="the blocks kept", mutable=True
            ),
        },
    )

    reference = MiniMaxM3SparseDecodeReference
    baseline = MiniMaxM3SparseDecodeBaseline
    initializer = MiniMaxM3SparseDecodeInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        q = call["q"]
        return {
            "out": torch.empty(q.shape, dtype=q.dtype, device="meta"),
            "topk_ids": torch.empty((q.shape[0], 16), dtype=torch.int32, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous, and the two views are of one buffer."""
        return (
            super().supports(call)
            and is_dense(call, index_q=1, index_k_cache=2, index_block_table=1, block_table=1)
            and call["k_cache"].shape[0] == call["v_cache"].shape[0] + 8
            and call["q"].shape[0] == call["seq_lens"].shape[0] * call["query_len"]
        )
