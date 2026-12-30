# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.nvfp4_attention.baseline import (
    MiniMaxM3Nvfp4AttentionFrontBaseline,
    MiniMaxM3Nvfp4IndexTopkBaseline,
    MiniMaxM3Nvfp4IndexTopkCpBaseline,
    MiniMaxM3Nvfp4SparseDecodeBaseline,
)
from aklr.plugins.vllm.models.minimax_m3.layers.nvfp4_attention.initializer import (
    MiniMaxM3Nvfp4AttentionFrontInitializer,
    MiniMaxM3Nvfp4IndexTopkCpInitializer,
    MiniMaxM3Nvfp4IndexTopkInitializer,
    MiniMaxM3Nvfp4SparseDecodeInitializer,
)
from aklr.plugins.vllm.models.minimax_m3.layers.nvfp4_attention.reference import (
    MiniMaxM3Nvfp4AttentionFrontReference,
    MiniMaxM3Nvfp4IndexTopkCpReference,
    MiniMaxM3Nvfp4IndexTopkReference,
    MiniMaxM3Nvfp4SparseDecodeReference,
)
from aklr.plugins.vllm.models.minimax_m3.layout import is_dense

m = Axis(name="m", description="query rows: b * query_len")
b = Axis(name="b", description="requests")
heads = Axis(name="heads", description="query heads of this rank")
index_heads = Axis(name="index_heads", description="index heads of this rank")
kv_heads = Axis(name="kv_heads", description="KV heads of this rank")
sides = Axis(name="sides", description="2 * kv_heads: a head's keys and its values")
d = Axis(name="d", description="width of a head, of the index's too: 128")
qkv = Axis(name="qkv", description="(heads + 2 * kv_heads + index_heads + 1) * d")
width = Axis(name="width", description="heads * d")
groups = Axis(name="groups", description="32-groups of width, an MXFP8 scale each")
max_blocks = Axis(name="max_blocks", description="blocks of 128 tokens a request may have")
pages = Axis(name="pages", description="blocks of the KV cache")
index_pages = Axis(name="index_pages", description="blocks of the index cache")
tokens = Axis(name="tokens", description="tokens of a block: 128")
token_bytes = Axis(name="token_bytes", description="bytes of a token's 128 values in NVFP4: 72")
positions = Axis(name="positions", description="positions of the rotary cache")
rotary = Axis(name="rotary", description="columns of a head that are rotated")
kept = Axis(name="kept", description="blocks a row attends to: 16")
one = Axis(name="one", description="1")


class MiniMaxM3Nvfp4IndexTopk(Operator):
    """The blocks the rows of decoding requests attend to, from an NVFP4 index cache."""

    name = "vllm.minimax_m3_nvfp4_index_topk@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Row r is of request r // query_len and sees its first p + 1 tokens, p ="
            " seq_lens[request] - query_len + r % query_len, in blocks of 128. A block scores the"
            " largest index query @ key over those of its tokens the row sees. The first init_blocks,"
            " then the last local_blocks the row sees, come before all others. topk_ids is the 16"
            " blocks of the highest scores, highest first, a tie to the later block, then -1. A value"
            " in NVFP4 is e4m3(code * scale), its code an e2m1 of 4 bits and its scale an e4m3 byte"
            " that 16 columns share. A block of the index cache is its 128 tokens' codes, 64 bytes a"
            " token with the even column in the low half of a byte, then their scales, 8 bytes a"
            " token. This is vLLM's minimax_m3_nvfp4_index_score_decode, then its"
            " minimax_m3_index_topk_decode_indices, as MiniMaxM3IndexerRocmNvfp4Impl.forward"
            " (vllm/models/minimax_m3/amd/indexer_nvfp4.py) calls them"
        ),
        inputs={
            "index_q": Tensor(
                shape=(m, index_heads, d),
                dtypes=(torch.float8_e4m3fn,),
                description="the index's queries, normed and rotated",
            ),
            "index_cache": Tensor(
                shape=(index_pages, tokens, token_bytes),
                dtypes=(torch.uint8,),
                description="the index's keys in NVFP4",
            ),
            "index_block_table": Tensor(
                shape=(b, max_blocks),
                dtypes=(torch.int32,),
                description="each request's blocks in the index cache",
            ),
            "seq_lens": Tensor(
                shape=(b,),
                dtypes=(torch.int32,),
                description="each request's tokens, those of this step included; 0 for padding",
            ),
            "query_len": Scalar(type=int, description="the rows of a request"),
            "init_blocks": Scalar(type=int, description="the first blocks every row picks"),
            "local_blocks": Scalar(type=int, description="the last blocks every row picks"),
        },
        outputs={
            "topk_ids": Tensor(
                shape=(index_heads, m, kept),
                dtypes=(torch.int32,),
                description="each row's blocks for each head",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3Nvfp4IndexTopkReference
    baseline = MiniMaxM3Nvfp4IndexTopkBaseline
    initializer = MiniMaxM3Nvfp4IndexTopkInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _topk_ids(call["index_q"])

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every request has query_len rows, and the tensors are contiguous."""
        return (
            super().supports(call)
            and _has_whole_requests(call, "index_q")
            and is_dense(call, index_cache=1, index_block_table=1)
        )


class MiniMaxM3Nvfp4IndexTopkCp(DistOperator):
    """The blocks the rows of decoding requests attend to."""

    name = "vllm.minimax_m3_nvfp4_index_topk_cp@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Every rank has the queries of its own index head, and all else the same. Row r is of"
            " request r // query_len and sees its first p + 1 tokens, p = seq_lens[request] -"
            " query_len + r % query_len, in blocks of 128. A block scores the largest index query @"
            " key over those of its tokens the row sees. The first init_blocks, then the last"
            " local_blocks the row sees, come before all others. topk_ids is the 16 blocks of the"
            " highest scores, highest first, a tie to the later block, then -1. A value in NVFP4 is"
            " e4m3(code * scale), its code an e2m1 of 4 bits and its scale an e4m3 byte that 16"
            " columns share. A block of the index cache is its 128 tokens' codes, 64 bytes a token"
            " with the even column in the low half of a byte, then their scales, 8 bytes a token. This"
            " is vLLM's IndexCP.score_push (vllm/models/minimax_m3/amd/ops/index_cp/host.py), then its"
            " minimax_m3_index_topk_decode_indices, as MiniMaxM3IndexerRocmNvfp4Impl.forward"
            " (vllm/models/minimax_m3/amd/indexer_nvfp4.py) calls them with indexer_decode_cp on"
        ),
        inputs={
            "index_q": Tensor(
                shape=(m, index_heads, d),
                dtypes=(torch.float8_e4m3fn,),
                description="the index's queries, normed and rotated",
            ),
            "index_cache": Tensor(
                shape=(index_pages, tokens, token_bytes),
                dtypes=(torch.uint8,),
                description="the index's keys in NVFP4",
            ),
            "index_block_table": Tensor(
                shape=(b, max_blocks),
                dtypes=(torch.int32,),
                description="each request's blocks in the index cache",
            ),
            "seq_lens": Tensor(
                shape=(b,),
                dtypes=(torch.int32,),
                description="each request's tokens, those of this step included; 0 for padding",
            ),
            "query_len": Scalar(type=int, description="the rows of a request"),
            "init_blocks": Scalar(type=int, description="the first blocks every row picks"),
            "local_blocks": Scalar(type=int, description="the last blocks every row picks"),
        },
        outputs={
            "topk_ids": Tensor(
                shape=(index_heads, m, kept),
                dtypes=(torch.int32,),
                description="each row's blocks for each head",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3Nvfp4IndexTopkCpReference
    baseline = MiniMaxM3Nvfp4IndexTopkCpBaseline
    initializer = MiniMaxM3Nvfp4IndexTopkCpInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _topk_ids(call["index_q"])

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every request has query_len rows, and the tensors are contiguous."""
        return (
            super().supports(call)
            and _has_whole_requests(call, "index_q")
            and is_dense(call, index_cache=1, index_block_table=1)
        )


class MiniMaxM3Nvfp4AttentionFront(Operator):
    """MiniMax-M3's attention over NVFP4 caches from its projection to the blocks picked."""

    name = "vllm.minimax_m3_nvfp4_attention_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "A row of qkv is the query heads, the key heads, the value heads, the index's query heads"
            " and its one key head, 128 columns each. q, k and both of the index's are normed, x *"
            " rsqrt(mean(x ** 2) + eps) * (1 + weight), their first columns rotated by the row's"
            " position, the first half of them against the second with cos and sin of cos_sin_cache,"
            " and rounded to bf16. k and v go to the KV cache and the index's key to the index cache,"
            " at slots block * 128 + token, -1 for none, in NVFP4: a group's scale is e4m3(its largest"
            " magnitude / 6 / the cache's scale, at most 448) and its codes the values over both"
            " scales, to the nearest e2m1; the index cache has no scale of its own. The index's"
            " queries are e4m3 of theirs, and pick the blocks from the index cache with this step's"
            " keys in it. Row r is of request r // query_len and sees its first p + 1 tokens, p ="
            " seq_lens[request] - query_len + r % query_len, in blocks of 128. A block scores the"
            " largest index query @ key over those of its tokens the row sees. The first init_blocks,"
            " then the last local_blocks the row sees, come before all others. topk_ids is the 16"
            " blocks of the highest scores, highest first, a tie to the later block, then -1. A value"
            " in NVFP4 is e4m3(code * scale), its code an e2m1 of 4 bits and its scale an e4m3 byte"
            " that 16 columns share. A block of the index cache is its 128 tokens' codes, 64 bytes a"
            " token with the even column in the low half of a byte, then their scales, 8 bytes a"
            " token. A KV block is, for the keys and then the values, every head's codes, then every"
            " head's scales. The keys' codes are as the index's and their scales in the order"
            " _key_scale_offsets gives; the values' codes are 8 tokens a 4 bytes a column, and their"
            " scales [8 groups, 128 tokens]. This is vLLM's minimax_m3_norm_rope_nvfp4_insert, as"
            " MiniMaxM3SparseAttention._norm_rope_nvfp4_insert (vllm/models/minimax_m3/amd/model.py)"
            " calls it, then vllm.minimax_m3_nvfp4_index_topk@1"
        ),
        inputs={
            "qkv": Tensor(shape=(m, qkv), dtypes=(torch.bfloat16,), description="the output of qkv_proj"),
            "positions": Tensor(shape=(m,), dtypes=(torch.int64,), description="each row's position"),
            "slot_mapping": Tensor(
                shape=(m,), dtypes=(torch.int64,), description="each row's slot in the KV cache"
            ),
            "index_slot_mapping": Tensor(
                shape=(m,), dtypes=(torch.int64,), description="each row's slot in the index cache"
            ),
            "index_block_table": Tensor(
                shape=(b, max_blocks),
                dtypes=(torch.int32,),
                description="each request's blocks in the index cache",
            ),
            "seq_lens": Tensor(
                shape=(b,),
                dtypes=(torch.int32,),
                description="each request's tokens, those of this step included; 0 for padding",
            ),
            "q_norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16,), description="q_norm.weight, about 0"
            ),
            "k_norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16,), description="k_norm.weight, about 0"
            ),
            "index_q_norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16,), description="index_q_norm.weight, about 0"
            ),
            "index_k_norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16,), description="index_k_norm.weight, about 0"
            ),
            "cos_sin_cache": Tensor(
                shape=(positions, rotary),
                dtypes=(torch.bfloat16,),
                description="a position's cosines, then its sines",
            ),
            "kv_cache": Tensor(
                shape=(pages, sides, tokens, token_bytes),
                dtypes=(torch.uint8,),
                description="the keys and values in NVFP4",
                mutable=True,
            ),
            "index_cache": Tensor(
                shape=Tensor(
                    shape=(index_pages, tokens, token_bytes),
                    dtypes=(torch.uint8,),
                    description="the index's keys in NVFP4",
                ).shape,
                dtypes=(torch.uint8,),
                description=Tensor(
                    shape=(index_pages, tokens, token_bytes),
                    dtypes=(torch.uint8,),
                    description="the index's keys in NVFP4",
                ).description,
                mutable=True,
            ),
            "k_scale": Tensor(
                shape=(one,), dtypes=(torch.float32,), description="multiplies the cached keys"
            ),
            "v_scale": Tensor(
                shape=(one,), dtypes=(torch.float32,), description="multiplies the cached values"
            ),
            "num_heads": Scalar(type=int, description="the query heads of this rank"),
            "num_index_heads": Scalar(type=int, description="the index's query heads of this rank"),
            "query_len": Scalar(type=int, description="the rows of a request"),
            "init_blocks": Scalar(type=int, description="the first blocks every row picks"),
            "local_blocks": Scalar(type=int, description="the last blocks every row picks"),
            "eps": Scalar(type=float, description="the norms' variance_epsilon"),
        },
        outputs={
            "q": Tensor(
                shape=(m, heads, d),
                dtypes=(torch.bfloat16,),
                description="queries, normed and rotated",
                mutable=True,
            ),
            "topk_ids": Tensor(
                shape=(index_heads, m, kept),
                dtypes=(torch.int32,),
                description="each row's blocks for each head",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3Nvfp4AttentionFrontReference
    baseline = MiniMaxM3Nvfp4AttentionFrontBaseline
    initializer = MiniMaxM3Nvfp4AttentionFrontInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, d = call["qkv"].shape[0], call["q_norm_weight"].shape[0]
        return {
            "q": torch.empty((rows, call["num_heads"], d), dtype=torch.bfloat16, device="meta"),
            "topk_ids": torch.empty((call["num_index_heads"], rows, 16), dtype=torch.int32, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every request has query_len rows, qkv the heads given, and the tensors are contiguous."""
        if not super().supports(call) or not _has_whole_requests(call, "qkv"):
            return False
        if not is_dense(call, kv_cache=1, index_cache=1, index_block_table=1):
            return False
        held = call["num_heads"] + call["kv_cache"].shape[1] + call["num_index_heads"] + 1
        return bool(call["qkv"].shape[1] == held * call["q_norm_weight"].shape[0])


class MiniMaxM3Nvfp4SparseDecode(Operator):
    """MiniMax-M3's attention of the rows of decoding requests to the blocks picked, over an NVFP4 cache."""

    name = "vllm.minimax_m3_nvfp4_sparse_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Row r is of request r // query_len, at position p = seq_lens[request] - query_len + r %"
            " query_len, and attends to the tokens up to p of its blocks in topk_ids, -1 for none:"
            " softmax(q @ key * k_scale * sm_scale) @ value * v_scale, an equal share of the query"
            " heads to each KV head, rounded to bf16. out_q, out_scale = that in MXFP8: the scale of"
            " 32 columns is 2 ** (e - 8), e the exponent of their largest magnitude, one more from"
            " 1.75 * 2 ** e up, and the codes are the columns over it, to the nearest e4m3. Block c of"
            " a request is KV block block_table[request, c]. A value in NVFP4 is e4m3(code * scale),"
            " its code an e2m1 of 4 bits and its scale an e4m3 byte that 16 columns share. A KV block"
            " is laid out as in vllm.minimax_m3_nvfp4_attention_front@1. This is vLLM's"
            " minimax_m3_nvfp4_sparse_decode_fly as MiniMaxM3SparseRocmNvfp4Impl.forward_decode_mxfp8"
            " (vllm/models/minimax_m3/amd/sparse_attention_nvfp4.py) calls it"
        ),
        inputs={
            "q": Tensor(
                shape=(m, heads, d), dtypes=(torch.bfloat16,), description="queries, normed and rotated"
            ),
            "topk_ids": Tensor(
                shape=(kv_heads, m, kept), dtypes=(torch.int32,), description="each row's blocks"
            ),
            "kv_cache": Tensor(
                shape=(pages, sides, tokens, token_bytes),
                dtypes=(torch.uint8,),
                description="the keys and values in NVFP4",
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
            "k_scale": Tensor(
                shape=(one,), dtypes=(torch.float32,), description="multiplies the cached keys"
            ),
            "v_scale": Tensor(
                shape=(one,), dtypes=(torch.float32,), description="multiplies the cached values"
            ),
            "query_len": Scalar(type=int, description="the rows of a request"),
            "sm_scale": Scalar(type=float, description="multiplies every score: d ** -0.5"),
        },
        outputs={
            "out_q": Tensor(
                shape=(m, width),
                dtypes=(torch.float8_e4m3fn,),
                description="o_proj's input in MXFP8: its codes",
                mutable=True,
            ),
            "out_scale": Tensor(
                shape=(m, groups),
                dtypes=(torch.uint8,),
                description="out_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3Nvfp4SparseDecodeReference
    baseline = MiniMaxM3Nvfp4SparseDecodeBaseline
    initializer = MiniMaxM3Nvfp4SparseDecodeInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, heads, d = call["q"].shape
        return {
            "out_q": torch.empty((rows, heads * d), dtype=torch.float8_e4m3fn, device="meta"),
            "out_scale": torch.empty((rows, heads * d // 32), dtype=torch.uint8, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every request has query_len rows, the KV heads agree, and the tensors are contiguous."""
        return (
            super().supports(call)
            and _has_whole_requests(call, "q")
            and call["kv_cache"].shape[1] == 2 * call["topk_ids"].shape[0]
            and is_dense(call, kv_cache=1, topk_ids=1, block_table=1)
        )


def _topk_ids(index_q: torch.Tensor) -> dict[str, torch.Tensor]:
    rows, index_heads = index_q.shape[:2]
    return {
        "topk_ids": torch.empty((index_heads, rows, 16), dtype=torch.int32, device="meta"),
    }


def _has_whole_requests(call: dict[str, Any], rows: str) -> bool:
    return bool(call[rows].shape[0] == call["seq_lens"].shape[0] * call["query_len"])
