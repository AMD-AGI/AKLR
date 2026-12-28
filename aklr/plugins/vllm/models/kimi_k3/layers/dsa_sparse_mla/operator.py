# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_sparse_mla.baseline import (
    KimiK3DSASparseMLABaseline,
    KimiK3DSATokenShardBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_sparse_mla.initializer import (
    KimiK3DSASparseMLAInitializer,
    KimiK3DSATokenShardInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_sparse_mla.reference import (
    KimiK3DSASparseMLAReference,
    KimiK3DSATokenShardReference,
)

m = Axis(name="m", description="rows of the step")
heads = Axis(name="heads", description="query heads of every rank")
width = Axis(name="width", description="a query head's width: the latent's, then the rope part's")
latent = Axis(name="latent", description="the latent's width")
topk = Axis(name="topk", description="tokens a row attends to")
requests = Axis(name="requests", description="requests of the step")
blocks = Axis(name="blocks", description="blocks of a request's row of the block table")
kv_rows = Axis(name="kv_rows", description="rows of the KV cache")
record = Axis(name="record", description="bytes of a KV row")
owned = Axis(name="owned", description="query heads of this rank")
value = Axis(name="value", description="a head's width in the values")

INT32 = (torch.int32,)
LATENT = 512  # the e4m3 values of a KV row


class KimiK3DSASparseMLA(Operator):
    """The sparse attention of a DSA layer of Kimi-K3.1 in a step with prefills, over the part of each row's
    tokens that this rank holds.
    """

    name = "vllm.kimi_k3_dsa_sparse_mla@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Rank dcp_rank holds the token positions p >= 0 of (p // interleave) % ranks == dcp_rank, as its"
            " i = p // (ranks * interleave) * interleave + p % interleave, in the KV row"
            " block_table[req_id[row], i // block_size] * block_stride_rows + i % block_size. A row attends"
            " to those of its topk_indices this rank holds. A KV row is a record of vLLM's fp8_ds_mla: 512"
            " e4m3 values, 4 float32 scales of 128 values each, all powers of two, and 64 bf16 values of the"
            " rope part. Its value is the 512 times their scales, its key the value then the rope part."
            " score = q @ key * scale; out = softmax(score) @ value in bf16; lse = log(sum(exp(score))). A"
            " row with no token here has out 0 and lse -inf. This is what vLLM's"
            " ROCMAiterMLASparseImpl.forward_mqa runs in such a step"
            " (vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py)"
        ),
        inputs={
            "q": Tensor(
                shape=(m, heads, width), dtypes=(torch.bfloat16,), description="every rank's query heads"
            ),
            "kv_cache": Tensor(
                shape=(kv_rows, record), dtypes=(torch.uint8,), description="the KV rows of this rank"
            ),
            "topk_indices": Tensor(
                shape=(m, topk),
                dtypes=INT32,
                description="the positions each row attends to in its request, -1 for none",
            ),
            "req_id": Tensor(shape=(m,), dtypes=INT32, description="each row's request"),
            "block_table": Tensor(
                shape=(requests, blocks), dtypes=INT32, description="each request's blocks on this rank"
            ),
            "ranks": Scalar(type=int, description="GPUs of the DCP group"),
            "dcp_rank": Scalar(type=int, description="this GPU's rank in the DCP group"),
            "interleave": Scalar(
                type=int, description="positions a rank holds in a row before the next rank's"
            ),
            "block_size": Scalar(type=int, description="KV rows of a block"),
            "block_stride_rows": Scalar(
                type=int, description="KV rows from the start of a block to that of the next"
            ),
            "scale": Scalar(type=float, description="what a score is multiplied by"),
        },
        outputs={
            "out": Tensor(
                shape=(m, heads, latent),
                dtypes=(torch.bfloat16,),
                description="each head's output, in the latent",
                mutable=True,
            ),
            "lse": Tensor(
                shape=(m, heads),
                dtypes=(torch.float32,),
                description="the natural log of the sum of the exponentials of a head's scores",
                mutable=True,
            ),
        },
    )

    reference = KimiK3DSASparseMLAReference
    baseline = KimiK3DSASparseMLABaseline
    initializer = KimiK3DSASparseMLAInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, query_heads = call["q"].shape[:2]
        return {
            "out": torch.empty((rows, query_heads, LATENT), dtype=torch.bfloat16, device="meta"),
            "lse": torch.empty((rows, query_heads), dtype=torch.float32, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors' last dimensions are contiguous, req_id is, and a KV row starts at 16 bytes."""
        cache = call["kv_cache"]
        return (
            super().supports(call)
            and all(call[name].stride(-1) == 1 for name in ("q", "kv_cache", "topk_indices", "block_table"))
            and call["req_id"].is_contiguous()
            and cache.data_ptr() % 16 == cache.stride(0) % 16 == 0
        )


class KimiK3DSATokenShard(DistOperator):
    """The same attention over every rank's tokens, in a step with prefills, from the query heads of each rank
    to their values. A kernel may share the rows out to the ranks, where vLLM shares out the tokens attended
    to.
    """

    name = "vllm.kimi_k3_dsa_token_shard@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The KV row of position p >= 0 of a request is on rank p % ranks, as its i = p // ranks, in"
            " that rank's row block_table[req_id[row], i // block_size] * block_stride_rows + i %"
            " block_size. A KV row is a record of vLLM's fp8_ds_mla, with its value and its key as in"
            " vllm.kimi_k3_dsa_sparse_mla@1. For each row and each head of this rank: score = q @ key *"
            " scale over the row's topk_indices on every rank; latent = softmax(score) @ value, rounded to"
            " bf16, 0 for a row with no token; out = latent @ w_uv of the head, rounded to bf16. Rank r has"
            " the heads from r * owned on. The rows of a request follow each other, in the requests' order."
            " There are at most 64 requests, of at most 131072 positions in all. This is what vLLM's"
            " MLAAttention.forward_impl runs from the absorbed query on"
            " (vllm/model_executor/layers/attention/mla_attention.py), whose merge of the ranks' parts by"
            " their lse is this softmax"
        ),
        inputs={
            "q": Tensor(
                shape=(m, owned, width), dtypes=(torch.bfloat16,), description="this rank's query heads"
            ),
            "kv_cache": Tensor(
                shape=(kv_rows, record), dtypes=(torch.uint8,), description="the KV rows of this rank"
            ),
            "topk_indices": Tensor(
                shape=(m, topk),
                dtypes=INT32,
                description="the positions each row attends to in its request, -1 for none, as on every rank",
            ),
            "req_id": Tensor(shape=(m,), dtypes=INT32, description="each row's request, as on every rank"),
            "seq_lens": Tensor(
                shape=(requests,), dtypes=INT32, description="each request's positions, as on every rank"
            ),
            "block_table": Tensor(
                shape=(requests, blocks), dtypes=INT32, description="each request's blocks on this rank"
            ),
            "w_uv": Tensor(
                shape=(heads, latent, value),
                dtypes=(torch.bfloat16,),
                description="the projection to its values of each head of every rank",
            ),
            "block_size": Scalar(type=int, description="KV rows of a block"),
            "block_stride_rows": Scalar(
                type=int, description="KV rows from the start of a block to that of the next"
            ),
            "scale": Scalar(type=float, description="what a score is multiplied by"),
            "out": Tensor(
                shape=(m, owned, value),
                dtypes=(torch.bfloat16,),
                description="the values of this rank's heads",
                mutable=True,
            ),
        },
        outputs={},
    )

    reference = KimiK3DSATokenShardReference
    baseline = KimiK3DSATokenShardBaseline
    initializer = KimiK3DSATokenShardInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether there are at most 64 requests, and the tensors are contiguous, kv_cache and topk_indices
        but for the distance between their rows.
        """
        names = ("q", "req_id", "seq_lens", "block_table", "w_uv", "out")
        return (
            super().supports(call)
            and len(call["seq_lens"]) <= 64
            and all(call[name].is_contiguous() for name in names)
            and call["kv_cache"].stride(1) == call["topk_indices"].stride(1) == 1
        )
