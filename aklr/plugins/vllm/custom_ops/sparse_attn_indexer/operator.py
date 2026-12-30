# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.sparse_attn_indexer.baseline import SparseAttnIndexerBaseline
from aklr.plugins.vllm.custom_ops.sparse_attn_indexer.initializer import SparseAttnIndexerInitializer
from aklr.plugins.vllm.custom_ops.sparse_attn_indexer.reference import SparseAttnIndexerReference

rows = Axis(name="rows", description="query rows the call clears in the top-k buffer")
reqs = Axis(name="reqs", description="decode requests, one query row each, the first rows")
heads = Axis(name="heads", description="indexer heads")
dim = Axis(name="dim", description="indexer head dimension")
blocks = Axis(name="blocks", description="blocks of the indexer K cache")
block_size = Axis(name="block_size", description="keys of a cache block")
cache_bytes = Axis(name="cache_bytes", description="bytes a key takes: dim FP8 values and an fp32 scale")
width = Axis(name="width", description="block table entries a request")
topk = Axis(name="topk", description="positions a row selects")


class SparseAttnIndexer(Operator):
    """vLLM's SparseAttnIndexer.forward_hip in its ROCm FP8 decode path, after the model wrote K."""

    name = "vllm.sparse_attn_indexer@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "topk_indices[:rows] = -1. For each request r, logits[p] = scale[p] sum_h weights[r, h]"
            " relu(q_fp8[r, h] . key[p]) for p < seq_lens[r], keys read through block_table from the"
            " shuffled FP8 cache. Row r then holds the indices of its top topk logits, or all positions"
            " when seq_lens[r] <= topk, followed by -1. Covers the DeepSeek-V3.2/GLM-5.3 ROCm decode call"
            " with skip_k_cache_insert, k None, one query row a request, no prefill, candidate blocks,"
            " compression or context parallelism. The function writes topk_indices in place and returns"
            " nothing. The caller returns its original full buffer"
        ),
        inputs={
            "q_fp8": Tensor(
                shape=(rows, heads, dim),
                dtypes=(torch.float8_e4m3fnuz, torch.float8_e4m3fn),
                description="quantized index queries",
            ),
            "weights": Tensor(
                shape=(rows, heads), dtypes=(torch.float32,), description="head gates with query scales"
            ),
            "index_k_cache": Tensor(
                shape=(blocks, block_size, cache_bytes),
                dtypes=(torch.uint8,),
                description="block-major FP8 keys in 16 x 16 tiles, then each key's fp32 scale",
            ),
            "seq_lens": Tensor(shape=(reqs,), dtypes=(torch.int32,), description="keys each request sees"),
            "block_table": Tensor(
                shape=(reqs, width), dtypes=(torch.int32,), description="each request's cache blocks"
            ),
            "topk_indices": Tensor(
                shape=(rows, topk),
                dtypes=(torch.int32,),
                description="the layer's top-k buffer rows for this call",
                mutable=True,
            ),
            "max_model_len": Scalar(type=int, description="the layer's max_model_len"),
        },
        outputs={},
    )

    reference = SparseAttnIndexerReference
    baseline = SparseAttnIndexerBaseline
    initializer = SparseAttnIndexerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, with the cache layout and row counts of the covered call."""
        _, block_tokens, key_bytes = call["index_k_cache"].shape
        head_dim = call["q_fp8"].shape[2]
        return (
            super().supports(call)
            and call["seq_lens"].shape[0] <= call["q_fp8"].shape[0]
            and key_bytes == head_dim + 4
            and block_tokens > 1
            and block_tokens % 16 == 0
            and head_dim % 16 == 0
            and call["block_table"].shape[1] * block_tokens >= call["max_model_len"]
        )
