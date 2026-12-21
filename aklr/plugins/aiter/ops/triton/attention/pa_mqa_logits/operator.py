# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.attention.pa_mqa_logits.baseline import Fp8PagedMqaLogitsBaseline
from aklr.plugins.aiter.ops.triton.attention.pa_mqa_logits.initializer import Fp8PagedMqaLogitsInitializer
from aklr.plugins.aiter.ops.triton.attention.pa_mqa_logits.reference import Fp8PagedMqaLogitsReference

batch = Axis(name="batch", description="requests")
next_n = Axis(name="next_n", description="queries sharing a request's page table")
rows = Axis(name="rows", description="all query rows, batch times next_n")
n_heads = Axis(name="n_heads", description="indexer heads")
head_dim = Axis(name="head_dim", description="values per query head")
n_pages = Axis(name="n_pages", description="pages of packed keys and scales")
page_size = Axis(name="page_size", description="tokens per page")
kv_heads = Axis(name="kv_heads", description="shared key heads")
key_bytes = Axis(name="key_bytes", description="bytes per key including its scale")
max_blocks = Axis(name="max_blocks", description="pages per request")
max_seq_len = Axis(name="max_seq_len", description="logits per query row")
safe_chunks = Axis(name="safe_chunks", description="entries of the variable-context schedule")
n_ctas = Axis(name="n_ctas", description="workgroups of the persistent schedule")
cta_fields = Axis(name="cta_fields", description="values per persistent workgroup")


class _LogitsDefinition(Definition):
    """Match the packed cache by its bytes and a single length per request by its vector view."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        lens = call["context_lens"]
        if isinstance(lens, torch.Tensor) and lens.ndim == 2 and lens.shape[1] == 1:
            call["context_lens"] = lens.squeeze(1)
        cache = call["kv_cache"]
        if isinstance(cache, torch.Tensor) and cache.element_size() == 1 and cache.dtype != torch.uint8:
            call["kv_cache"] = cache.view(torch.uint8)
        return call


@aiter_op(
    target="fp8_paged_mqa_logits",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/triton/attention/pa_mqa_logits.py",
)
class Fp8PagedMqaLogits(Operator):
    """Paged FP8 indexer scores for decode and speculative verification."""

    name = "aiter.fp8_paged_mqa_logits@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _LogitsDefinition(
        description="Sum the per-head weighted ReLU of query-key products over preshuffled FP8 pages.",
        inputs={
            "q_fp8": Tensor(
                shape=(batch, next_n, n_heads, head_dim), dtypes=(torch.float8_e4m3fn,), description="queries"
            ),
            "kv_cache": Tensor(
                shape=(n_pages, page_size, kv_heads, key_bytes),
                dtypes=(torch.uint8,),
                description="each page's FP8 keys in 16 by 16 tiles followed by one FP32 scale per key",
            ),
            "weights": Tensor(shape=(rows, n_heads), dtypes=(torch.float32,), description="head weights"),
            "out_logits": Tensor(
                shape=(rows, max_seq_len), dtypes=(torch.float32,), description="indexer scores", mutable=True
            ),
            "context_lens": Tensor(
                shape=(batch,), dtypes=(torch.int32,), description="context length including all queries"
            ),
            "kv_indices": Tensor(
                shape=(batch, max_blocks), dtypes=(torch.int32,), description="page table per request"
            ),
            "max_model_len": Scalar(type=int, description="width of the logits buffer"),
            "Preshuffle": Scalar(type=bool, description="keys in tiled order", optional=True, default=False),
            "KVBlockSize": Scalar(type=int, description="tokens per page", optional=True, default=1),
            "ChunkK": Scalar(type=int, description="keys per chunk", optional=True, default=256),
            "TotalCuCount": Scalar(type=int, description="compute units", optional=True),
            "WavePerEU": Scalar(type=int, description="waves per execution unit", optional=True, default=2),
            "VarCtxSchedule": Tensor(
                shape=(safe_chunks,),
                dtypes=(torch.int32,),
                description="safe chunks per workgroup from the variable-context schedule",
                optional=True,
            ),
            "SplitKV": Scalar(type=int, description="parts per KV sequence", optional=True),
            "PersistentSchedule": Tensor(
                shape=(n_ctas, cta_fields),
                dtypes=(torch.int32,),
                description="row, chunk, chunk count and context length per persistent workgroup",
                optional=True,
            ),
        },
        outputs={},
    )
    reference = Fp8PagedMqaLogitsReference
    baseline = Fp8PagedMqaLogitsBaseline
    initializer = Fp8PagedMqaLogitsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if (
            not super().supports(call)
            or not call["Preshuffle"]
            or call["VarCtxSchedule"] is not None
            or call["PersistentSchedule"] is not None
        ):
            return False
        q = call["q_fp8"]
        requests, queries, heads, dim = q.shape
        pages, block, shared, width = call["kv_cache"].shape
        count, length = call["out_logits"].shape
        return (
            1 <= requests <= 65536
            and queries in (1, 5)
            and count == requests * queries
            and 1 <= heads <= 128
            and dim == 128
            and 1 <= pages <= 2**31
            and block == call["KVBlockSize"]
            and block in (16, 32, 64, 128, 256)
            and (shared, width) == (1, 132)
            and 1 <= length <= 2**20 + 4096
            and length == call["kv_indices"].shape[1] * block == call["max_model_len"]
            and all(
                t.device == q.device and t.is_contiguous() and t.data_ptr() % 16 == 0
                for t in call.values()
                if isinstance(t, torch.Tensor)
            )
        )
