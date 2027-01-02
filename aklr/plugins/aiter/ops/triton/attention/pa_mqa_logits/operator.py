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
rows = Axis(name="rows", description="logits rows, at least batch times next_n")
n_heads = Axis(name="n_heads", description="indexer heads")
head_dim = Axis(name="head_dim", description="values per query head")
n_pages = Axis(name="n_pages", description="pages of keys and scales")
page_size = Axis(name="page_size", description="tokens per page")
kv_heads = Axis(name="kv_heads", description="shared key heads")
key_bytes = Axis(name="key_bytes", description="bytes per key, its scale and any padding")
max_blocks = Axis(name="max_blocks", description="pages per request")
max_seq_len = Axis(name="max_seq_len", description="logits buffer width, at least max_model_len")
safe_chunks = Axis(name="safe_chunks", description="entries of the variable-context schedule")
n_ctas = Axis(name="n_ctas", description="workgroups of the persistent schedule")
cta_fields = Axis(name="cta_fields", description="values per persistent workgroup")

SCHEDULE_FIELDS = 4


def _power_of_two(value: int) -> bool:
    return value >= 1 and value == 1 << (int(value).bit_length() - 1)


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
        description="Sum the per-head weighted ReLU of query-key products over paged FP8 keys.",
        inputs={
            "q_fp8": Tensor(
                shape=(batch, next_n, n_heads, head_dim), dtypes=(torch.float8_e4m3fn,), description="queries"
            ),
            "kv_cache": Tensor(
                shape=(n_pages, page_size, kv_heads, key_bytes),
                dtypes=(torch.uint8,),
                description="each page's FP8 keys, tiled if preshuffled, followed by one FP32 scale per key",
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
                description="aiter's split of the work: a query row, its first chunk, its chunks and its"
                " context length per workgroup, the lengths those of context_lens. A kernel with a split of"
                " its own may ignore it",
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
        """The calls aiter gets right on gfx950: within its kernels' layouts, their limits of 2**20 elements
        per tile and of local memory, the queries a preshuffled chunk can mask, and 32-bit offsets into the
        queries, weights, lengths and page table. The tensors must also be contiguous on one device, as the
        kernels here take their pointers alone, and the cache 16-byte aligned: aiter views its scales as
        FP32, and the fingerprint knows no finer alignment.
        """
        if not super().supports(call) or call["VarCtxSchedule"] is not None:
            return False
        q, cache, weights = call["q_fp8"], call["kv_cache"], call["weights"]
        requests, queries, heads, dim = q.shape
        block, width = cache.shape[1], cache.shape[3]
        count, length = call["out_logits"].shape
        chunk, splits, schedule = call["ChunkK"], call["SplitKV"], call["PersistentSchedule"]
        tensors = [t for t in call.values() if isinstance(t, torch.Tensor)]
        return (
            (requests * queries >= 1 or splits is not None)
            and (splits is None or splits >= 1)
            and (
                schedule is None
                or (
                    schedule.shape[1] == SCHEDULE_FIELDS
                    and len(schedule) >= requests * queries >= 1
                    and len(schedule) % queries == 0
                )
            )
            and (call["WavePerEU"] is not None or splits is not None)
            and count >= requests * queries
            and _power_of_two(heads)
            and _power_of_two(dim)
            and 16 <= dim <= 1024
            and 4096 <= heads * dim <= 2**20
            and block == call["KVBlockSize"]
            and block >= 1
            and chunk is not None
            and _power_of_two(chunk)
            and (chunk % block == 0 or block % chunk == 0)
            and width >= dim + 4
            and block * width % 4 == 0
            and call["max_model_len"] <= length
            and (
                (block % 16 == 0 or block == 8)
                and chunk >= 128
                and chunk * dim <= 2**21
                and heads * chunk <= 2**21
                and queries <= chunk + 2 - (block if chunk // 2 % block == 0 else 0)
                if call["Preshuffle"]
                else 4096 <= chunk * dim <= 2**17 and heads * chunk <= 2**20
            )
            and all(t.device == q.device and t.is_contiguous() for t in tensors)
            and cache.data_ptr() % 16 == 0
            and all(
                t.numel() * t.element_size() < 2**31
                for t in (q, weights, call["context_lens"], call["kv_indices"])
            )
        )
