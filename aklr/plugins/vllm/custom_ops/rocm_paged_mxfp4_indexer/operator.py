# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.rocm_paged_mxfp4_indexer.baseline import Mxfp4IndexerBaseline
from aklr.plugins.vllm.custom_ops.rocm_paged_mxfp4_indexer.initializer import Mxfp4IndexerInitializer
from aklr.plugins.vllm.custom_ops.rocm_paged_mxfp4_indexer.reference import Mxfp4IndexerReference

rows = Axis(name="rows", description="decode rows including graph padding")
heads = Axis(name="heads", description="query heads")
packed = Axis(name="packed", description="two E2M1 values per byte")
pages = Axis(name="pages", description="physical K pages")
entries = Axis(name="entries", description="compressed keys per page")
width = Axis(name="width", description="bytes per key including four E8M0 scales")
cols = Axis(name="cols", description="logical pages per request")
topk = Axis(name="topk", description="positions selected per row")
pool = Axis(name="pool", description="candidate blocks selected per row")


class RocmSparseAttnIndexer(Operator):
    """Dense MXFP4 decode on gfx950, with optional publication of 8-key block candidates."""

    name = "vllm.rocm_sparse_attn_indexer@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "RocmSparseAttnIndexer.forward_hip, single-rank static schedule, one query per request."
            " K is already inserted. Write top positions of sum_h weight_h * relu(Q_h @ K.T) into"
            " the active buffer slice, -1 for padding. A source also publishes block maxima indices"
            " with the final visible block mandatory. The caller returns its original full buffer."
        ),
        inputs={
            "q_values": Tensor(
                shape=(rows, heads, packed), dtypes=(torch.uint8,), description="packed MXFP4 queries"
            ),
            "q_scale": Tensor(
                shape=(rows, heads), dtypes=(torch.int32,), description="four E8M0 bytes per head"
            ),
            "weights": Tensor(
                shape=(rows, heads), dtypes=(torch.float32,), description="scaled head weights"
            ),
            "kv_cache": Tensor(
                shape=(pages, entries, width),
                dtypes=(torch.uint8,),
                description="shuffled K pages, values then scales",
            ),
            "block_table": Tensor(
                shape=(rows, cols), dtypes=(torch.int32,), description="physical pages in logical order"
            ),
            "seq_lens": Tensor(
                shape=(rows,), dtypes=(torch.int32,), description="visible compressed keys per row"
            ),
            "topk_indices": Tensor(
                shape=(rows, topk), dtypes=(torch.int32,), description="logical key indices", mutable=True
            ),
            "max_model_len": Scalar(type=int, description="logits width in compressed positions"),
            "compress_ratio": Scalar(type=int, values=(1, 2), description="tokens per stored key"),
            "candidate_blocks": Tensor(
                shape=(rows, pool),
                dtypes=(torch.int32,),
                optional=True,
                mutable=True,
                description="source layer's block indices",
            ),
            "block_ends": Tensor(
                shape=(rows,), dtypes=(torch.int32,), optional=True, description="visible block count per row"
            ),
        },
        outputs={},
    )
    reference = Mxfp4IndexerReference
    initializer = Mxfp4IndexerInitializer
    baseline = Mxfp4IndexerBaseline

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        cache = call["kv_cache"]
        candidates = call["candidate_blocks"]
        if (candidates is None) != (call["block_ends"] is None):
            return False
        if candidates is not None and (call["compress_ratio"] != 1 or candidates.stride(1) != 1):
            return False
        # aiter 0.1.30.post2 uses no dynamic schedule below four rows.
        q = call["q_values"]
        return (
            0 < q.shape[0] < 4
            and q.shape[1:] == (32, 64)
            and cache.shape[1] in (32, 64, 128)
            and cache.shape[2] == 68
            and cache.stride()[1:] == (68, 1)
            and cache.stride(0) >= cache.shape[1] * 68
            and call["max_model_len"] >= call["topk_indices"].shape[1] > 0
            and all(
                call[key].stride(-1) == 1
                for key in ("q_values", "q_scale", "weights", "block_table", "seq_lens", "topk_indices")
            )
        )
