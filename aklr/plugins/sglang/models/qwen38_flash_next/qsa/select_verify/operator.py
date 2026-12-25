# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_verify.baseline import (
    Qwen38QsaSelectVerifyBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_verify.initializer import (
    Qwen38QsaSelectVerifyInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_verify.reference import (
    Qwen38QsaSelectVerifyReference,
)

BF16 = (torch.bfloat16,)
I32 = (torch.int32,)

m = Axis(name="m", description="rows: the tokens a verify step checks, those of a request one after another")
h = Axis(name="h", description="index query heads")
d = Axis(name="d", description="index head size")
pages = Axis(name="pages", description="pages of the index's pool")
page = Axis(name="page", description="blocks a page: a KV page's tokens / 4")
kv = Axis(name="kv", description="index key heads: 1")
table = Axis(name="table", description="pages of the longest context the server takes")
topk = Axis(name="topk", description="blocks selected a row: block_topk")


class Qwen38QsaSelectVerify(Operator):
    """The selection of a Qwen3.8-Flash-Next sparse attention layer in a step of speculative verify: which 512
    blocks of 4 tokens of its request's context each row attends.
    """

    name = "sglang.qwen38_qsa_select_verify@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "blocks = QSAIndexer.select_decode_tokens(index_query, index_keys, page_table, block_counts, ...,"
            " defer_expansion=True) of sglang: row r's candidates are the first block_counts[r] blocks of its"
            " context, block b's key index_keys[page_table[r, b // page], b % page]; a block's score is the"
            " sum over the heads of relu(index_query[r, head] . key); blocks[r] holds the block_topk"
            " candidates of the highest scores, or every candidate of a row with no more than these, in any"
            " order, then -1. A row a graph is padded with has no candidate. page_table past a row's"
            " candidates holds pages of other requests"
        ),
        inputs={
            "index_query": Tensor(shape=(m, h, d), dtypes=BF16, description="normalized and rotated"),
            "index_keys": Tensor(
                shape=(pages, page, kv, d),
                dtypes=BF16,
                description="the layer's pool of index keys, normalized and rotated, one a block",
            ),
            "page_table": Tensor(
                shape=(m, table), dtypes=I32, description="the pages of a row's context, in its order"
            ),
            "block_counts": Tensor(
                shape=(m,),
                dtypes=I32,
                description="whole blocks of a row's context, the row's token included",
            ),
            "block_topk": Scalar(type=int, description="blocks selected a row", values=(512,)),
        },
        outputs={
            "blocks": Tensor(
                shape=(m, topk), dtypes=I32, description="the blocks selected, then -1", mutable=True
            )
        },
    )

    reference = Qwen38QsaSelectVerifyReference
    baseline = Qwen38QsaSelectVerifyBaseline
    initializer = Qwen38QsaSelectVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and one index key a block."""
        return super().supports(call) and call["index_keys"].shape[2] == 1

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["index_query"].shape[0]
        return {"blocks": torch.empty((rows, call["block_topk"]), dtype=torch.int32, device="meta")}
