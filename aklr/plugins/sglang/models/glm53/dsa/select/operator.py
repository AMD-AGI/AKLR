# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.glm53.dsa.layout import FP8, INDEX_DIM, PAGE, TOPK
from aklr.plugins.sglang.models.glm53.dsa.select.baseline import (
    Glm53DsaSelectPrefillBaseline,
    Glm53DsaSelectVerifyBaseline,
)
from aklr.plugins.sglang.models.glm53.dsa.select.initializer import (
    Glm53DsaSelectPrefillInitializer,
    Glm53DsaSelectVerifyInitializer,
)
from aklr.plugins.sglang.models.glm53.dsa.select.reference import (
    Glm53DsaSelectPrefillReference,
    Glm53DsaSelectVerifyReference,
)

F32 = (torch.float32,)
I32 = (torch.int32,)

rows = Axis(name="rows", description="tokens of the step, those of a request one after another")
index_heads = Axis(name="index_heads", description="query heads of the index: 32")
index_dim = Axis(name="index_dim", description="values of an index query and of an index key: 128")
index_pages = Axis(name="index_pages", description="pages of the index cache")
page_bytes = Axis(name="page_bytes", description="bytes of a page of 64 index keys: 64 * (index_dim + 4)")
max_pages = Axis(name="max_pages", description="pages of the longest context the server takes")
requests = Axis(name="requests", description="requests of the batch")
request_pages = Axis(name="request_pages", description="pages of the batch's longest context")
topk = Axis(name="topk", description="KV entries a row attends: 2048")

INDEX: dict[str, Tensor | Scalar] = {
    "index_query": Tensor(
        shape=(rows, index_heads, index_dim), dtypes=(FP8,), description="without its scales"
    ),
    "index_gates": Tensor(
        shape=(rows, index_heads), dtypes=F32, description="a head's weight times the scale of its query"
    ),
    "index_k_cache": Tensor(
        shape=(index_pages, page_bytes),
        dtypes=(torch.uint8,),
        description=(
            "the layer's index cache. A page has the FP8 values of its 64 keys in 16 x 16 tiles [key // 16,"
            " value // 16, key % 16, value % 16], then their fp32 scales"
        ),
    ),
}
SEQ_LENS: dict[str, Tensor | Scalar] = {
    "seq_lens": Tensor(shape=(rows,), dtypes=I32, description="the tokens a row sees, itself the last")
}
OUTPUTS = {
    "topk_indices": Tensor(
        shape=(rows, topk), dtypes=I32, description="a row's KV slots, then -1", mutable=True
    )
}
SELECTION = (
    "A row scores the keys of the first seq_lens tokens of its context. A key's score is the sum over the"
    " heads of index_gates * relu(index_query . key), times the key's scale. topk_indices has the KV slots of"
    " the 2048 highest scores, in any order; a row that sees fewer tokens has the slots of them all, then -1."
    " Token t of a context is in slot page * 64 + t % 64, page being entry t // 64 of the context's row of"
    " page_table"
)


class _Select(Operator):
    requires = {"sglang": "==1.0.0"}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the index cache is laid out as sglang lays it out."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["index_dim"] == INDEX_DIM and sizes["page_bytes"] == PAGE * (INDEX_DIM + 4)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        shape = (len(call["index_query"]), TOPK)
        return {"topk_indices": torch.empty(shape, dtype=torch.int32, device="meta")}


class Glm53DsaSelectVerify(_Select):
    """Which 2048 KV entries each row attends in verify and decode, in a layer of GLM-5.3's sparse attention
    that selects them itself.
    """

    name = "sglang.glm53_dsa_select_verify@1"
    definition = Definition(
        description=(
            "topk_indices = sglang's Indexer in verify and decode, from its queries on, with the step's keys"
            f" already written. {SELECTION}. The rows of a request have the same row of page_table, and each"
            " sees one token more than the one before. page_table holds anything past a context"
        ),
        inputs=INDEX
        | {"page_table": Tensor(shape=(rows, max_pages), dtypes=I32, description="a row's context, by pages")}
        | SEQ_LENS
        | {
            "rows_per_request": Scalar(
                type=int, description="1 in decode, speculative_num_draft_tokens in verify"
            )
        },
        outputs=OUTPUTS,
    )
    reference = Glm53DsaSelectVerifyReference
    baseline = Glm53DsaSelectVerifyBaseline
    initializer = Glm53DsaSelectVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As _Select's, and the rows are those of whole requests."""
        return super().supports(call) and len(call["seq_lens"]) % call["rows_per_request"] == 0


class Glm53DsaSelectPrefill(_Select):
    """As Glm53DsaSelectVerify, in a prefill."""

    name = "sglang.glm53_dsa_select_prefill@1"
    definition = Definition(
        description=(
            "topk_indices = sglang's Indexer in a prefill (_get_topk_ragged), from its queries on, with the"
            f" batch's keys already written. {SELECTION}, which is row row_to_request"
        ),
        inputs=INDEX
        | {
            "page_table": Tensor(
                shape=(requests, request_pages), dtypes=I32, description="a request's context, by pages"
            )
        }
        | SEQ_LENS
        | {"row_to_request": Tensor(shape=(rows,), dtypes=I32, description="a row's request")},
        outputs=OUTPUTS,
    )
    reference = Glm53DsaSelectPrefillReference
    baseline = Glm53DsaSelectPrefillBaseline
    initializer = Glm53DsaSelectPrefillInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """page_table by its dtype alone: the batch's longest context sizes it, and it picks no kernel."""
        return super().fingerprint(call | {"page_table": call["page_table"].dtype})
