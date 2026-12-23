# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_prefill.baseline import (
    Qwen38QsaSelectPrefillBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_prefill.initializer import (
    Qwen38QsaSelectPrefillInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_prefill.reference import (
    Qwen38QsaSelectPrefillReference,
)

BF16 = (torch.bfloat16,)
INT32 = (torch.int32,)

rows = Axis(name="rows", description="new tokens of the batch, its requests' one after the other")
heads = Axis(name="heads", description="the indexer's query heads")
keys = Axis(
    name="keys", description="complete blocks of tokens of the batch, its requests' one after the other"
)
one = Axis(name="one", description="1: the indexer's key heads")
dim = Axis(name="dim", description="values of a head")
width = Axis(name="width", description="room in a row's list of tokens: token_topk + compress_ratio - 1")


class Qwen38QsaSelectPrefill(Operator):
    """The tokens each new token of a prefill attends to in a Qwen3.8-Flash-Next sparse attention layer:
    QSAIndexer.select_prefill_tokens.
    """

    name = "sglang.qwen38_qsa_select_prefill@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "sglang's QSAIndexer.select_prefill_tokens: row r scores the keys row_starts[r] to row_ends[r] -"
            " 1, a key a block of compress_ratio tokens of its request, by the sum over the heads h of"
            " relu(q[r, h] @ key), and takes the token_topk / compress_ratio blocks of the highest scores,"
            " all of them where it has no more. Its list is the taken blocks' tokens, block by block in any"
            " order, a block b's compress_ratio * b and those after it; then the tokens after its last"
            " complete block up to its own, query_positions[r]; then -1"
        ),
        inputs={
            "q": Tensor(
                shape=(rows, heads, dim), dtypes=BF16, description="index queries, normalized and rotated"
            ),
            "compressed_keys": Tensor(
                shape=(keys, one, dim), dtypes=BF16, description="index keys, normalized and rotated"
            ),
            "row_starts": Tensor(shape=(rows,), dtypes=INT32, description="the first key of a row's request"),
            "row_ends": Tensor(
                shape=(rows,), dtypes=INT32, description="one past the last block complete at a row's token"
            ),
            "query_positions": Tensor(
                shape=(rows,), dtypes=(torch.int64, torch.int32), description="a row's token in its request"
            ),
            "sequence_lengths_for_rows": Tensor(
                shape=(rows,), dtypes=INT32, description="the tokens of a row's request"
            ),
            "max_row_keys": Scalar(type=int, description="the keys of the longest request: no row has more"),
            "token_topk": Scalar(type=int, description="QSAIndexer.token_topk: tokens in the taken blocks"),
            "compress_ratio": Scalar(type=int, description="QSAIndexer.compress_ratio: tokens of a block"),
        },
        outputs={
            "output": Tensor(
                shape=(rows, width), dtypes=INT32, description="a row's tokens, then -1", mutable=True
            )
        },
    )

    reference = Qwen38QsaSelectPrefillReference
    baseline = Qwen38QsaSelectPrefillBaseline
    initializer = Qwen38QsaSelectPrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: one key head, whole blocks in token_topk, and some keys."""
        return (
            super().supports(call)
            and cls.axis_sizes(call)["one"] == 1
            and call["token_topk"] % call["compress_ratio"] == 0
            and cls.axis_sizes(call)["keys"] > 0
        )

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """max_row_keys changes with every batch and picks no kernel."""
        return super().fingerprint(call | {"max_row_keys": None})

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        shape = (call["q"].shape[0], call["token_topk"] + call["compress_ratio"] - 1)
        return {"output": torch.empty(shape, dtype=torch.int32, device="meta")}
