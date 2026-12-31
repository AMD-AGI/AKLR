# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.baseline import DeepseekV41EngramBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.initializer import DeepseekV41EngramInitializer
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.reference import DeepseekV41EngramReference

FP8 = (torch.float8_e4m3fn,)
BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
U8 = (torch.uint8,)
INT64 = (torch.int64,)

rows = Axis(name="rows", description="tokens of the step, a row each")
streams = Axis(name="streams", description="residual streams of a token (hc_mult): 4")
hidden = Axis(name="hidden", description="values of a stream: 5120")
hash_cols = Axis(name="hash_cols", description="entries of the table a row looks up: 24")
table_rows = Axis(name="table_rows", description="entries of the table this rank holds")
entry_cols = Axis(name="entry_cols", description="values of an entry: 256")
entry_blocks = Axis(name="entry_blocks", description="32-blocks of an entry: 8")
kv_cols = Axis(name="kv_cols", description="wkv's outputs: a key for each stream, then the value, 25600")
kv_blocks = Axis(name="kv_blocks", description="32-blocks of kv_cols")
looked_up = Axis(name="looked_up", description="wkv's inputs, a row's entries side by side: 6144")
looked_up_blocks = Axis(name="looked_up_blocks", description="32-blocks of looked_up")


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


class DeepseekV41Engram(DistOperator):
    """The Engram that stands before DeepSeek-V4.1-Flash's layers 1 and 14."""

    name = "sglang.deepseek_v41_engram@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "DeepSeek-V4.1-Flash's Engram on one rank of 4, as sglang v1.0.0 computes it in a decode or"
            " verify step with its table on the GPUs, and before it the sum the layer before left. That"
            " layer's MoE output, summed over the ranks, is added to the streams. A row's 24 entries of a"
            " table the ranks hold in parts, projected by wkv, are a key for each stream and one value;"
            " the value is added to stream s at sigmoid(sign(d) sqrt(max(|d|, 1e-6))), d = sum(x_s * q_s *"
            " k_s * key_s) / (rms(x_s) rms(key_s) sqrt(hidden)). An image's row keeps its streams"
        ),
        inputs={
            "mlp_out": Tensor(
                shape=(rows, hidden),
                dtypes=BF16,
                description=(
                    "this rank's part of the output of the layer before's MoE: the ranks' sum y is still to"
                    " be added, streams'[i] = post[i] * y + sum_j comb[j][i] * streams[j]"
                ),
            ),
            "residual": Tensor(
                shape=(rows, streams, hidden),
                dtypes=BF16,
                description=_every("the streams before that sum is added"),
            ),
            "post": Tensor(
                shape=(rows, streams), dtypes=FP32, description=_every("the sum's weight in each stream")
            ),
            "comb": Tensor(
                shape=(rows, streams, streams),
                dtypes=FP32,
                description=_every("comb[j][i], stream j's weight in stream i"),
            ),
            "hash_ids": Tensor(
                shape=(rows, hash_cols),
                dtypes=INT64,
                description=_every(
                    "the entries each row looks up, by their rows of the whole table. The ranks hold as many"
                    " columns' entries each, in turn. The rows may lie apart, as sglang keeps those of its"
                    " Engram layers side by side"
                ),
            ),
            "table_weight": Tensor(
                shape=(table_rows, entry_cols), dtypes=FP8, description="this rank's rows of the table"
            ),
            "table_codes": Tensor(
                shape=(table_rows, entry_blocks),
                dtypes=U8,
                description=(
                    "their scale code per 32 values: a scale is 2 ** (code - 127). sglang holds them as e8m0,"
                    " of which these are the bytes: torch.compile takes no op with an input of that type"
                ),
            ),
            "row_start": Scalar(type=int, description="the whole table's row that is this rank's first"),
            "wkv_weight": Tensor(
                shape=(kv_cols, looked_up),
                dtypes=FP8,
                description=_every(
                    "wkv's fp8 weight, row by row or, with shuffled, in the 16 x 16 tiles of aiter's shuffle"
                ),
            ),
            "wkv_codes": Tensor(
                shape=(kv_blocks, looked_up_blocks),
                dtypes=U8,
                description=_every("its scale code per 32 x 32 block: a scale is 2 ** (code - 127)"),
            ),
            "q_weight": Tensor(
                shape=(streams, hidden), dtypes=BF16, description=_every("weighs the streams in the gate")
            ),
            "k_weight": Tensor(
                shape=(streams, hidden), dtypes=BF16, description=_every("weighs the keys in the gate")
            ),
            "input_ids": Tensor(shape=(rows,), dtypes=INT64, description=_every("each row's token")),
            "shuffled": Scalar(
                type=bool,
                description="whether sglang keeps wkv's weight in the 16 x 16 tiles of aiter's shuffle",
            ),
            "image_token_id": Scalar(
                type=int, description="the token of an image's rows; none has it where None", optional=True
            ),
        },
        outputs={
            "residual_new": Tensor(
                shape=(rows, streams, hidden),
                dtypes=BF16,
                description="the streams with the gated value added, the same on every rank",
                mutable=True,
            ),
        },
    )
    reference = DeepseekV41EngramReference
    baseline = DeepseekV41EngramBaseline
    initializer = DeepseekV41EngramInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """Which part of the table a rank holds, and how large a part, does not pick a kernel."""
        table = {name: call[name].dtype for name in ("table_weight", "table_codes")}
        return super().fingerprint(call | table | {"row_start": None})
