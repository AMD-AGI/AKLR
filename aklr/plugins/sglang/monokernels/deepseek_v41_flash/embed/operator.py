# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.baseline import DeepseekV41EmbedBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.initializer import DeepseekV41EmbedInitializer
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.reference import (
    STREAMS,
    DeepseekV41EmbedReference,
)

rows = Axis(name="rows", description="tokens of the step, a row each")
vocab_rows = Axis(name="vocab_rows", description="this rank's rows of the vocabulary: 32320")
streams = Axis(name="streams", description="residual streams of a token (hc_mult): 4")
hidden = Axis(name="hidden", description="values of an embedding, and of a stream: 5120")


class DeepseekV41Embed(DistOperator):
    """The residual streams DeepSeek-V4.1-Flash's first layer is given, the target's or the draft model's."""

    name = "sglang.deepseek_v41_embed@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "DeepSeek-V4.1-Flash's token embedding on one rank, and the residual streams that start as it, as"
            " sglang's embed_tokens and hc_broadcast compute them: a row is the sum of each rank's lookup of"
            " the row's token in its rows of the vocabulary, zeros where another rank holds the token"
        ),
        inputs={
            "input_ids": Tensor(
                shape=(rows,),
                dtypes=(torch.int64, torch.int32),
                description="each row's token, the same on every rank, as sglang gives each the step's",
            ),
            "embed_weight": Tensor(
                shape=(vocab_rows, hidden),
                dtypes=(torch.bfloat16,),
                description=(
                    "this rank's rows of the table: rank r's are the vocabulary's from r * vocab_rows on"
                ),
            ),
        },
        outputs={
            "residual": Tensor(
                shape=(rows, streams, hidden),
                dtypes=(torch.bfloat16,),
                description="the streams, each the row's embedding; the same on every rank",
                mutable=True,
            ),
        },
    )
    reference = DeepseekV41EmbedReference
    baseline = DeepseekV41EmbedBaseline
    initializer = DeepseekV41EmbedInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        sizes, dtype = cls.axis_sizes(call), call["embed_weight"].dtype
        shape = (sizes["rows"], STREAMS, sizes["hidden"])
        return {"residual": torch.empty(shape, dtype=dtype, device="meta")}
