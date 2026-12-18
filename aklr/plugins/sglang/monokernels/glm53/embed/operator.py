# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.sglang.monokernels.glm53.embed.baseline import Glm53EmbedBaseline
from aklr.plugins.sglang.monokernels.glm53.embed.initializer import Glm53EmbedInitializer
from aklr.plugins.sglang.monokernels.glm53.embed.reference import Glm53EmbedReference

rows = Axis(name="rows", description="tokens of the step, a row each")
vocab_rows = Axis(name="vocab_rows", description="this rank's rows of the vocabulary")
d_model = Axis(name="d_model", description="values of an embedding")


class Glm53Embed(DistOperator):
    """GLM-5.3's token embedding."""

    name = "sglang.glm53_embed@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "GLM-5.3's token embedding on one rank, as sglang's embed_tokens computes it: a row is the sum of"
            " each rank's lookup of the row's token in its rows of the vocabulary, zeros where another rank"
            " holds the token"
        ),
        inputs={
            "input_ids": Tensor(
                shape=(rows,),
                dtypes=(torch.int64, torch.int32),
                description="each row's token, the same on every rank, as sglang gives each the step's",
            ),
            "embed_weight": Tensor(
                shape=(vocab_rows, d_model),
                dtypes=(torch.bfloat16,),
                description=(
                    "this rank's rows of the table: rank r's are the vocabulary's from r * vocab_rows on"
                ),
            ),
        },
        outputs={
            "embeddings": Tensor(
                shape=(rows, d_model),
                dtypes=(torch.bfloat16,),
                description="each row's embedding",
                mutable=True,
            ),
        },
    )
    reference = Glm53EmbedReference
    baseline = Glm53EmbedBaseline
    initializer = Glm53EmbedInitializer
