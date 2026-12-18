# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.glm53.nextn_entry.baseline import Glm53NextnEntryBaseline
from aklr.plugins.sglang.monokernels.glm53.nextn_entry.initializer import Glm53NextnEntryInitializer
from aklr.plugins.sglang.monokernels.glm53.nextn_entry.reference import Glm53NextnEntryReference

BF16 = (torch.bfloat16,)

rows = Axis(name="rows", description="tokens of the draft step, a row each")
vocab_rows = Axis(name="vocab_rows", description="this rank's rows of the vocabulary")
d_model = Axis(name="d_model", description="values of an embedding or a hidden state")
eh_cols = Axis(name="eh_cols", description="eh_proj's input: a row's normalized embedding, then hidden state")


class Glm53NextnEntry(DistOperator):
    """The input of the layer of GLM-5.3's draft model."""

    name = "sglang.glm53_nextn_entry@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "The input of GLM-5.3's draft (NextN) layer on one rank, as sglang's DeepseekModelNextN.forward"
            " computes it before its decoder layer: eh_proj(enorm(e) | hnorm(hidden_states)), e each row's"
            " token embedding from embed_tokens, which the ranks hold in parts. enorm and hnorm are RMSNorms,"
            " eh_proj a linear without bias, whole on every rank: no rank's result is summed with another's"
        ),
        inputs={
            "input_ids": Tensor(
                shape=(rows,),
                dtypes=(torch.int64, torch.int32),
                description="each row's token, the same on every rank, as sglang gives each the step's",
            ),
            "hidden_states": Tensor(
                shape=(rows, d_model),
                dtypes=BF16,
                description=(
                    "each row's hidden state of the step before, the target's or the draft's, the same on"
                    " every rank"
                ),
            ),
            "embed_weight": Tensor(
                shape=(vocab_rows, d_model),
                dtypes=BF16,
                description=(
                    "this rank's rows of the table, the target's, which the draft shares: rank r's are the"
                    " vocabulary's from r * vocab_rows on"
                ),
            ),
            "enorm_weight": Tensor(
                shape=(d_model,), dtypes=BF16, description="enorm's weight, the same on every rank"
            ),
            "hnorm_weight": Tensor(
                shape=(d_model,), dtypes=BF16, description="hnorm's weight, the same on every rank"
            ),
            "eh_proj_weight": Tensor(
                shape=(d_model, eh_cols),
                dtypes=BF16,
                description="eh_proj's weight, as nn.Linear holds it, whole and the same on every rank",
            ),
            "eps": Scalar(type=float, description="enorm's and hnorm's epsilon"),
        },
        outputs={
            "out": Tensor(
                shape=(rows, d_model),
                dtypes=BF16,
                description="each row's input of the draft's decoder layer",
                mutable=True,
            ),
        },
    )
    reference = Glm53NextnEntryReference
    baseline = Glm53NextnEntryBaseline
    initializer = Glm53NextnEntryInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As the definition allows, and eh_proj's input is two rows of d_model side by side."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["eh_cols"] == 2 * sizes["d_model"]
