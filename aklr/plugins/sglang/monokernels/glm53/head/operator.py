# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.sglang.monokernels.glm53.head.baseline import Glm53HeadBaseline
from aklr.plugins.sglang.monokernels.glm53.head.initializer import Glm53HeadInitializer
from aklr.plugins.sglang.monokernels.glm53.head.reference import Glm53HeadReference

rows = Axis(name="rows", description="tokens of the step, a row each")
d_model = Axis(name="d_model", description="values of a hidden state")
vocab_rows = Axis(name="vocab_rows", description="this rank's rows of the vocabulary")
vocab = Axis(name="vocab", description="the vocabulary: every rank's rows")


class Glm53Head(DistOperator):
    """GLM-5.3's output layer: the logits of hidden states."""

    name = "sglang.glm53_head@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "GLM-5.3's output layer on one rank, as sglang's LogitsProcessor._get_logits computes it at TP >"
            " 1 without DP attention: the columns of logits from r * vocab_rows on are rank r's hidden_states"
            " times its lm_head_weight transposed, the sums rounded to bf16; every rank's are gathered, and"
            " widened to float32. The final norm before it is not part of it"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(rows, d_model),
                dtypes=(torch.bfloat16,),
                description="the final norm's output, each row's; a server's ranks each hold the step's",
            ),
            "lm_head_weight": Tensor(
                shape=(vocab_rows, d_model),
                dtypes=(torch.bfloat16,),
                description=(
                    "this rank's rows of the LM head: rank r's, the vocabulary's from r * vocab_rows on"
                ),
            ),
        },
        outputs={
            "logits": Tensor(
                shape=(rows, vocab),
                dtypes=(torch.float32,),
                description="each row's logits over the vocabulary, the same on every rank",
                mutable=True,
            ),
        },
    )
    reference = Glm53HeadReference
    baseline = Glm53HeadBaseline
    initializer = Glm53HeadInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """vocab is no input's axis: it is every rank's vocab_rows."""
        sizes = cls.axis_sizes(call)
        shape = (sizes["rows"], sizes["ranks"] * sizes["vocab_rows"])
        return {"logits": torch.empty(shape, dtype=torch.float32, device="meta")}
