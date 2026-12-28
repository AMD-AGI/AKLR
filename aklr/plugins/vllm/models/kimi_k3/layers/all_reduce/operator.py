# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.all_reduce.baseline import KimiK3AllReduceBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.all_reduce.initializer import KimiK3AllReduceInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.all_reduce.reference import KimiK3AllReduceReference
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="rows of the step")
width = Axis(name="width", description="7168 for the hidden rows, 3584 for the routed experts' latent")


class KimiK3AllReduce(DistOperator):
    """The all-reduces of Kimi-K3's latent MoE in a long prefill step: of the routed experts' output and of
    the MoE's.
    """

    name = "vllm.kimi_k3_all_reduce@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = the sum of every rank's partial in float32 in the ranks' order, rounded to bf16 once, the"
            " same bits on every rank. This is vLLM's tensor_model_parallel_all_reduce"
            " (vllm/distributed/communication_op.py)"
        ),
        inputs={
            "partial": Tensor(
                shape=(m, width), dtypes=(torch.bfloat16,), description="this rank's part of the sum"
            )
        },
        outputs={
            "out": Tensor(shape=(m, width), dtypes=(torch.bfloat16,), description="the sum", mutable=True)
        },
    )

    reference = KimiK3AllReduceReference
    baseline = KimiK3AllReduceBaseline
    initializer = KimiK3AllReduceInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)
