# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.rms_norm_tp.baseline import TPBaseline
from aklr.plugins.vllm.custom_ops.rms_norm_tp.initializer import TPInitializer
from aklr.plugins.vllm.custom_ops.rms_norm_tp.reference import TPReference

rows = Axis(name="rows", description="token rows")
hidden = Axis(name="hidden", description="features per rank")


class MiniMaxText01RMSNormTP(DistOperator):
    """Normalize a row across equally wide tensor-parallel shards."""

    name = "vllm.minimax_text01_rms_norm_tp@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description="RMSNorm over all TP shards followed by the local scale in float32.",
        inputs={
            "x": Tensor(shape=(rows, hidden), dtypes=(torch.bfloat16,), description="local input"),
            "weight": Tensor(shape=(hidden,), dtypes=(torch.bfloat16,), description="local scale"),
            "variance_epsilon": Scalar(type=float, description="RMS stabilization"),
            "tp_world": Scalar(type=int, description="TP world size"),
        },
        outputs={
            "out": Tensor(
                shape=(rows, hidden),
                dtypes=(torch.bfloat16,),
                description="local normalized output",
                mutable=True,
            ),
        },
    )
    baseline = TPBaseline
    reference = TPReference
    initializer = TPInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and cls.axis_sizes(call)["ranks"] == call["tp_world"]
