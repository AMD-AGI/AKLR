# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.sampling.baseline import ArgmaxBaseline
from aklr.plugins.sglang.kernels.sampling.initializer import ArgmaxInitializer
from aklr.plugins.sglang.kernels.sampling.reference import ArgmaxReference

rows = Axis(name="rows", description="tokens to pick, a row of logits each")
vocab = Axis(name="vocab", description="tokens of the vocabulary")


@sgl_kernel(target="sglang.kernels.ops.sampling.argmax", version="==1.0.0")
class Argmax(Operator):
    """sglang's argmax, the greedy pick of its sampler and of its speculative decoding."""

    name = "sglang.argmax@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "Each row's index of its greatest value, the lowest where several are equal, as torch.argmax has"
            " it on AMD GPUs: a NaN is greater than any number, and -0.0 equals 0.0. Of what sglang's takes"
            " (any dtype and number of axes) only rows of fp32 are taken"
        ),
        inputs={
            "logits": Tensor(shape=(rows, vocab), dtypes=(torch.float32,), description="the rows' logits")
        },
        outputs={
            "tokens": Tensor(
                shape=(rows,), dtypes=(torch.int64,), description="the token picked by a row", mutable=True
            )
        },
    )

    reference = ArgmaxReference
    baseline = ArgmaxBaseline
    initializer = ArgmaxInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and a row's logits are side by side. The rows may lie apart."""
        return super().supports(call) and call["logits"].stride(1) == 1
