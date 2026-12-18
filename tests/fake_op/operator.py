# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A made-up operator for the tests: y = a + b, negated where negate. kernels.py makes its kernels."""

import torch

from aklr.core.operator import Axis, Baseline, Definition, Initializer, Operator, Reference, Scalar, Tensor
from aklr.core.operator.criteria import FP32_TOLERANCE

F32 = (torch.float32,)
m = Axis(name="m", description="rows")
k = Axis(name="k", description="columns")


class SumReference(Reference):
    criteria = {"y": {torch.float32: FP32_TOLERANCE}}

    def run(self, a, b, negate=False):
        return -(a + b) if negate else a + b


class SumBaseline(Baseline):
    """Right, and 8 times the work it need be, so a kernel can be faster."""

    def run(self, a, b, negate=False):
        for _ in range(8):
            y = a + b
        return -y if negate else y


class Sum(Operator):
    name = "fake.sum@1"
    requires: dict[str, str] = {}
    definition = Definition(
        description="y = a + b, negated where negate",
        inputs={
            "a": Tensor(shape=(m, k), dtypes=F32, description="a"),
            "b": Tensor(shape=(m, k), dtypes=F32, description="b"),
            "negate": Scalar(type=bool, description="whether y is -(a + b)", optional=True, default=False),
        },
        outputs={"y": Tensor(shape=(m, k), dtypes=F32, description="the sum", mutable=True)},
    )
    reference = SumReference
    baseline = SumBaseline
    initializer = Initializer
