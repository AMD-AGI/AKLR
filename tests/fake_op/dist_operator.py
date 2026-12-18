# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A made-up operator several GPUs compute together, for the tests: y = the sum of every GPU's x."""

import torch
import torch.distributed as dist

from aklr.core.operator import (
    Axis,
    Definition,
    DistBaseline,
    DistOperator,
    DistReference,
    Initializer,
    Tensor,
)
from aklr.core.operator.criteria import FP32_TOLERANCE

F32 = (torch.float32,)
m = Axis(name="m", description="rows")
k = Axis(name="k", description="columns")


class AllSumReference(DistReference):
    """Every GPU's x gathered here and summed in the order of the ranks. It runs only between its setup and
    its teardown.
    """

    criteria = {"y": {torch.float32: FP32_TOLERANCE}}
    ready = False

    @classmethod
    def setup(cls):
        cls.ready = True

    @classmethod
    def teardown(cls):
        cls.ready = False

    def run(self, x):
        assert self.ready
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x)
        return torch.stack(parts).sum(dim=0)


class AllSumBaseline(DistBaseline):
    """torch.distributed's all_reduce, 3 times the work it need be, so a kernel can be faster. It runs only
    between its setup and its teardown.
    """

    ready = False

    @classmethod
    def setup(cls):
        cls.ready = True

    @classmethod
    def teardown(cls):
        cls.ready = False

    def run(self, x):
        assert self.ready
        for _ in range(3):
            y = x.clone()
            dist.all_reduce(y)
        return y


class AllSumInitializer(Initializer):
    """Each rank its own x: the seed, and the rank."""

    def generate(self, workload, seed):
        return super().generate(workload, seed + (dist.get_rank() if dist.is_initialized() else 0))


class AllSum(DistOperator):
    name = "fake.all_sum@1"
    requires: dict[str, str] = {}
    definition = Definition(
        description="y = the sum of x over the GPUs computing the call",
        inputs={"x": Tensor(shape=(m, k), dtypes=F32, description="this GPU's x")},
        outputs={"y": Tensor(shape=(m, k), dtypes=F32, description="the sum", mutable=True)},
    )
    reference = AllSumReference
    baseline = AllSumBaseline
    initializer = AllSumInitializer
