# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator.criteria import Criterion
from aklr.core.operator.utils import Hashed


@dataclass(frozen=True, kw_only=True)
class Correctness:
    """What check finds, by name."""

    metrics: dict[str, float]
    failures: dict[str, str]

    @property
    def passed(self) -> bool:
        return not self.failures


class Reference(Hashed, ABC):
    """The right answer of an operator, and the check of a kernel's tensors against it."""

    criteria: dict[str, dict[torch.dtype, Criterion]]  # by a tensor's name, then its dtype

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Called as the operator's function is, on its own copy of the inputs: it returns what the
        function returns and writes the inputs the function writes.
        """

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Each tensor in criteria, the kernel's against the reference's. actual and expected hold every
        input and output by name, after the kernel and the reference ran. Two Nones are right.
        """
        metrics: dict[str, float] = {}
        failures: dict[str, str] = {}
        for name, by_dtype in self.criteria.items():
            if name not in expected:
                raise KeyError(f"{name}: not an input or output")
            if actual[name] is None or expected[name] is None:
                if actual[name] is not expected[name]:
                    failures[name] = (
                        f"{type(actual[name]).__name__}, expected {type(expected[name]).__name__}"
                    )
                continue
            dtype = expected[name].dtype
            if dtype not in by_dtype:
                raise KeyError(f"{name}: no criterion for {dtype}")
            value, failure = by_dtype[dtype].compare(actual[name], expected[name])
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)


class DistReference(Reference):
    """The right answer of a DistOperator. run is called in each rank's process, every rank at once, between
    setup and teardown, in torch.distributed's group of the ranks: it reaches the other ranks' inputs by it.
    """

    @classmethod
    def setup(cls) -> None:
        """Before a process's first call: what the reference needs beyond the group. Nothing by default."""

    @classmethod
    def teardown(cls) -> None:
        """After a process's last call: undoes setup."""
