# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


class Value(ABC):
    """What one axis or one input of a workload is."""

    def contains(self, other: "Value") -> bool:
        """Whether other, a call's value, is within this one: by default, equal to it."""
        return other == self

    @abstractmethod
    def to_json(self) -> dict[str, Any]: ...


@dataclass(frozen=True, kw_only=True)
class FixedValue(Value):
    """An axis of one size."""

    size: int

    def to_json(self) -> dict[str, Any]:
        return {"fixed": self.size}


@dataclass(frozen=True, kw_only=True)
class RangeValue(Value):
    """An axis of any size from min to max, both included."""

    min: int
    max: int

    def contains(self, other: Value) -> bool:
        return isinstance(other, FixedValue) and self.min <= other.size <= self.max

    def to_json(self) -> dict[str, Any]:
        return {"range": [self.min, self.max]}


@dataclass(frozen=True, kw_only=True)
class TensorValue(Value):
    """A tensor input of one dtype; None for one not passed."""

    dtype: torch.dtype | None

    def to_json(self) -> dict[str, Any]:
        return {"tensor": None if self.dtype is None else {"dtype": _encode(self.dtype)}}


@dataclass(frozen=True, kw_only=True)
class ScalarValue(Value):
    """A scalar input of one value."""

    value: Any

    def to_json(self) -> dict[str, Any]:
        return {"scalar": _encode(self.value)}


@dataclass(frozen=True, kw_only=True)
class Workload:
    """A set of an operator's calls: each axis a FixedValue or a RangeValue, each input a TensorValue or a
    ScalarValue. An axis or input not written may be anything. A workload not fixed in full names traces,
    which the operator's Initializer makes its test inputs from.
    """

    operator: str  # the operator's name
    axes: dict[str, Value]
    inputs: dict[str, Value]
    traces: list[str] = field(default_factory=list)  # files in the operator's directory

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operator": self.operator,
            "axes": {name: value.to_json() for name, value in self.axes.items()},
            "inputs": {name: value.to_json() for name, value in self.inputs.items()},
        }
        if self.traces:
            data["traces"] = list(self.traces)
        return data

    def contains(self, other: "Workload") -> bool:
        """Whether other, what a call reads as, is within this workload: every axis and input written
        here contains other's.
        """
        return other.operator == self.operator and all(
            name in theirs and value.contains(theirs[name])
            for ours, theirs in ((self.axes, other.axes), (self.inputs, other.inputs))
            for name, value in ours.items()
        )


def _encode(value: Any) -> Any:
    """A value as JSON holds it: a dtype's or an enum's name, a tuple as a list."""
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value
