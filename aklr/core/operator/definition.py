# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, kw_only=True)
class Axis:
    """A named axis of tensor shapes."""

    name: str
    description: str


@dataclass(frozen=True, kw_only=True)
class Tensor:
    """A tensor input or output."""

    shape: tuple[Axis, ...]
    dtypes: tuple[torch.dtype, ...]
    description: str
    optional: bool = False  # may be None: an input left out, an output not computed
    mutable: bool = False  # the function changes it: every output, and an input it writes into


@dataclass(frozen=True, kw_only=True)
class Scalar:
    """A single non-tensor input: an int, float, bool, str, torch.dtype or enum."""

    type: type
    values: tuple = ()  # empty: any value
    description: str
    optional: bool = False
    default: object = None

    @property
    def nullable(self) -> bool:
        """Whether it may be None: left out it is its default, so None is given only where that is it."""
        return self.optional and self.default is None


@dataclass(frozen=True, kw_only=True)
class Definition:
    """The interface of an operator, written as the engine's function is: inputs are its parameters
    in order, outputs what it returns in order. An input the function writes into and returns, such as
    out, is named in both.
    """

    description: str
    inputs: dict[str, Tensor | Scalar]
    outputs: dict[str, Tensor]

    def __post_init__(self) -> None:
        axes: dict[str, Axis] = {}
        for arg in (*self.inputs.values(), *self.outputs.values()):
            if isinstance(arg, Tensor):
                for axis in arg.shape:
                    if axis.name in axes and axes[axis.name] != axis:
                        raise ValueError(f"two different axes are named {axis.name!r}")
                    axes[axis.name] = axis
        for name, output in self.outputs.items():
            if not output.mutable:
                raise ValueError(f"output {name!r} must be mutable, as every output is")
            given = self.inputs.get(name)
            if given is None:
                continue
            if not isinstance(given, Tensor) or given.shape != output.shape or given.dtypes != output.dtypes:
                raise ValueError(f"input and output {name!r} must be tensors of the same shape and dtypes")
            if not given.mutable:
                raise ValueError(f"input {name!r} is returned as an output, so it must be mutable")

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """A call's inputs by name, in the order of inputs, each input left out at its default (a tensor's
        is None). Raises TypeError where the function would.
        """
        if len(args) > len(self.inputs):
            raise TypeError(f"{len(args)} inputs given, {len(self.inputs)} taken")
        given = dict(zip(self.inputs, args, strict=False))
        for name, value in kwargs.items():
            if name not in self.inputs:
                raise TypeError(f"no input is named {name!r}")
            if name in given:
                raise TypeError(f"input {name!r} is given twice")
            given[name] = value
        call = {}
        for name, arg in self.inputs.items():
            if name in given:
                call[name] = given[name]
            elif arg.optional:
                call[name] = arg.default if isinstance(arg, Scalar) else None
            else:
                raise TypeError(f"input {name!r} is not given")
        return call
