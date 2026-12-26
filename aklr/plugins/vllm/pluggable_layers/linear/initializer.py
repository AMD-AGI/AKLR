# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload
from aklr.plugins.vllm.pluggable_layers.linear.reference import layer_rank

# The weights and biases are drawn as the focus models initialize theirs (initializer_range in their
# config.json), the input as the RMS-normalized hidden states a projection mostly takes.
WEIGHT_STD = 0.02


def _read(workload: Workload, initializer: Initializer) -> tuple[dict[str, int], dict[str, Any]]:
    """The workload's axis sizes and its scalars by name. Raises NotImplementedError for a workload not
    fixed in full, which these initializers do not make.
    """
    if workload.traces or not all(isinstance(value, FixedValue) for value in workload.axes.values()):
        raise NotImplementedError(f"{type(initializer).__name__} makes only a workload fixed in full")
    sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    scalars = {name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
    return sizes, scalars


def _optional_dtype(workload: Workload, name: str) -> torch.dtype | None:
    """The dtype of a tensor input; None for one not passed."""
    value = workload.inputs[name]
    assert isinstance(value, TensorValue)  # Operator.workload_from_json sees to it
    return value.dtype


def _dtype(workload: Workload, name: str) -> torch.dtype:
    """The dtype of a tensor input that every call passes."""
    dtype = _optional_dtype(workload, name)
    assert dtype is not None  # Operator.workload_from_json sees to it
    return dtype


def _normal(
    generator: torch.Generator, shape: tuple[int, ...], std: float, dtype: torch.dtype
) -> torch.Tensor:
    return (torch.randn(shape, generator=generator) * std).to(dtype)


def _generator(seed: int) -> torch.Generator:
    """Seeded alike on every rank: each rank draws the same whole tensors, and keeps its own part."""
    return torch.Generator(device=torch.get_default_device()).manual_seed(seed)


class ReplicatedLinearInitializer(Initializer):
    """x as N(0, 1), weight and a bias as N(0, WEIGHT_STD), in the workload's dtypes; the scalars as the
    workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes, scalars = _read(workload, self)
        generator = _generator(seed)
        x = _normal(generator, (sizes["m"], sizes["k"]), 1.0, _dtype(workload, "x"))
        weight = _normal(generator, (sizes["n"], sizes["k"]), WEIGHT_STD, _dtype(workload, "weight"))
        bias_dtype = _optional_dtype(workload, "bias")
        bias = None if bias_dtype is None else _normal(generator, (sizes["n"],), WEIGHT_STD, bias_dtype)
        return [{"x": x, "weight": weight, "bias": bias} | scalars]


class ColumnParallelLinearInitializer(Initializer):
    """input_ as N(0, 1), the same on every rank; the whole weight and a whole bias as N(0, WEIGHT_STD),
    of which a rank keeps its rows; in the workload's dtypes. With tp_size 1 every rank keeps the whole.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes, scalars = _read(workload, self)
        tp_size = scalars["tp_size"]
        rows = slice(layer_rank(tp_size) * sizes["n"], (layer_rank(tp_size) + 1) * sizes["n"])
        generator = _generator(seed)
        input_ = _normal(generator, (sizes["m"], sizes["k"]), 1.0, _dtype(workload, "input_"))
        weight_dtype = _dtype(workload, "weight")
        weight = _normal(generator, (sizes["n"] * tp_size, sizes["k"]), WEIGHT_STD, weight_dtype)[rows]
        bias_dtype = _optional_dtype(workload, "bias")
        bias = None
        if bias_dtype is not None:
            bias = _normal(generator, (sizes["n"] * tp_size,), WEIGHT_STD, bias_dtype)[rows].contiguous()
        return [{"input_": input_, "weight": weight.contiguous(), "bias": bias} | scalars]


class RowParallelLinearInitializer(Initializer):
    """The whole input as N(0, 1), of which a rank keeps its features where input_is_parallel; the whole
    weight as N(0, WEIGHT_STD), of which a rank keeps its columns; a bias as N(0, WEIGHT_STD), whole on
    every rank; in the workload's dtypes. With tp_size 1 every rank keeps the whole.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes, scalars = _read(workload, self)
        tp_size = scalars["tp_size"]
        columns = slice(layer_rank(tp_size) * sizes["k"], (layer_rank(tp_size) + 1) * sizes["k"])
        generator = _generator(seed)
        input_ = _normal(generator, (sizes["m"], sizes["k"] * tp_size), 1.0, _dtype(workload, "input_"))
        if scalars["input_is_parallel"]:
            input_ = input_[:, columns].contiguous()
        weight_dtype = _dtype(workload, "weight")
        weight = _normal(generator, (sizes["n"], sizes["k"] * tp_size), WEIGHT_STD, weight_dtype)
        bias_dtype = _optional_dtype(workload, "bias")
        bias = None if bias_dtype is None else _normal(generator, (sizes["n"],), WEIGHT_STD, bias_dtype)
        return [{"input_": input_, "weight": weight[:, columns].contiguous(), "bias": bias} | scalars]
