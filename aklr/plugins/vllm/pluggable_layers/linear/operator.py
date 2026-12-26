# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The forwards of vLLM's linear layers (vllm/model_executor/layers/linear.py) with an unquantized weight.

- ReplicatedLinear: every rank holds the whole weight; no rank talks to another.
- ColumnParallelLinear: a rank holds its rows of the weight, and the output may be all-gathered. Its
  subclasses in linear.py (MergedColumnParallelLinear, QKVParallelLinear, ...) inherit its forward.
- RowParallelLinear: a rank holds its columns of the weight, and the partials may be all-reduced.

A layer's forward runs its quant_method's apply. Only vLLM's UnquantizedLinearMethod is taken: other
methods change the computation, some with a weight of the same dtype (a Hadamard rotation of the input, a
compressed-tensors transform), so the weight's dtype does not tell them apart.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.linear.baseline import (
    ColumnParallelLinearBaseline,
    ReplicatedLinearBaseline,
    RowParallelLinearBaseline,
)
from aklr.plugins.vllm.pluggable_layers.linear.initializer import (
    ColumnParallelLinearInitializer,
    ReplicatedLinearInitializer,
    RowParallelLinearInitializer,
)
from aklr.plugins.vllm.pluggable_layers.linear.reference import (
    ColumnParallelLinearReference,
    ReplicatedLinearReference,
    RowParallelLinearReference,
)

DTYPES = (torch.bfloat16, torch.float16)
UNQUANTIZED = ("UnquantizedLinearMethod",)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="the output features of the weight this rank holds")
k = Axis(name="k", description="the input features of the weight this rank holds")
n_out = Axis(name="n_out", description="output's features: n, or n times tp_size where output is gathered")
k_in = Axis(name="k_in", description="input_'s features: k, or k times tp_size where input_ is whole")


def _quant_method() -> Scalar:
    return Scalar(
        type=str,
        values=UNQUANTIZED,
        description="the class name of the layer's quant_method; a quantized or transformed one is not taken",
    )


def _return_bias() -> Scalar:
    return Scalar(
        type=bool,
        values=(True,),
        description="the layer's return_bias: whether forward returns output_bias beside output",
    )


def _skip_bias_add() -> Scalar:
    return Scalar(
        type=bool,
        values=(False,),
        description="the layer's skip_bias_add: whether forward returns its bias instead of adding it",
    )


def _output_bias() -> Tensor:
    return Tensor(
        shape=(n,),
        dtypes=DTYPES,
        description="the bias a layer that skips adding it returns; None here",
        optional=True,
        mutable=True,
    )


def _one_dtype(call: dict[str, Any]) -> bool:
    """Whether the call's tensors are of one dtype, as vLLM's unquantized GEMM takes them."""
    return len({value.dtype for value in call.values() if isinstance(value, torch.Tensor)}) == 1


def _linear_outputs(x: torch.Tensor, weight: torch.Tensor, partitions: int = 1) -> dict[str, torch.Tensor]:
    shape = (*x.shape[:-1], weight.shape[0] * partitions)
    return {"output": torch.empty(shape, dtype=x.dtype, device="meta")}


def _quantized_by_type(call: dict[str, Any], name: str) -> dict[str, Any]:
    """The call, with the input of this name by its type where it is neither a tensor nor None."""
    value = call[name]
    return call if value is None or isinstance(value, torch.Tensor) else call | {name: type(value)}


class ReplicatedLinear(Operator):
    """The forward of vLLM's ReplicatedLinear with an unquantized weight."""

    name = "vllm.replicated_linear@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = x @ weight.T + bias, rounded once to x's dtype, returned with an output_bias of None:"
            " the forward of vLLM's ReplicatedLinear whose quant_method is UnquantizedLinearMethod. x is"
            " forward's argument, the rest what the layer holds, read by forward. Not taken: another"
            " quant_method, skip_bias_add, return_bias False, x of other than 2 dims, tensors of two dtypes"
        ),
        inputs={
            "x": Tensor(shape=(m, k), dtypes=DTYPES, description="the input, a row a token"),
            "weight": Tensor(
                shape=(n, k),
                dtypes=DTYPES,
                description="the layer's weight; a quantized layer may have none, and is not taken",
            ),
            "bias": Tensor(shape=(n,), dtypes=DTYPES, description="the layer's bias", optional=True),
            "skip_bias_add": _skip_bias_add(),
            "return_bias": _return_bias(),
            "quant_method": _quant_method(),
        },
        outputs={
            "output": Tensor(shape=(m, n), dtypes=DTYPES, description="x @ weight.T + bias", mutable=True),
            "output_bias": _output_bias(),
        },
    )

    reference = ReplicatedLinearReference
    baseline = ReplicatedLinearBaseline
    initializer = ReplicatedLinearInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Only the linear result is present for supported calls."""
        return _linear_outputs(call["x"], call["weight"])

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, with an x that vLLM has quantized already by its type: the object, a
        QuantizedActivation, has no hash, and supports takes none.
        """
        return super().fingerprint(_quantized_by_type(call, "x"))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the tensors are of one dtype."""
        return super().supports(call) and _one_dtype(call)


class ColumnParallelLinear(DistOperator):
    """The forward of vLLM's ColumnParallelLinear with an unquantized weight, which each of its subclasses
    in linear.py inherits.
    """

    name = "vllm.column_parallel_linear@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output_parallel = input_ @ weight.T + bias on this rank's rows of the layer's weight, rounded"
            " once to input_'s dtype; output = the ranks' output_parallel concatenated along the features in"
            " rank order (vLLM's TP all-gather) where gather_output and tp_size > 1, else output_parallel;"
            " returned with an output_bias of None. The forward of vLLM's ColumnParallelLinear, and of"
            " MergedColumnParallelLinear, QKVParallelLinear, DCPGroupColumnParallelLinear,"
            " MinimaxM3QKVParallelLinearWithIndexer, KimiK3MergedQKVGateLinear and"
            " _KimiGDNMergedColumnParallelLinear, which inherit it, whose"
            " quant_method is UnquantizedLinearMethod. input_ is forward's argument, the rest what the layer"
            " holds, read by forward. The ranks are torch.distributed's group, which is the layer's TP group:"
            " tp_size is 1 (a layer with TP disabled, which every rank holds whole) or the number of ranks."
            " Not taken: another quant_method, skip_bias_add, return_bias False, input_ of other than 2 dims,"
            " tensors of two dtypes, another tp_size"
        ),
        inputs={
            "input_": Tensor(shape=(m, k), dtypes=DTYPES, description="the input, the same on every rank"),
            "weight": Tensor(
                shape=(n, k),
                dtypes=DTYPES,
                description=(
                    "the layer's weight: this rank's rows, in rank order; a quantized layer may have none,"
                    " and is not taken"
                ),
            ),
            "bias": Tensor(
                shape=(n,), dtypes=DTYPES, description="the layer's bias: this rank's part", optional=True
            ),
            "skip_bias_add": _skip_bias_add(),
            "gather_output": Scalar(
                type=bool, description="the layer's gather_output: whether the ranks' outputs are gathered"
            ),
            "tp_size": Scalar(type=int, description="the layer's tp_size: 1, or the number of ranks"),
            "return_bias": _return_bias(),
            "quant_method": _quant_method(),
        },
        outputs={
            "output": Tensor(
                shape=(m, n_out), dtypes=DTYPES, description="input_ @ weight.T + bias", mutable=True
            ),
            "output_bias": _output_bias(),
        },
    )

    reference = ColumnParallelLinearReference
    baseline = ColumnParallelLinearBaseline
    initializer = ColumnParallelLinearInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Only the linear result is present for supported calls."""
        partitions = call["tp_size"] if call["gather_output"] else 1
        return _linear_outputs(call["input_"], call["weight"], partitions)

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As DistOperator's, with an input_ that vLLM has quantized already by its type: the object, a
        QuantizedActivation, has no hash, and supports takes none.
        """
        return super().fingerprint(_quantized_by_type(call, "input_"))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, the tensors are of one dtype, and tp_size is 1 or the number of ranks."""
        return (
            super().supports(call)
            and _one_dtype(call)
            and call["tp_size"] in (1, cls.axis_sizes(call)["ranks"])
        )


class RowParallelLinear(DistOperator):
    """The forward of vLLM's RowParallelLinear with an unquantized weight."""

    name = "vllm.row_parallel_linear@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "input_parallel = input_ where input_is_parallel, else this rank's tp_size-th of input_'s"
            " features; partial = input_parallel @ weight.T, plus bias on the layer's rank 0 alone;"
            " output = the sum of the ranks' partials (vLLM's TP all-reduce) where reduce_results and"
            " tp_size > 1, else partial; output in input_'s dtype, returned with an output_bias of None."
            " The forward of vLLM's RowParallelLinear whose quant_method is UnquantizedLinearMethod."
            " input_ is forward's argument, the rest what the layer holds, read by forward. The ranks are"
            " torch.distributed's group, which is the layer's TP group: tp_size is 1 (a layer with TP"
            " disabled, which every rank holds whole, its rank 0) or the number of ranks (the layer's rank"
            " torch.distributed's). Not taken: another quant_method, skip_bias_add, return_bias False, input_"
            " of other than 2 dims, tensors of two dtypes, another tp_size"
        ),
        inputs={
            "input_": Tensor(
                shape=(m, k_in),
                dtypes=DTYPES,
                description="the input: this rank's features where input_is_parallel, else every rank's",
            ),
            "weight": Tensor(
                shape=(n, k),
                dtypes=DTYPES,
                description=(
                    "the layer's weight: this rank's columns, in rank order; a quantized layer may have"
                    " none, and is not taken"
                ),
            ),
            "bias": Tensor(
                shape=(n,), dtypes=DTYPES, description="the layer's bias, whole on every rank", optional=True
            ),
            "input_is_parallel": Scalar(
                type=bool, description="the layer's input_is_parallel: whether input_ is this rank's part"
            ),
            "skip_bias_add": _skip_bias_add(),
            "reduce_results": Scalar(
                type=bool, description="the layer's reduce_results: whether the ranks' partials are summed"
            ),
            "tp_size": Scalar(type=int, description="the layer's tp_size: 1, or the number of ranks"),
            "return_bias": _return_bias(),
            "quant_method": _quant_method(),
        },
        outputs={
            "output": Tensor(
                shape=(m, n), dtypes=DTYPES, description="the summed partials, or this rank's", mutable=True
            ),
            "output_bias": _output_bias(),
        },
    )

    reference = RowParallelLinearReference
    baseline = RowParallelLinearBaseline
    initializer = RowParallelLinearInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Only the linear result is present for supported calls."""
        return _linear_outputs(call["input_"], call["weight"])

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As DistOperator's, with an input_ that vLLM has quantized already by its type: the object, a
        QuantizedActivation, has no hash, and supports takes none.
        """
        return super().fingerprint(_quantized_by_type(call, "input_"))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, the tensors are of one dtype, tp_size is 1 or the number of ranks, input_ has
        the features its input_is_parallel says, and a layer that does not sum its partials has no bias,
        as vLLM builds it.
        """
        if not (super().supports(call) and _one_dtype(call)):
            return False
        sizes = cls.axis_sizes(call)
        tp_size = call["tp_size"]
        features = sizes["k"] if call["input_is_parallel"] else sizes["k"] * tp_size
        return (
            tp_size in (1, sizes["ranks"])
            and sizes["k_in"] == features
            and (call["reduce_results"] or call["bias"] is None)
        )
