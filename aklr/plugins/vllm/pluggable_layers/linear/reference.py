# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import Correctness, Criterion, DistReference, EqualCriterion, Reference
from aklr.core.operator.criteria import BF16_SNR, FP16_SNR

# The SNR floors of aiter's GEMM tests: a kernel may split K and round its partials to the output dtype
# before summing them, as vLLM's own row-parallel sum does, which a tolerance per element fails near zero.
CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "output": {torch.bfloat16: BF16_SNR, torch.float16: FP16_SNR},
    "output_bias": {torch.bfloat16: EqualCriterion(), torch.float16: EqualCriterion()},
}


def layer_rank(tp_size: int) -> int:
    """The layer's rank among its tp_size: torch.distributed's where the ranks are the layer's TP group, 0
    for a layer with TP disabled.
    """
    return dist.get_rank() if tp_size > 1 else 0


def _with_read_only(
    result: Correctness, actual: dict[str, Any], expected: dict[str, Any], names: tuple[str, ...]
) -> Correctness:
    """result, and each named input equal to the reference's: the call only reads it. Two Nones are right."""
    metrics, failures = dict(result.metrics), dict(result.failures)
    for name in names:
        if actual[name] is None or expected[name] is None:
            if actual[name] is not expected[name]:
                failures[name] = f"{type(actual[name]).__name__}, expected {type(expected[name]).__name__}"
            continue
        value, failure = EqualCriterion().compare(actual[name], expected[name])
        if value is not None:
            metrics[name] = value
        if failure:
            failures[name] = failure
    return Correctness(metrics=metrics, failures=failures)


class ReplicatedLinearReference(Reference):
    """output = x @ weight.T + bias in float32, rounded once to x's dtype; no bias is returned."""

    criteria = CRITERIA

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        skip_bias_add: bool,
        return_bias: bool,
        quant_method: str,
    ) -> tuple[torch.Tensor, None]:
        output = x.float() @ weight.float().T
        if bias is not None:
            output += bias.float()
        return output.to(x.dtype), None

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, and the inputs the call only reads exact."""
        return _with_read_only(super().check(actual, expected), actual, expected, ("x", "weight", "bias"))


class ColumnParallelLinearReference(DistReference):
    """This rank's output = input_ @ weight.T + bias in float32, rounded once to input_'s dtype; where
    gathered, every rank's gathered here by torch.distributed and concatenated in rank order.
    """

    criteria = CRITERIA

    def run(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        skip_bias_add: bool,
        gather_output: bool,
        tp_size: int,
        return_bias: bool,
        quant_method: str,
    ) -> tuple[torch.Tensor, None]:
        own = input_.float() @ weight.float().T
        if bias is not None:
            own += bias.float()
        own = own.to(input_.dtype)
        if not (gather_output and tp_size > 1):
            return own, None
        of_ranks = [torch.empty_like(own) for _ in range(tp_size)]
        dist.all_gather(of_ranks, own)
        return torch.cat(of_ranks, dim=-1), None

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, and the inputs the call only reads exact."""
        return _with_read_only(
            super().check(actual, expected), actual, expected, ("input_", "weight", "bias")
        )


class RowParallelLinearReference(DistReference):
    """This rank's partial = its features of input_ @ weight.T in float32, plus bias on the layer's rank 0;
    where summed, the ranks' float32 partials summed by torch.distributed. Rounded once to input_'s dtype.
    """

    criteria = CRITERIA

    def run(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        input_is_parallel: bool,
        skip_bias_add: bool,
        reduce_results: bool,
        tp_size: int,
        return_bias: bool,
        quant_method: str,
    ) -> tuple[torch.Tensor, None]:
        rank = layer_rank(tp_size)
        own = input_ if input_is_parallel else input_.split(weight.shape[1], dim=-1)[rank]
        partial = own.float() @ weight.float().T
        if bias is not None and rank == 0:
            partial += bias.float()
        if reduce_results and tp_size > 1:
            dist.all_reduce(partial)
        return partial.to(input_.dtype), None

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, and the inputs the call only reads exact."""
        return _with_read_only(
            super().check(actual, expected), actual, expected, ("input_", "weight", "bias")
        )
