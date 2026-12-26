# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's linear layers with their forward served by AKLR: the kernel picked for a call, else vLLM's own.

vLLM replaces a PluggableLayer by its class's name, so each class vLLM builds has its subclass here, the
subclasses of ColumnParallelLinear in linear.py too, which inherit its forward. StackedColumnParallelLinear
has none: vLLM builds only its subclasses.

Each subclass keeps the name of vLLM's class. vLLM's code checks some layers by their class's name: a
MiniMax-M3 decode runtime requires an o_proj named RowParallelLinear and a qkv_proj named
MinimaxM3QKVParallelLinearWithIndexer (models/minimax_m3/amd/specialized_decode/runtime/weights.py).

A layer passes its quant_method by its class's name: the operators take only UnquantizedLinearMethod.

A forward asks select for a kernel and runs vLLM's own forward where there is none, as a dispatcher would:
the operators have an optional output, so a dispatcher has no torch custom op either, and select is None
while compiling. Only a kernel's result is reshaped into what the layer returns. vLLM's callers unpack it,
as in `output, _ = layer(x)` or `layer(x)[0]`, and a bare tensor would be split into its rows.
"""

from collections.abc import Callable
from typing import Any

import torch
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import _KimiGDNMergedColumnParallelLinear
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.linear import operator

VERSION = "==0.35.0"


def _kernel_output(returned: Any) -> torch.Tensor:
    """The output of a kernel, which returns output, (output,) or (output, None) as Evaluation takes them."""
    if isinstance(returned, torch.Tensor):
        return returned
    if (
        not isinstance(returned, tuple)
        or len(returned) not in (1, 2)
        or not isinstance(returned[0], torch.Tensor)
        or (len(returned) == 2 and returned[1] is not None)
    ):
        raise TypeError(f"a linear kernel returned {type(returned).__name__}, not output or (output, None)")
    return returned[0]


def _forward(
    layer: Any,
    linear_operator: type[Operator],
    args: tuple[Any, ...],
    native_forward: Callable[[Any, torch.Tensor], Any],
) -> Any:
    """The layer's forward on its input, args[0]: the kernel's output, returned as vLLM's forward returns
    its own, with an output_bias of None where return_bias, else vLLM's own forward.
    """
    choice = select(linear_operator, args, {})
    if choice is None:
        return native_forward(layer, args[0])
    output = _kernel_output(choice.run(*args))
    return (output, None) if layer.return_bias else output


def _column_parallel_args(layer: Any, input_: torch.Tensor) -> tuple[Any, ...]:
    """The call of ColumnParallelLinear's operator: input_ and what the layer holds, read by forward. A
    quantized layer may have no weight: None, which the operator does not take.
    """
    return (
        input_,
        getattr(layer, "weight", None),
        layer.bias,
        layer.skip_bias_add,
        layer.gather_output,
        layer.tp_size,
        layer.return_bias,
        layer.quant_method.__class__.__name__,
    )


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.ReplicatedLinear", version=VERSION)
class ReplicatedLinear(vllm_linear.ReplicatedLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's ReplicatedLinear with its forward served by AKLR."""

    def forward(self, x: torch.Tensor) -> Any:
        args = (
            x,
            getattr(self, "weight", None),
            self.bias,
            self.skip_bias_add,
            self.return_bias,
            self.quant_method.__class__.__name__,
        )
        return _forward(self, operator.ReplicatedLinear, args, vllm_linear.ReplicatedLinear.forward)


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.ColumnParallelLinear", version=VERSION)
class ColumnParallelLinear(vllm_linear.ColumnParallelLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's ColumnParallelLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(self, operator.ColumnParallelLinear, args, vllm_linear.ColumnParallelLinear.forward)


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.linear.DCPGroupColumnParallelLinear", version=VERSION
)
class DCPGroupColumnParallelLinear(vllm_linear.DCPGroupColumnParallelLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's DCPGroupColumnParallelLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(
            self, operator.ColumnParallelLinear, args, vllm_linear.DCPGroupColumnParallelLinear.forward
        )


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.MergedColumnParallelLinear", version=VERSION)
class MergedColumnParallelLinear(vllm_linear.MergedColumnParallelLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's MergedColumnParallelLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(
            self, operator.ColumnParallelLinear, args, vllm_linear.MergedColumnParallelLinear.forward
        )


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.QKVParallelLinear", version=VERSION)
class QKVParallelLinear(vllm_linear.QKVParallelLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's QKVParallelLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(self, operator.ColumnParallelLinear, args, vllm_linear.QKVParallelLinear.forward)


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.linear.MinimaxM3QKVParallelLinearWithIndexer", version=VERSION
)
class MinimaxM3QKVParallelLinearWithIndexer(vllm_linear.MinimaxM3QKVParallelLinearWithIndexer):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's MinimaxM3QKVParallelLinearWithIndexer with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(
            self,
            operator.ColumnParallelLinear,
            args,
            vllm_linear.MinimaxM3QKVParallelLinearWithIndexer.forward,
        )


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.KimiK3MergedQKVGateLinear", version=VERSION)
class KimiK3MergedQKVGateLinear(vllm_linear.KimiK3MergedQKVGateLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's KimiK3MergedQKVGateLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(
            self, operator.ColumnParallelLinear, args, vllm_linear.KimiK3MergedQKVGateLinear.forward
        )


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn._KimiGDNMergedColumnParallelLinear",
    version=VERSION,
)
class AklrKimiGDNLinear(_KimiGDNMergedColumnParallelLinear):  # type: ignore[misc]  # vLLM is optional
    """Keep Kimi's replicated shard loader and the projection pair consumed by the GDN layer."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = _column_parallel_args(self, input_)
        return _forward(self, operator.ColumnParallelLinear, args, _KimiGDNMergedColumnParallelLinear.forward)


@vllm_pluggable_layer(target="vllm.model_executor.layers.linear.RowParallelLinear", version=VERSION)
class RowParallelLinear(vllm_linear.RowParallelLinear):  # type: ignore[misc]  # vLLM's, not installed for lint
    """vLLM's RowParallelLinear with its forward served by AKLR."""

    def forward(self, input_: torch.Tensor) -> Any:
        args = (
            input_,
            getattr(self, "weight", None),
            self.bias,
            self.input_is_parallel,
            self.skip_bias_add,
            self.reduce_results,
            self.tp_size,
            self.return_bias,
            self.quant_method.__class__.__name__,
        )
        return _forward(self, operator.RowParallelLinear, args, vllm_linear.RowParallelLinear.forward)


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.logits_processor.LogitsProcessor", version="==0.35.0"
)
class AklrLogitsProcessor(LogitsProcessor):  # type: ignore[misc]  # optional vLLM
    """Serve the local projection. vLLM owns gathering, trimming, soft cap and scale."""

    def _apply_head(
        self,
        lm_head: Any,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # Both plain methods use the same unquantized GEMM on this rank's weight.
        # Keep the module on the native path, outside the tensor-only operator.
        if self.head_dtype in (None, hidden_states.dtype) and type(lm_head.quant_method) in (
            UnquantizedEmbeddingMethod,
            UnquantizedLinearMethod,
        ):
            args = (hidden_states, lm_head.weight, embedding_bias, False, True, "UnquantizedLinearMethod")
            choice = select(operator.ReplicatedLinear, args, {})
            if choice is not None:
                return _kernel_output(choice.run(*args))
        return super()._apply_head(lm_head, hidden_states, embedding_bias)
