# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any

import torch
from vllm.model_executor.layers.activation import (
    GELU,
    XIELU,
    FastGELU,
    FatreluAndMul,
    GeluAndMul,
    GeluAndMulSparse,
    GELUTanh,
    MulAndSilu,
    NewGELU,
    QuickGELU,
    ReLUSquaredActivation,
    SiluAndMul,
    SiluAndMulWithClamp,
    SituAndMul,
    SwigluOAIAndMul,
    SwigluStepAndMul,
)

from aklr.core.operator import Operator
from aklr.core.runtime import dispatcher, select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.activation import operator


def _precision_sensitive_dispatch(
    op: type[Operator], original: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[..., torch.Tensor]:
    """Keep the original tensor expression visible to the compiler on a miss.

    An opaque torch custom op executes the eager fallback even inside a compiled
    model. This changes threshold decisions and intermediate rounding on ROCm.
    select returns None during tracing, so the backend sees the upstream math.
    """

    def dispatch(x: torch.Tensor, *held: Any) -> torch.Tensor:
        args = (x, *held)
        choice = select(op, args, {})
        if choice is None:
            return original(x)
        result = choice.run(*args)
        # Evaluation accepts a singleton tuple for one output. vLLM consumes the tensor.
        if isinstance(result, tuple):
            (result,) = result
        return result

    return dispatch


@vllm_custom_op(target="vllm.model_executor.layers.activation.SiluAndMul", version="==0.35.0")
class AklrSiluAndMul(SiluAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SiluAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.SiluAndMulWithClamp", version="==0.35.0")
class AklrSiluAndMulWithClamp(SiluAndMulWithClamp):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SiluAndMulWithClamp with its forward served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.SiluAndMulWithClamp,
            fallback=lambda x, swiglu_limit, alpha, beta: SiluAndMulWithClamp.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.swiglu_limit, self.alpha, self.beta)


@vllm_custom_op(target="vllm.model_executor.layers.activation.SituAndMul", version="==0.35.0")
class AklrSituAndMul(SituAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SituAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.SituAndMul, fallback=lambda x, beta, linear_beta=None: SituAndMul.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.beta, self.linear_beta)


@vllm_custom_op(target="vllm.model_executor.layers.activation.SwigluOAIAndMul", version="==0.35.0")
class AklrSwigluOAIAndMul(SwigluOAIAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SwigluOAIAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.SwigluOAIAndMul, fallback=lambda x, alpha, limit: SwigluOAIAndMul.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.alpha, self.limit)


@vllm_custom_op(target="vllm.model_executor.layers.activation.SwigluStepAndMul", version="==0.35.0")
class AklrSwigluStepAndMul(SwigluStepAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SwigluStepAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.SwigluStepAndMul, fallback=lambda x, limit: SwigluStepAndMul.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.limit)


@vllm_custom_op(target="vllm.model_executor.layers.activation.XIELU", version="==0.35.0")
class AklrXIELU(XIELU):  # type: ignore[misc]  # vLLM is optional
    """Serve the Python XIELU path whose parameters and buffers the operator models."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = _precision_sensitive_dispatch(operator.XIELU, super().forward)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - vLLM's parameter name
        if self._xielu_cuda_obj is not None:
            return super().forward(input)
        return self._dispatch(input, self.alpha_p, self.alpha_n, self.beta, self.eps)


@vllm_custom_op(target="vllm.model_executor.layers.activation.FatreluAndMul", version="==0.35.0")
class AklrFatreluAndMul(FatreluAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's FatreluAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = _precision_sensitive_dispatch(operator.FatreluAndMul, super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.threshold)


@vllm_custom_op(target="vllm.model_executor.layers.activation.GELU", version="==0.35.0")
class AklrGELU(GELU):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GELU with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.GELU, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.GELUTanh", version="==0.35.0")
class AklrGELUTanh(GELUTanh):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GELUTanh with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.GELUTanh, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.GeluAndMul", version="==0.35.0")
class AklrGeluAndMul(GeluAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GeluAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.GeluAndMul, fallback=lambda x, approximate: GeluAndMul.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.approximate)


@vllm_custom_op(target="vllm.model_executor.layers.activation.GeluAndMulSparse", version="==0.35.0")
class AklrGeluAndMulSparse(GeluAndMulSparse):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GeluAndMulSparse with its forward served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.GeluAndMulSparse,
            fallback=lambda x, std_multiplier, approximate: GeluAndMulSparse.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.std_multiplier, self.approximate)


@vllm_custom_op(target="vllm.model_executor.layers.activation.MulAndSilu", version="==0.35.0")
class AklrMulAndSilu(MulAndSilu):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's MulAndSilu with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.MulAndSilu, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.NewGELU", version="==0.35.0")
class AklrNewGELU(NewGELU):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's NewGELU with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.NewGELU, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.QuickGELU", version="==0.35.0")
class AklrQuickGELU(QuickGELU):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's QuickGELU with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.QuickGELU, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.ReLUSquaredActivation", version="==0.35.0")
class AklrReLUSquaredActivation(ReLUSquaredActivation):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's ReLUSquaredActivation with its forward served by AKLR: the kernel picked for a call, else
    vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.ReLUSquaredActivation, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)


@vllm_custom_op(target="vllm.model_executor.layers.activation.FastGELU", version="==0.35.0")
class AklrFastGELU(FastGELU):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's FastGELU with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.FastGELU, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)
