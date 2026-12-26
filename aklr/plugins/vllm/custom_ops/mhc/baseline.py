# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

from aklr.core.operator import Baseline


@functools.cache
def _original(name: str) -> tuple[Any, Any]:
    """Keep the original HIP method even if vLLM constructs the registered subclass."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import mhc

    with set_current_vllm_config(VllmConfig()):
        cls = getattr(mhc, name)
        return cls(), cls.forward_hip


class HCHeadBaseline(Baseline):
    """Use vLLM's own choice of the TileLang or Triton head implementation."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        instance, forward = _original("HCHeadOp")
        return forward(instance, *args, **kwargs)


class MHCPostBaseline(Baseline):
    """Run vLLM's original ROCm MHCPostOp method."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        instance, forward = _original("MHCPostOp")
        return forward(instance, *args, **kwargs)


class MHCPreBaseline(Baseline):
    """Run vLLM's original ROCm MHCPreOp method."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        instance, forward = _original("MHCPreOp")
        return forward(instance, *args, **kwargs)


class MHCFusedPostPreBaseline(Baseline):
    """Run vLLM's original ROCm MHCFusedPostPreOp method."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        instance, forward = _original("MHCFusedPostPreOp")
        return forward(instance, *args, **kwargs)


class MHCPreDelayedBaseline(Baseline):
    """Run vLLM's original ROCm MHCPreDelayedOp method."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        instance, forward = _original("MHCPreDelayedOp")
        return forward(instance, *args, **kwargs)
