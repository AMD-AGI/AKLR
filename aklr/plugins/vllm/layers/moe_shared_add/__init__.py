# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""An MoE layer's routed output scaled by its routed scaling factor and added to its shared experts' output (vLLM's
``MoERunner.forward``, ``model_executor/layers/fused_moe/runner/moe_runner.py``)."""

from aklr.plugins.vllm.layers.moe_shared_add.api import moe_shared_add

__all__ = ["moe_shared_add"]
