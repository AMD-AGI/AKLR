# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash decoder layer that does not index as one launch a rank (vLLM's mono decode's K1 and K2,
``DSV41MonoLayer.forward``), the TP reductions over peer memory, on a decode step of one token tile."""

from aklr.plugins.vllm.models.deepseek_v41.mono_layer.api import deepseek_v41_mono_layer

__all__ = ["deepseek_v41_mono_layer"]
