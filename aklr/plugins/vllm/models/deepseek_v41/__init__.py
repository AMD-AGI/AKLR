# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash on ROCm (vLLM's ``models/deepseek_v41/amd``): with ``--monokernel``, a decode step's layer that
does not index, the target's and the DSpark draft's, as one launch a rank (``mono_layer``)."""

from aklr.plugins.vllm.models.deepseek_v41 import mono_layer

__all__ = ["mono_layer"]
