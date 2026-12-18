# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's plugin for sglang: sglang calls register in each of its processes, through the entry point
sglang.srt.plugins.
"""

from aklr.plugins.aiter import enable_aiter_provider
from aklr.plugins.sglang import kernels, layers, models, monokernels


def register() -> None:
    """Has the aiter functions sglang calls, sglang's own kernel functions, the layers its models share,
    the models AKLR has a class of its own for, and the models AKLR has a mono kernel for, served by AKLR.
    """
    enable_aiter_provider("aklr sglang plugin")
    kernels.register()
    layers.register()
    models.register()
    monokernels.register()
