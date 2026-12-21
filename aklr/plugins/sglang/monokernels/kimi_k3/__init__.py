# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.plugins.sglang.monokernels import sgl_monokernel

sgl_monokernel(
    package=__name__,
    architecture="KimiK3ForConditionalGeneration",
    model_type="kimi_k3",
    version="==1.0.0",
)
