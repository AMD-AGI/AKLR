# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.plugins.sglang.monokernels import sgl_monokernel

# Qwen3.8-Flash-Next is sglang's Qwen4-Exp
sgl_monokernel(
    package=__name__,
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    version=">=1.0.0,<=1.0.1",
)
# its draft model (MTP), as sglang names the architecture of a Qwen4-Exp draft
sgl_monokernel(
    package=__name__,
    architecture="Qwen4ExpForCausalLMMTP",
    model_type="qwen4_exp",
    version=">=1.0.0,<=1.0.1",
    spec="draft",
)
