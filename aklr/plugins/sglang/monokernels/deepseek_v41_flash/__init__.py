# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.plugins.sglang.monokernels import sgl_monokernel

# sglang loads DeepSeek-V4.1 as DeepseekV4ForCausalLM: the model type tells it from DeepSeek-V4
sgl_monokernel(
    package=__name__,
    architecture="DeepseekV4ForCausalLM",
    model_type="deepseek_v41",
    version="==1.0.0",
)
# its draft model (DSpark), as sglang names the architecture
sgl_monokernel(
    package=__name__,
    architecture="DeepseekV4ForCausalLMDSpark",
    model_type="deepseek_v41",
    version="==1.0.0",
    spec="draft",
)
