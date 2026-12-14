# SPDX-License-Identifier: Apache-2.0
"""Host helpers the HIP glue kernels share (RFC #43949): building and loading a HIP extension
(``hip_ext``) and symmetric peer memory over the TP group (``peer``). The monokernels' own device
runtime is in each op's kernel sources (``deepseek_v41/impls``).

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.) by way of vLLM's DeepSeek-V4.1
mono decode; each file names its origin.
"""
