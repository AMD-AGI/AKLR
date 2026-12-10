# SPDX-License-Identifier: Apache-2.0
"""Shared host runtime of the DeepSeek-V4.1 glue's HIP kernels (RFC #43949): symmetric peer
memory (``peer``) and the torch extensions the kernels build into (``hip_ext``).

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.) by way of vLLM's DeepSeek-V4.1
mono decode; each file names its origin.
"""
