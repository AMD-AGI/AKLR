# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel for vLLM: AKLR's kernels run a whole step of the model, in a server started with
--monokernel. It is laid out as AKLR's mono kernels for sglang are (aklr/plugins/sglang/monokernels). See
README.md.
"""
