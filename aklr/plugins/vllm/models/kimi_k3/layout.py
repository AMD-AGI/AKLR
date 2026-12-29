# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a call's tensors lie in memory, for the operators' supports."""

from typing import Any

import torch


def is_dense(call: dict[str, Any], **strided: int) -> bool:
    """Whether every tensor of the call is contiguous."""
    # One named in strided may have any distance between the steps of that many of its first dimensions: its
    # kernels take those strides. Most kernels take a tensor's address alone, and would read a strided one
    # wrong without an error. A tensor of values under 4 bytes starts at a multiple of 16 bytes, and each such
    # step at one of 4: the kernels read several values at once. The fingerprint a kernel is kept by tells an
    # address divisible by 16 from the rest, but no finer. A tensor strided in every dimension is one the
    # kernels copy first: its steps are free.
    for name, value in call.items():
        if not isinstance(value, torch.Tensor):
            continue
        free = strided.get(name, 0)
        if not value[(slice(1),) * free].is_contiguous():
            return False
        if value.dtype == torch.bool or value.itemsize >= 4:
            continue
        steps = zip(value.shape[:free], value.stride()[:free], strict=True) if free < value.dim() else ()
        if value.data_ptr() % 16 or any(size > 1 and step * value.itemsize % 4 for size, step in steps):
            return False
    return True
