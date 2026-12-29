# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a call's tensors lie in memory, for the operators' supports."""

from typing import Any

import torch


def is_dense(call: dict[str, Any], **strided: int) -> bool:
    """Whether every tensor of the call is contiguous."""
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
