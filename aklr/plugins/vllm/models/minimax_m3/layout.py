# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a call's tensors lie in memory, for the operators' supports."""

from typing import Any

import torch


def is_dense(call: dict[str, Any], **strided: int) -> bool:
    """Whether every tensor of the call is contiguous. One named in strided may have any distance between the
    steps of that many of its first dimensions: its kernels take those strides. Most kernels take a tensor's
    address alone, and would read a strided one wrong without an error.
    """
    return all(
        value[(slice(1),) * strided.get(name, 0)].is_contiguous()
        for name, value in call.items()
        if isinstance(value, torch.Tensor)
    )
