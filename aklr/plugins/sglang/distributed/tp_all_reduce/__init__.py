# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's all-reduce of bf16 rows in a quantized wire format (6, 8 or 4 bits) or as they are
(bf16), every rank's call a sum over the group, and its route from SGLang's group coordinator (its quick and its
custom all-reduce)."""

from aklr.plugins.sglang.distributed.tp_all_reduce.api import tp_all_reduce

__all__ = ["tp_all_reduce"]
