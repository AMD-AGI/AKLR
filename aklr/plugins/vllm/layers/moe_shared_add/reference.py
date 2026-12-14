# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What moe_shared_add's contract says, in torch, in float32: the scaled routed output rounded to bfloat16, then
the sum rounded to bfloat16."""

from aklr.core.contract.reference import OpReference

__all__ = ["MoeSharedAddReference"]


class MoeSharedAddReference(OpReference):
    def reference(self, *, shared, routed, routed_scaling_factor, **_):
        """``shared + round(routed * routed_scaling_factor)``."""
        scaled = (routed.float() * routed_scaling_factor).to(routed.dtype)
        return {"out": (shared.float() + scaled.float()).to(shared.dtype)}
