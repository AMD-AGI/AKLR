# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The wo of an Ergo attention layer, from its math."""

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoAttnWoReference"]


class ErgoAttnWoReference(OpReference):
    def reference(self, *, x, weight, **_):
        """``x @ weight^T`` in fp32, rounded once to bf16."""
        return {"out": (x.float() @ weight.float().t()).bfloat16()}
