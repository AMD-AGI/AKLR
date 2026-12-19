# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A bf16 projection of an Ergo prefill step, from its math."""

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoAttnProjPrefillReference"]


class ErgoAttnProjPrefillReference(OpReference):
    def reference(self, *, x, weight, **_):
        """``x @ weight^T`` in fp32, rounded once to bf16."""
        return {"out": (x.float() @ weight.float().t()).bfloat16()}
