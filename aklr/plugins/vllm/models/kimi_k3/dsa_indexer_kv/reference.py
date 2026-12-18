# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The indexer's key and head weights in torch: two float32 matrix products, each rounded once to bf16."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3DsaIndexerKvReference"]


class KimiK3DsaIndexerKvReference(OpReference):
    def reference(self, *, x, wk, wv, **_):
        rows = x.float()
        return {
            "k": (rows @ wk.float().mT).to(torch.bfloat16),
            "v": (rows @ wv.float().mT).to(torch.bfloat16),
        }
