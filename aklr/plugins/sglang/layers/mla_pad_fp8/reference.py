# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["PADDED_HEADS", "MlaPadFp8Reference"]

# the heads sglang pads a rank's to for aiter's fp8 MLA kernel
PADDED_HEADS = 16


class MlaPadFp8Reference(OpReference):
    def reference(self, *, x, **_):
        """torch's cast of x (to the nearest float8_e4m3fn, ties to even), its heads repeated up to the count."""
        heads = torch.arange(PADDED_HEADS, device=x.device) % x.shape[1]
        return {"out": x.to(torch.float8_e4m3fn)[:, heads]}

    def check(self, outputs, expected, schema):
        """out byte for byte: a numeric bound takes -0 for +0 and one NaN code for another."""
        got, want = (t.contiguous().view(torch.uint8) for t in (outputs["out"], expected["out"]))
        if got.shape != want.shape:
            return {"out": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        differ = got != want
        return {"out": f"{int(differ.sum())} of {differ.numel()} bytes differ"} if differ.any() else {}
