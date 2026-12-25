# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0's own forward from o_proj on (its fp32 front): the monokernel package's baseline as it is."""

from aklr.plugins.sglang.monokernels.kimik3.baseline import Kimik3PostAttnBaseline

__all__ = ["Kimik3PostAttnBaseline"]
