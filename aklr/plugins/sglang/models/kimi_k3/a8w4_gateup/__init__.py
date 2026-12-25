# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gate-up of Kimi-K3's large-batch routed experts, behind SGLang's ``k3_a8w4_gfx950._gateup``."""

from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup.api import kimi_k3_a8w4_gateup

__all__ = ["kimi_k3_a8w4_gateup"]
