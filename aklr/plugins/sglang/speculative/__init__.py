# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Steps around SGLang's speculative decoding: its own kernels, launched less often."""

from aklr.plugins.sglang.layers import switch


def switched_on(env: str, *, default: str = "1") -> bool:
    """A step's switch: ``default`` unless ``env`` says otherwise, and an error on any other value."""
    return switch(env, "0", "1", default=default) == "1"
