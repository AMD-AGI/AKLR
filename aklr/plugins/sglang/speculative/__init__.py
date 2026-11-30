# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Steps around SGLang's speculative decoding: its own kernels, launched less often."""

import os


def switched_on(env: str) -> bool:
    """A step's switch: on unless ``env`` is "0"."""
    value = os.environ.get(env) or "1"
    if value not in ("0", "1"):
        raise ValueError(f"{env}={value!r}: expected '1' or '0'")
    return value == "1"
