# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os


def env_flag(name: str, default: bool = True) -> bool:
    """Whether the switch, an environment variable such as AKLR_PLUGIN, is on: 1 or 0, default where it is
    not set; anything else raises.
    """
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: a switch is 0 or 1")
    return value == "1"
