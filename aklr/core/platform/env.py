# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from pathlib import Path


def env_flag(name: str, default: bool = True) -> bool:
    """Whether the switch, an environment variable such as AKLR_PLUGIN, is on: 1 or 0, default where it is
    not set; anything else raises.
    """
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: a switch is 0 or 1")
    return value == "1"


def jit_disabled() -> bool:
    """AKLR_DISABLE_JIT: whether a kernel without an artifact that loads raises, and is not compiled."""
    return env_flag("AKLR_DISABLE_JIT", default=False)


def build_log() -> Path | None:
    """AKLR_BUILD_LOG: the file `aot build` appends the seconds of each code to, None where not set."""
    path = os.environ.get("AKLR_BUILD_LOG")
    return Path(path) if path else None
