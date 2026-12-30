# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    AKLR_DISABLE_JIT: bool = False


def env_flag(name: str, default: bool = True) -> bool:
    """Whether the switch, an environment variable such as AKLR_PLUGIN, is on: 1 or 0, default where it is
    not set; anything else raises.
    """
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: a switch is 0 or 1")
    return value == "1"


environment_variables: dict[str, Callable[[], Any]] = {  # read as env.<name>
    # 1: a kernel runs only what was compiled ahead, and raises where it would be compiled
    "AKLR_DISABLE_JIT": lambda: env_flag("AKLR_DISABLE_JIT", default=False),
}


def __getattr__(name: str) -> Any:
    """The value of a variable of environment_variables, as it is set now."""
    if name not in environment_variables:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return environment_variables[name]()
