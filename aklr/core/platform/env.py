# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import os
from collections.abc import Iterator, Mapping


def env_flag(name: str, default: bool = True) -> bool:
    """Whether the switch, an environment variable such as AKLR_PLUGIN, is on: 1 or 0, default where it is
    not set; anything else raises.
    """
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: a switch is 0 or 1")
    return value == "1"


@contextlib.contextmanager
def environment_set(env: Mapping[str, str]) -> Iterator[None]:
    """Meanwhile os.environ has env set; after, each variable is as it was."""
    before = {name: os.environ.get(name) for name in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
