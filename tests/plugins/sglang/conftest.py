# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the sglang plugin's tests share. Each test module skips itself where sglang is not installed, so
sglang is imported here inside the fixture only.
"""

import pytest


@pytest.fixture(autouse=True)
def no_hooks_left():
    """sglang's hooks are those of the test alone: none before it, none left after."""
    from sglang.srt.plugins.hook_registry import HookRegistry

    HookRegistry.reset()
    yield
    HookRegistry.reset()
