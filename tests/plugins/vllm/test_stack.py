# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A vLLM step's frames in a chunk of their own."""

from aklr.plugins.vllm.stack import roomy


def test_roomy_calls_through():
    assert roomy(lambda *args, **kwargs: (args, kwargs), 1, 2, k=3) == ((1, 2), {"k": 3})
