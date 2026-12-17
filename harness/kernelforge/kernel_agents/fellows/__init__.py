# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fellow agents — specialized kernel development agents for each backend.

Also includes the specialist agents (reviewer, architect).
"""

from kernel_agents.fellows.base import (
    FELLOW_BACKENDS,
    SPECIALIST_AGENTS,
    build_fellow_definitions,
)

__all__ = ["FELLOW_BACKENDS", "SPECIALIST_AGENTS", "build_fellow_definitions"]
