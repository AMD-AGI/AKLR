# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Autonomous iteration loop — autoresearch-inspired kernel optimization.

Inspired by Karpathy's autoresearch and AutoKernel patterns:
- Single-file modification per iteration
- Git keep/revert for experiment isolation
- 5-stage validation pipeline
- Fixed time budget per experiment
- Overnight autonomous iteration
"""

from kernel_agents.loop.runner import IterationLoop

__all__ = ["IterationLoop"]
