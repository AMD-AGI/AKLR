# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Workspace management — repo structure, worktrees, and inter-agent coordination.

A repo may hold several kernel backends; ``RepoWorkspace`` maps each backend to its
directories when the workspace is given those mappings (none are built in).

Fellows need:
  1. To know WHERE their backend's code lives
  2. Git worktrees for parallel work without conflicts
  3. To coordinate when changes cross backend boundaries
  4. Shared artifact registry (compiled .so, benchmark results)
"""

from kernel_agents.workspace.coordinator import FellowCoordinator
from kernel_agents.workspace.repo import BackendMapping, RepoWorkspace
from kernel_agents.workspace.worktree import WorktreeManager

__all__ = ["BackendMapping", "FellowCoordinator", "RepoWorkspace", "WorktreeManager"]
