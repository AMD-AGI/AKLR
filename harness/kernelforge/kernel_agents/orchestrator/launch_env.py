# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Environment preparation for launching the Claude Agent SDK subprocess.

Claude Code clips background tasks at a 600s default ceiling, and the orchestrator's fellows
run long build/bench sweeps as background tasks that can exceed it. Lifting the ceiling keeps
a long-running sweep from being clipped before it finishes.

Pure and idempotent so it can be unit-tested and applied at the single SDK-launch funnel
without side effects beyond the env dict it is handed.
"""

from __future__ import annotations

BG_CEILING_VAR = "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"


def ensure_bg_ceiling(env, *, value: str = "0") -> None:
    """Ensure the background-task wait ceiling is lifted (0 = no clip) in ``env``.

    Idempotent and non-clobbering: an explicit value already in the environment is respected
    (an operator may set a finite ceiling on purpose). ``env`` is a mutable mapping such as
    ``os.environ``.
    """
    if not env.get(BG_CEILING_VAR):
        env[BG_CEILING_VAR] = value
