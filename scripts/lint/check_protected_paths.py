#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Reject a change to a protected path: pre-commit passes the changed files its hook's ``files`` matches.

A code owner approves such a change before it is made. CI then runs with ``PROTECTED_PATHS_APPROVED=1``,
set from the pull request's ``protected-paths:approved`` label."""

import os
import sys


def main(paths: list[str]) -> int:
    if not paths or os.environ.get("PROTECTED_PATHS_APPROVED") == "1":
        return 0
    lines = [f"{path}: protected, not to be changed" for path in paths]
    lines.append(
        "Stop and tell a code owner (.github/CODEOWNERS) which files, what change, and why there is no way "
        "around it. After the approval, say so in the pull request, whose `protected-paths:approved` label "
        "lets CI pass; locally, PROTECTED_PATHS_APPROVED=1."
    )
    print("\n".join(lines), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
