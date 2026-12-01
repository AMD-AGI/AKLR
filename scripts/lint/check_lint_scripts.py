# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check that every script a pre-commit hook runs is under scripts/lint/: run from the repository root."""

import re
import shlex
import sys
from pathlib import Path

CONFIG = Path(".pre-commit-config.yaml")
ENTRY = re.compile(r"^\s*entry:\s*(.+)$")
SCRIPT = re.compile(r"\.(py|sh)$")


def main() -> int:
    errors = []
    for number, line in enumerate(CONFIG.read_text().splitlines(), 1):
        if match := ENTRY.match(line):
            for token in shlex.split(match[1], comments=True):
                if SCRIPT.search(token) and not token.startswith("scripts/lint/"):
                    errors.append(f"{CONFIG}:{number}: {token}: a hook's script goes under scripts/lint/")
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
