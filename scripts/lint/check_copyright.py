# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fail on a Python file whose top lines lack the MIT SPDX line and the AMD copyright line."""

import re
import sys
from pathlib import Path

HEADER_LINES = 10
SPDX_MIT = re.compile(r"#+\s*SPDX-License-Identifier:\s*MIT\s*#*")
COPYRIGHT = re.compile(
    r"#+\s*Copyright \([Cc]\) (?P<start>\d{4})(?:-(?P<end>\d{4}))?, Advanced Micro Devices, Inc\."
    r"(?: All rights reserved\.|:)\s*#*"
)
THIRD_PARTY = re.compile(r"#+\s*(SPDX-License-Identifier:\s*Apache-2\.0|Created by OpenAI)\b")


def check(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        return []
    lines = text.splitlines()
    if lines[0].startswith("#!"):
        lines = lines[1:]
    top = [line.strip() for line in lines[:HEADER_LINES]]
    if any(THIRD_PARTY.match(line) for line in top):
        return []
    errors = []
    if not any(SPDX_MIT.fullmatch(line) for line in top):
        errors.append(f"{path}: missing '# SPDX-License-Identifier: MIT' in the first {HEADER_LINES} lines")
    copyrights = [match for line in top if (match := COPYRIGHT.fullmatch(line))]
    if not copyrights:
        errors.append(
            f"{path}: missing '# Copyright (C) <YYYY|YYYY-YYYY>, Advanced Micro Devices, Inc. All rights reserved.'"
            f" in the first {HEADER_LINES} lines"
        )
    for match in copyrights:
        start, end = int(match["start"]), int(match["end"] or match["start"])
        if start > end:
            errors.append(f"{path}: copyright year range {start}-{end} ends before it starts")
    return errors


def main() -> int:
    errors = [error for path in sys.argv[1:] for error in check(path)]
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
