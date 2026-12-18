# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check that every file starts with the license line and the copyright line.

A shebang line may come before them.

Usage: python3 scripts/lint/check_license_header.py <file>...
"""

import re
import sys
from pathlib import Path

LICENSE_LINE = "# SPDX-License-Identifier: MIT"
COPYRIGHT_LINE = re.compile(
    r"# Copyright \(C\) \d{4}(-\d{4})?, Advanced Micro Devices, Inc\. All rights reserved\."
)


def has_license_header(path: Path) -> bool:
    """Tell whether a file starts with the license line and the copyright line.

    Args:
        path: The file to read.

    Returns:
        True if the two lines are the file's first, or its first after a shebang line.
    """
    lines = path.read_text().splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    return len(lines) >= 2 and lines[0] == LICENSE_LINE and COPYRIGHT_LINE.fullmatch(lines[1]) is not None


def main(paths: list[str]) -> int:
    """Check the files given and report each one without the header.

    Args:
        paths: The files to check.

    Returns:
        The process exit code: 1 if a file lacks the header, else 0.
    """
    missing = [path for path in paths if not has_license_header(Path(path))]
    for path in missing:
        sys.stderr.write(f"{path}:1: start the file with the license line and the copyright line\n")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
