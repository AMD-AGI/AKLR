# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Show the summary of an evaluation on the page of a GitHub job, shortened where it is too long.

GitHub shows nothing of a page over 1024 KiB, as the one of many failed kernels can be. Of such a summary the
rows of the workloads that passed are left out, and if it is still too long it is cut.

Usage: python3 .github/scripts/step_summary.py <$GITHUB_STEP_SUMMARY> <summary.md> <artifact>
"""

import sys
from pathlib import Path

LIMIT = 1000 * 1024  # bytes: GitHub's is 1024 KiB, for all a step writes


def shorten(text: str, artifact: str) -> str:
    """Shorten a summary to LIMIT, and say in which artifact it is whole."""
    lines = text.splitlines(keepends=True)
    kept = [line for line in lines if "| passed |" not in line]
    note = (
        f"> Too long for GitHub: {len(lines) - len(kept)} workloads that passed are left out, and what is"
        f" over {LIMIT // 1024} KiB. It is whole in summary.md of the artifact `{artifact}`.\n\n"
    )
    data = (note + "".join(kept)).encode()
    return data[: data.rfind(b"\n", 0, LIMIT) + 1].decode()


def main(page: Path, summary: Path, artifact: str) -> None:
    """Append the summary to the page, if the evaluation came to write one."""
    if summary.is_file():
        text = summary.read_text()
        with page.open("a") as file:
            file.write(text if len(text.encode()) <= LIMIT else shorten(text, artifact))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
