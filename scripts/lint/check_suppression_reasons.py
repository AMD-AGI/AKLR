# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check that every lint suppression names its rules and gives a reason.

A suppression is a `noqa` comment for ruff or a `type: ignore` comment for mypy. The accepted forms are in
docs/code_style.md.

Usage: python3 scripts/lint/check_suppression_reasons.py <file.py>...
"""

import re
import sys
import tokenize
from pathlib import Path

NOQA = re.compile(r"\bnoqa\b")
NOQA_WITH_REASON = re.compile(r"#\s*noqa: [A-Z]+[0-9]+(, ?[A-Z]+[0-9]+)* - \S")
TYPE_IGNORE = re.compile(r"#\s*type:\s*ignore\b")
TYPE_IGNORE_WITH_REASON = re.compile(r"#\s*type:\s*ignore\[[a-z0-9, -]+\]\s+#\s*\S")


def find_violations(path: Path) -> list[str]:
    """Find the suppression comments of a file that lack a rule or a reason.

    Args:
        path: A Python source file.

    Returns:
        One message per violation, each starting with the file and line.
    """
    violations = []
    with tokenize.open(path) as source:
        try:
            comments = [
                token for token in tokenize.generate_tokens(source.readline) if token.type == tokenize.COMMENT
            ]
        except (tokenize.TokenError, SyntaxError) as error:
            return [f"{path}: cannot be read as Python: {error}"]
    for comment in comments:
        line = comment.start[0]
        if NOQA.search(comment.string) and not NOQA_WITH_REASON.search(comment.string):
            violations.append(f"{path}:{line}: write `# noqa: <rule> - <reason>`")
        if TYPE_IGNORE.search(comment.string) and not TYPE_IGNORE_WITH_REASON.search(comment.string):
            violations.append(f"{path}:{line}: write `# type: ignore[<code>]  # <reason>`")
    return violations


def main(paths: list[str]) -> int:
    """Check the files given and report every violation.

    Args:
        paths: The files to check.

    Returns:
        The process exit code: 1 if a file has a violation, else 0.
    """
    violations = [violation for path in paths for violation in find_violations(Path(path))]
    for violation in violations:
        sys.stderr.write(violation + "\n")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
