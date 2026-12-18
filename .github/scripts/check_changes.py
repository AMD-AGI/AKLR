# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tell a reviewer that a pull request changes the framework or a result file.

A pull request that adds an operator, a model or a kernel changes files of ALLOWED alone. Every other file
is the framework's. A result file is written by CI alone. A symlink or a submodule is told as well: one named
results would have the runtime read result files kept under another name.

The check only tells. It fails so that a reviewer sees it, and whether the changes are meant is the
reviewer's to say. docs/ci.md tells where it runs.

Usage: git diff --raw --no-renames main...HEAD | python3 .github/scripts/check_changes.py
"""

import re
import sys

# What a pull request may change: the directories of operators and of models, a module each line, and the
# lists of what the plugins take over. `*` is one directory or file name, `**` is whatever is below.
ALLOWED = (
    "aklr/plugins/aiter/*/**",
    "aklr/plugins/sglang/kernels/*/**",
    "aklr/plugins/sglang/layers/*/**",
    "aklr/plugins/sglang/models/*/**",
    "aklr/plugins/sglang/monokernels/*/**",
    "aklr/plugins/vllm/custom_ops/*/**",
    "aklr/plugins/vllm/pluggable_layers/*/**",
    "aklr/plugins/vllm/models/*/**",
    "aklr/plugins/*/PLUGIN_LIST.md",
)
RESULTS_DIRECTORY = "results"
LINK_MODES = ("120000", "160000")  # git's modes of a symlink and of a submodule


def _as_regex(pattern: str) -> re.Pattern[str]:
    pieces = {"**": ".+", "*": "[^/]+"}
    return re.compile("".join(pieces.get(part, re.escape(part)) for part in re.split(r"(\*\*|\*)", pattern)))


_ALLOWED = tuple(_as_regex(pattern) for pattern in ALLOWED)


def is_allowed(path: str) -> bool:
    """Tell whether a file is one a pull request may change: it matches a pattern of ALLOWED.

    Args:
        path: The file, from the repository's root, with `/` between its parts.
    """
    return any(pattern.fullmatch(path) for pattern in _ALLOWED)


def is_result(path: str) -> bool:
    """Tell whether a file is under a results directory.

    Args:
        path: The file, from the repository's root, with `/` between its parts.
    """
    return RESULTS_DIRECTORY in path.split("/")[:-1]


def changed_files(raw: list[str]) -> dict[str, str]:
    """Read the lines of `git diff --raw --no-renames`.

    Args:
        raw: The lines, each `:<mode before> <mode after> <hash before> <hash after> <status>`, a tab, and
            the file.

    Returns:
        The mode after the change of each file changed. A file renamed is there by both of its names.

    Raises:
        ValueError: A line is not of that form.
    """
    modes = {}
    for line in raw:
        described, _, path = line.partition("\t")
        fields = described.split()
        if not line.startswith(":") or len(fields) != 5 or not path:
            raise ValueError(f"not a line of git diff --raw --no-renames: {line!r}")
        modes[path] = fields[1]
    return modes


def main(raw: list[str]) -> int:
    """Write what a reviewer has to look at, as Markdown: a GitHub job shows it as its summary.

    Args:
        raw: The lines of `git diff --raw --no-renames` between the base branch and the pull request.

    Returns:
        The process exit code: 1 if there is something for a reviewer to look at, else 0.
    """
    modes = changed_files(raw)
    told = {
        "Outside the directories of operators and of models, so the framework's:": [
            path for path in modes if not is_allowed(path)
        ],
        "Result files, which only CI writes:": [
            path for path in modes if is_allowed(path) and is_result(path)
        ],
        "Symlinks and submodules, which can stand for a results directory kept under another name:": [
            path for path, mode in modes.items() if mode in LINK_MODES
        ],
    }
    if not any(told.values()):
        sys.stdout.write("Change check: nothing for a reviewer to look at.\n")
        return 0
    lines = ["### Change check: a reviewer has to look at these files", ""]
    for what, paths in told.items():
        if paths:
            lines += [what, "", *(f"- `{path}`" for path in sorted(paths)), ""]
    lines.append("The check only tells. Whether these changes are meant is the reviewer's to say.")
    sys.stdout.write("\n".join(lines) + "\n")
    return 1


if __name__ == "__main__":
    sys.exit(main([line.rstrip("\n") for line in sys.stdin if line.strip()]))
