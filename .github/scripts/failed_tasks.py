# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tell which kernels failed a task of an evaluation.

`python -m aklr evaluate` runs the tasks and writes each kernel's results. It exits 0 whatever they are:
what follows from a result is not the evaluation's to say. A workflow runs this script after it, on the
directory it wrote to.

Usage: python3 .github/scripts/failed_tasks.py <directory>
"""

import json
import sys
from pathlib import Path
from typing import Any

KERNELS = "aklr/plugins/**/impls/{arch}/{kernel}.json"  # where a kernel's file is, from the repository's root


def failed_tasks(results: dict[str, Any]) -> list[str]:
    """Tell the tasks a kernel failed, each with its reason.

    Args:
        results: A kernel's results, as its <id>.results.json holds them.

    Returns:
        A line for each task and reason, once however many workloads share it. A task that only measures,
        whose `passed` is null, is not among them.
    """
    found = []
    for workload in results["results"]:
        for task in workload["tasks"]:
            line = f"{task['task']}: {task.get('reason') or 'no reason given'}"
            if task["passed"] is False and line not in found:
                found.append(line)
    return found


def main(directory: Path) -> int:
    """Write the kernels that failed a task, as Markdown: a GitHub job shows it as its summary.

    Args:
        directory: Where the evaluation wrote its <id>.results.json files.

    Returns:
        The process exit code: 1 if a kernel failed a task or there is no result file, else 0.
    """
    files = sorted(directory.glob("*.results.json"))
    if not files:
        sys.stdout.write(f"No result file in {directory}: no kernel was evaluated.\n")
        return 1
    failed = {}  # the kernel's file, or its id where the file is not found -> the tasks it failed
    for file in files:
        results = json.loads(file.read_text())
        found = failed_tasks(results)
        if found:
            kernel = KERNELS.format(arch=results["arch"], kernel=results["kernel"])
            paths = [str(path) for path in Path().glob(kernel)] or [results["kernel"]]
            failed[paths[0]] = found
    if not failed:
        sys.stdout.write(f"{len(files)} kernels evaluated: none failed a task.\n")
        return 0
    lines = [f"### {len(failed)} of {len(files)} kernels failed a task", ""]
    for kernel, found in failed.items():
        lines += [f"- `{kernel}`", *(f"  - {line}" for line in found)]
    sys.stdout.write("\n".join(lines) + "\n")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
