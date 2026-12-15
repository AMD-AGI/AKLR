"""validation_shards.py: the matrix of AKLR-CI's static-validation jobs (sanitize and verify, no GPU).

    python validation_shards.py --report AUDIT_REPORT

Prints {"include": [{"stack", "index", "count"}, ...]} from code-lint's audit report: a stack is in it when it
validates any of the report's bench paths, its own plugins' or, in the sglang and vllm images, aklr/plugins/aiter's,
in as many shards as its workloads need, up to MAX_SHARDS: the runners' capacity sets how many run at once. Each
shard runs `python -m aklr validate --validators sanitize,verify --shard INDEX/COUNT` on each scope of its stack,
which splits that scope by the same weight, schema_weight. Runs in code-lint after its audit, before any stack
image, with what the audit installed (requirements/lint.txt and CPU torch) and the checkout on PYTHONPATH.

A schema weighs its workloads when it has a kernel, nothing otherwise: sanitize and verify extract and judge each
workload of each kernel (ExtractionSession.kernel_schemas). One 6-worker job takes 3 to 6 hours on
aklr/plugins/aiter's 5494 workloads, at least 15 a minute: a shard of 2400 ends within its 180 minutes with the
installs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from aklr.core.validation.validators.validation_scope import schema_weight

SHARD_WORKLOADS = 2400
# What each stack's image validates: its plugins (the report), then aklr/plugins/aiter (the check).
STACK_DIRECTORIES = {
    "aiter": ("aklr/plugins/aiter",),
    "sglang": ("aklr/plugins/sglang", "aklr/plugins/aiter"),
    "vllm": ("aklr/plugins/vllm", "aklr/plugins/aiter"),
}
# The shards of all stacks are one matrix: "A matrix will generate a maximum of 256 jobs per workflow run."
MAX_SHARDS = 256 // len(STACK_DIRECTORIES)


def under(paths: list[str], directory: str) -> list[str]:
    return [path for path in paths if path.startswith(directory + "/")]


def plan(audit_report: Path) -> dict:
    bench_paths = json.loads(audit_report.read_text(encoding="utf-8"))["bench_paths"]
    stack_paths = {
        stack: [path for directory in directories for path in under(bench_paths, directory)]
        for stack, directories in STACK_DIRECTORIES.items()
    }
    unplaced = sorted(set(bench_paths).difference(*stack_paths.values()))
    if unplaced:
        sys.exit(f"no stack validates {', '.join(unplaced)}")
    include = []
    for stack, paths in stack_paths.items():
        if not paths:
            continue
        try:
            workloads = sum(schema_weight(Path(path)) for path in paths)
        except FileNotFoundError as error:
            sys.exit(f"{error.filename}: no schema file in {Path.cwd()}")
        count = min(MAX_SHARDS, max(1, math.ceil(workloads / SHARD_WORKLOADS)))
        include += [{"stack": stack, "index": index, "count": count} for index in range(count)]
    return {"include": include}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="validation_shards.py", description="print the static jobs' matrix")
    parser.add_argument("--report", type=Path, required=True, help="code-lint's audit report.json")
    args = parser.parse_args(argv)
    print(json.dumps(plan(args.report)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
