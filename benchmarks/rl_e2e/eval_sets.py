#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The fixed eval set of the daily pair, built from its public source and held to a digest.

    eval_sets.py build --manifest <manifest.json> --math500 <test.jsonl> --out <dir>
    eval_sets.py check --manifest <manifest.json> --dir <dir>

The arms are compared problem by problem, so they must be asked the same problems, in the same words and order. The
manifest (recipes/eval_math500_100.json) names the problems and the sha256 of the built file; the text is not kept in
this repository.

math500_100 is the 100 problems of HuggingFaceH4/MATH-500 whose sha256(unique_id) sorts first, in the wording of the
training set (dapo-math-17k), so that the answer comes boxed.

Standard library only: a pod runs `check` by the file's path, before anything is on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROMPT = """\
Solve the following math problem step by step. The last line of your response should be of the form \
Answer: \\boxed{$Answer} where $Answer is the answer to the problem.

%s

Remember to put your answer on its own line after "Answer:"."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(manifest: dict, math500: Path, out: Path) -> None:
    if sha256_file(math500) != manifest["source"]["sha256"]:
        raise ValueError(f"{math500} is not the MATH-500 file the manifest was selected from")
    rows = {row["unique_id"]: row for row in map(json.loads, math500.read_text().splitlines())}
    lines = []
    for problem in (rows[unique_id] for unique_id in manifest["ids"]):
        prompt = [{"role": "user", "content": PROMPT % problem["problem"]}]
        lines.append(json.dumps({"prompt": prompt, "label": problem["answer"]}, ensure_ascii=False) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / manifest["file"]).write_text("".join(lines))
    check(manifest, out)


def check(manifest: dict, directory: Path) -> None:
    """A ValueError where the directory's file is not the manifest's set."""
    path = directory / manifest["file"]
    if (found := sha256_file(path)) != manifest["sha256"]:
        raise ValueError(f"{path} has the sha256 {found[:12]}, the manifest {manifest['sha256'][:12]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("build", help="write the set's file from its source, held to the manifest")
    sub.add_argument("--manifest", required=True, type=Path)
    sub.add_argument("--math500", required=True, type=Path)
    sub.add_argument("--out", required=True, type=Path)
    sub = commands.add_parser("check", help="whether a directory holds the manifest's set")
    sub.add_argument("--manifest", required=True, type=Path)
    sub.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text())
        if args.command == "build":
            build(manifest, args.math500, args.out)
        else:
            check(manifest, args.dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"eval_sets: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"{manifest['name']}: {len(manifest['ids'])} problems, as the manifest has them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
