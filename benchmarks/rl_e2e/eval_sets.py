#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The fixed eval sets of the daily pair and of the long runs, built from their public sources and held to a digest.

    eval_sets.py build --manifest <manifest.json> --math500 <test.jsonl> [--aime <aime-2024.jsonl>] --out <dir>
    eval_sets.py check --manifest <manifest.json> --dir <dir>

Runs are compared problem by problem, so they must be asked the same problems, in the same words and order. A
manifest (recipes/eval_sets/) names the problems and the sha256 of each built file; the text is not kept in this
repository.

  math500_100  the 100 problems of HuggingFaceH4/MATH-500 whose sha256(unique_id) sorts first, in the wording of
               the training set (dapo-math-17k), so that the answer comes boxed
  aime2024     zhuzilin/aime-2024 as it ships

Standard library only: a pod runs `check` by the file's path, before anything is on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MANIFEST_SCHEMA = "rl_eval_sets/1"
PROMPT_HEAD = ("Solve the following math problem step by step. The last line of your response should be of the form "
               "Answer: \\boxed{$Answer} where $Answer is the answer to the problem.\n\n")  # fmt: skip
PROMPT_TAIL = '\n\nRemember to put your answer on its own line after "Answer:".'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def math500_lines(rows: list[dict], ids: list[str]) -> list[str]:
    by_id = {row["unique_id"]: row for row in rows}
    return [json.dumps({"prompt": [{"role": "user", "content": PROMPT_HEAD + by_id[i]["problem"] + PROMPT_TAIL}],
                        "label": by_id[i]["answer"]}, ensure_ascii=False) for i in ids]  # fmt: skip


def set_digest(sets: list[dict]) -> str:
    """One digest of the whole fixed eval: its sets' names, digests and sizes, in order."""
    body = json.dumps([[s["name"], s["sha256"], s["problems"]] for s in sets], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def build(manifest: dict, math500: Path, aime: Path | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for entry in manifest["sets"]:
        target = out / entry["file"]
        if entry["name"] == "math500_100":
            if sha256_file(math500) != entry["source"]["sha256"]:
                raise ValueError(f"{math500}: not the MATH-500 file the manifest was selected from")
            target.write_text("\n".join(math500_lines(read_jsonl(math500), entry["ids"])) + "\n")
        elif aime is None:
            raise ValueError(f"the manifest has {entry['name']}: --aime is needed")
        else:
            target.write_bytes(aime.read_bytes())
    if problems := check(manifest, out):
        raise ValueError("; ".join(problems))


def check(manifest: dict, directory: Path) -> list[str]:
    """Why the files in a directory are not the manifest's sets (empty: they are)."""
    if manifest.get("schema") != MANIFEST_SCHEMA:
        return [f"the manifest's schema is {manifest.get('schema')!r}, not {MANIFEST_SCHEMA}"]
    problems = []
    for entry in manifest["sets"]:
        path = Path(directory) / entry["file"]
        if not path.is_file():
            problems.append(f"{entry['file']} is not in {directory}")
            continue
        digest, count = sha256_file(path), len(read_jsonl(path))
        if digest != entry["sha256"] or count != entry["problems"]:
            problems.append(f"{entry['file']}: sha256 {digest[:12]} with {count} problems, the manifest has "
                            f"{entry['sha256'][:12]} with {entry['problems']}")  # fmt: skip
    if not problems and set_digest(manifest["sets"]) != manifest["sha256"]:
        problems.append("the manifest's own digest is not that of its sets")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("build", help="write the sets' files from the sources, held to the manifest")
    sub.add_argument("--manifest", required=True, type=Path)
    sub.add_argument("--math500", required=True, type=Path)
    sub.add_argument("--aime", type=Path, help="needed when the manifest has aime2024")
    sub.add_argument("--out", required=True, type=Path)
    sub = commands.add_parser("check", help="whether a directory's files are the manifest's sets")
    sub.add_argument("--manifest", required=True, type=Path)
    sub.add_argument("--dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text())
        if args.command == "build":
            build(manifest, args.math500, args.aime, args.out)
            problems = []
        else:
            problems = check(manifest, args.dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"eval_sets: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": not problems, "problems": problems, "sha256": manifest["sha256"]}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
