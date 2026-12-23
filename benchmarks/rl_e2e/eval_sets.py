#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The fixed eval sets of the daily pair and of the L4 convergence runs, built from their public sources and held
to a digest.

    eval_sets.py select --math500 <MATH-500 test.jsonl> [--aime <aime-2024.jsonl>] [--name <manifest name>] --out <manifest.json>
    eval_sets.py derive --from recipes/eval_sets/fixed_eval_v1.json --set math500_100 --name fixed_eval_math500_v2 \\
                        --out recipes/eval_sets/fixed_eval_math500_v2.json
    eval_sets.py build  --manifest <manifest.json> --math500 <test.jsonl> [--aime <aime-2024.jsonl>] --out <dir>
    eval_sets.py check  --manifest <manifest.json> --dir <dir>

Two manifests are kept: fixed_eval_math500_v2 (math500_100 alone: what the daily pair and a new long run are
evaluated on) and fixed_eval_v1 (math500_100 and aime2024: what the golden baseline of 2026-12-21 was evaluated
on, kept so that its scores still read). A manifest of one set is `derive`d from another's: the same problems,
the same file, the same digest of that file, so one built `math500_100.jsonl` serves both. aime2024 left the
daily eval because no problem of it is solved within 8192 response tokens: 0 of 30 at every eval of the baseline.

Two runs are compared problem by problem only if they were asked the same problems, in the same words, in the
same order. The manifest (in this repository) names the problems and the sha256 of each built file; the problems'
text is not kept here. `build` writes the files a run reads (Miles's jsonl: `prompt` as chat messages, `label`)
and refuses a result whose digest is not the manifest's; `check` does the same for files already built.

  math500_100  100 of HuggingFaceH4/MATH-500's 500 problems: those whose sha256(unique_id) sorts first. Chosen
               by a rule that looks at nothing but the id, once; the prompt is the training set's
               (dapo-math-17k) wording around the problem, so that the answer comes boxed
  aime2024     the 30 problems of AIME 2024 as zhuzilin/aime-2024 ships them (Miles's own eval file), unchanged

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MANIFEST_SCHEMA = "rl_eval_sets/1"
MATH500_COUNT = 100
PROMPT_HEAD = ("Solve the following math problem step by step. The last line of your response should be of the form "
               "Answer: \\boxed{$Answer} where $Answer is the answer to the problem.\n\n")  # fmt: skip
PROMPT_TAIL = '\n\nRemember to put your answer on its own line after "Answer:".'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def math500_ids(rows: list[dict], count: int = MATH500_COUNT) -> list[str]:
    """The fixed subset: the `count` problems whose sha256(unique_id) sorts first, in that order."""
    ids = [row["unique_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("MATH-500: a unique_id occurs twice")
    return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:count]


def math500_lines(rows: list[dict], ids: list[str]) -> list[str]:
    by_id = {row["unique_id"]: row for row in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(
            f"MATH-500: {len(missing)} of the manifest's problems are not in the source ({missing[:3]})"
        )
    return [json.dumps({"prompt": [{"role": "user", "content": PROMPT_HEAD + by_id[i]["problem"] + PROMPT_TAIL}],
                        "label": by_id[i]["answer"]}, ensure_ascii=False) for i in ids]  # fmt: skip


def set_digest(sets: list[dict]) -> str:
    """One digest of the whole fixed eval: the files' names and digests, in order."""
    body = json.dumps([[s["name"], s["sha256"], s["problems"]] for s in sets], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def build(manifest: dict, math500: Path, aime: Path | None, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    built = []
    for entry in manifest["sets"]:
        target = out / entry["file"]
        if entry["name"] == "math500_100":
            if sha256_file(math500) != entry["source"]["sha256"]:
                raise ValueError(f"{math500}: not the MATH-500 file the manifest was selected from")
            target.write_text("\n".join(math500_lines(read_jsonl(math500), entry["ids"])) + "\n")
        elif entry["name"] == "aime2024":
            if aime is None:
                raise ValueError("the manifest has aime2024: --aime is needed")
            target.write_bytes(Path(aime).read_bytes())
        else:
            raise ValueError(f"the manifest names a set this builder does not know: {entry['name']}")
        built.append({"name": entry["name"], "file": str(target), "sha256": sha256_file(target),
                      "problems": len(read_jsonl(target))})  # fmt: skip
    problems = check(manifest, out)
    if problems:
        raise ValueError("; ".join(problems))
    return built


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


def manifest_of(name: str, sets: list[dict]) -> dict:
    return {"schema": MANIFEST_SCHEMA, "name": name, "problems": sum(s["problems"] for s in sets),
            "sha256": set_digest(sets), "sets": sets}  # fmt: skip


def derive(source: dict, names: list[str], name: str) -> dict:
    """A manifest of some of another's sets, each as it stands there (its problems, its file and that file's
    digest): what was built for the source serves the derived manifest unchanged."""
    if source.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"the manifest's schema is {source.get('schema')!r}, not {MANIFEST_SCHEMA}")
    by_name = {entry["name"]: entry for entry in source["sets"]}
    missing = [n for n in names if n not in by_name]
    if missing or not names:
        raise ValueError(f"{source.get('name')} has no set {missing} (it has {sorted(by_name)})")
    derived = manifest_of(name, [by_name[n] for n in names])
    return {**derived, "derived_from": {"name": source.get("name"), "sha256": source.get("sha256")}}


def select(math500: Path, aime: Path | None, name: str | None = None) -> dict:
    rows = read_jsonl(math500)
    ids = math500_ids(rows)
    lines = "\n".join(math500_lines(rows, ids)) + "\n"
    sets = [
        {"name": "math500_100", "file": "math500_100.jsonl", "problems": len(ids),
         "sha256": hashlib.sha256(lines.encode()).hexdigest(),
         "source": {"dataset": "HuggingFaceH4/MATH-500", "file": "test.jsonl", "sha256": sha256_file(math500),
                    "rule": f"the {MATH500_COUNT} problems whose sha256(unique_id) sorts first, in that order; "
                            "the prompt is dapo-math-17k's wording around `problem`, the label is `answer`"},
         "ids": ids},
    ]  # fmt: skip
    if aime is not None:
        sets.append({"name": "aime2024", "file": "aime-2024.jsonl", "problems": len(read_jsonl(aime)),
                     "sha256": sha256_file(aime),
                     "source": {"dataset": "zhuzilin/aime-2024", "file": "aime-2024.jsonl", "sha256": sha256_file(aime),
                                "rule": "the file as it ships"}})  # fmt: skip
    return manifest_of(name or ("fixed_eval_v1" if aime is not None else "fixed_eval_math500_v2"), sets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("select", help="write the manifest from the sources (done once for a version)")
    sub.add_argument("--math500", required=True, type=Path)
    sub.add_argument("--aime", type=Path, help="with it the manifest holds aime2024 too (fixed_eval_v1)")
    sub.add_argument(
        "--name", help="the manifest's name (default: fixed_eval_v1 with --aime, else fixed_eval_math500_v2)"
    )
    sub.add_argument("--out", required=True, type=Path)
    sub = commands.add_parser("derive", help="a manifest of some sets of another, each as it stands there")
    sub.add_argument("--from", dest="source", required=True, type=Path)
    sub.add_argument(
        "--set", dest="sets", action="append", required=True, help="a set's name; repeat for more"
    )
    sub.add_argument("--name", required=True)
    sub.add_argument("--out", required=True, type=Path)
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
        if args.command in ("select", "derive"):
            manifest = (
                select(args.math500, args.aime, args.name)
                if args.command == "select"
                else derive(json.loads(args.source.read_text()), args.sets, args.name)
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(manifest, indent=1) + "\n")
            print(
                json.dumps(
                    {
                        "manifest": str(args.out),
                        "problems": manifest["problems"],
                        "sha256": manifest["sha256"],
                    }
                )
            )
            return 0
        manifest = json.loads(args.manifest.read_text())
        if args.command == "build":
            print(
                json.dumps(
                    {
                        "built": build(manifest, args.math500, args.aime, args.out),
                        "sha256": manifest["sha256"],
                    }
                )
            )
            return 0
        problems = check(manifest, args.dir)
        print(json.dumps({"ok": not problems, "problems": problems, "sha256": manifest.get("sha256")}))
        return 1 if problems else 0
    except (OSError, ValueError, KeyError) as error:
        print(f"eval_sets: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
