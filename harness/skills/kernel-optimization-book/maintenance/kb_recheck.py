#!/usr/bin/env python3
"""Run the book's test cases again on this GPU and report every place whose outcome changed.

    python maintenance/kb_recheck.py                  # every frozen test case
    python maintenance/kb_recheck.py --shard 3/8      # the third of eight equal parts (one GPU of eight)
    python maintenance/kb_recheck.py --only small_m   # the test cases whose path holds the text
    python maintenance/kb_recheck.py --from flips.txt # the test cases a file lists (those of an earlier run)
    python maintenance/kb_recheck.py --list           # what would run, and how many places each holds

A statement of the book that gives a number names, in its evidence line, the test case that measures it
(`checks/<order>/check_<k>.py`). Beside each test case is its frozen result (`check_<k>.expected.json`): per place
(a shape, two arms) who was faster, or that the two tied, as two GPUs agreed when the statement was written. This
script runs each test case again and compares: one process at 8 rounds first, three processes at the test case's
own rounds for a test case whose first run differed. A place whose outcome changed is a FLIP: the statement
resting on it is no longer shown by its test case, on this stack, and the page has to be read again. A comparison
that only moved across the 2% tie line, its ratio within 2% of the frozen one, is listed as a DRIFT and does not
fail the run: two GPUs read the same pair that far apart.

It needs a GPU, the kernel library this book is kept in installed from this checkout, and the layout the test
cases were written against, which it makes with symbolic links when the paths are free:

    /exp/kbcheck.py      -> checks/kbcheck.py (the harness: schema, inputs, paired timing, verdicts)
    /exp/aklr            -> the checkout
    /shared/checks       -> checks/
    /shared/ab_kernels   -> checks/kernels/ (kernels several test cases use as arms)

Exit status: 0 every place as expected, 2 a place flipped, 1 a test case did not run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent
CHECKS = BOOK / "checks"


def checkout() -> Path:
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise SystemExit("no checkout above the book: the test cases load delivered kernels from it")


def layout(root: Path) -> None:
    """The fixed paths the test cases name, as links into this checkout; an occupied path must already be one."""
    wanted = {
        Path("/exp/kbcheck.py"): CHECKS / "kbcheck.py",
        Path("/exp/aklr"): root,
        Path("/shared/checks"): CHECKS,
        Path("/shared/ab_kernels"): CHECKS / "kernels",
    }
    for link, target in wanted.items():
        if link.exists() or link.is_symlink():
            if link.resolve() != target.resolve():
                raise SystemExit(
                    f"{link} exists and is not {target}: run in a container where /exp and /shared "
                    "are free, or bind the checkout there"
                )
            continue
        try:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
        except OSError as error:
            raise SystemExit(
                f"cannot create {link} -> {target} ({error}): run in a container, as root"
            ) from error


def frozen() -> list[Path]:
    return sorted(
        check
        for check in CHECKS.glob("*/check_*.py")
        if check.with_name(check.stem + ".expected.json").is_file()
    )


def places(check: Path) -> tuple[int, int]:
    points = json.loads(check.with_name(check.stem + ".expected.json").read_text())["points"]
    return len(points), sum(point["outcome"] == "unstable" for point in points)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shard", default="1/1", help="I/N: the I-th of N equal parts of the test cases")
    parser.add_argument("--only", default="", help="run the test cases whose path holds this text")
    parser.add_argument(
        "--from", dest="listed", type=Path, help="run the test cases this file lists, one path a line"
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/kb_recheck"), help="records and the summary")
    parser.add_argument("--list", action="store_true", help="list what would run and stop")
    parser.add_argument("--timeout", type=int, default=5400, help="seconds one test case may take")
    args = parser.parse_args()
    part, parts = (int(text) for text in args.shard.split("/"))
    listed = (
        {line.strip() for line in args.listed.read_text().splitlines() if line.strip()}
        if args.listed
        else None
    )
    checks = [
        check
        for index, check in enumerate(frozen())
        if index % parts == part - 1
        and args.only in str(check.relative_to(CHECKS))
        and (listed is None or str(check.relative_to(CHECKS)) in listed)
    ]
    if args.list:
        for check in checks:
            count, unstable = places(check)
            print(
                f"{check.relative_to(BOOK)}: {count} places" + (f", {unstable} unstable" if unstable else "")
            )
        print(f"{len(checks)} test cases, {sum(places(check)[0] for check in checks)} places")
        return 0
    root = checkout()
    layout(root)
    import aklr  # noqa: PLC0415 - after the layout, and only when something runs

    if root.resolve() not in Path(aklr.__file__).resolve().parents:
        print(
            f"WARNING: the installed library is {Path(aklr.__file__).parent}, not this checkout ({root}): the "
            "kernels are loaded from the checkout and timed by the installed one"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ, KBCHECK_Q=str(args.out / "q"), KBCHECK_RESULTS=str(args.out), KBCHECK_AKLR=str(root)
    )
    rows = []
    for number, check in enumerate(checks, 1):
        name = str(check.relative_to(CHECKS))
        started = time.time()
        try:
            done = subprocess.run(
                [
                    sys.executable,
                    str(CHECKS / "kbcheck.py"),
                    "regress",
                    str(check),
                    "--out",
                    str(args.out / name.replace("/", "__").removesuffix(".py")),
                ],
                capture_output=True,
                text=True,
                timeout=args.timeout,
                env=env,
                check=False,
            )
            code, text = done.returncode, done.stdout.strip() or done.stderr.strip()[-600:]
        except subprocess.TimeoutExpired:
            code, text = 1, f"ERROR {name}: no result in {args.timeout} s"
        status = {0: "PASS", 2: "FLIP"}.get(code, "ERROR")
        count, unstable = places(check)
        rows.append(
            {
                "check": name,
                "status": status,
                "places": count,
                "unstable": unstable,
                "seconds": round(time.time() - started),
                "detail": text.splitlines()[-3:] if status == "ERROR" else text.splitlines()[1:],
            }
        )
        print(
            f"[{number}/{len(checks)}] {status} {name} ({count} places, {rows[-1]['seconds']} s)", flush=True
        )
        for line in rows[-1]["detail"]:
            print(f"    {line}")
        (args.out / "recheck.json").write_text(
            json.dumps(
                {
                    "shard": args.shard,
                    "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "rows": rows,
                },
                indent=1,
            )
            + "\n"
        )
    tally = {status: sum(row["status"] == status for row in rows) for status in ("PASS", "FLIP", "ERROR")}
    drifts = sum(line.startswith("DRIFT ") for row in rows for line in row["detail"])
    print(
        f"{len(rows)} test cases: {tally['PASS']} as expected, {tally['FLIP']} with a flipped place, "
        f"{tally['ERROR']} did not run; {sum(row['places'] for row in rows)} places, {drifts} drifted across the "
        f"tie line; summary in {args.out / 'recheck.json'}"
    )
    return 2 if tally["FLIP"] else (1 if tally["ERROR"] else 0)


if __name__ == "__main__":
    sys.exit(main())
