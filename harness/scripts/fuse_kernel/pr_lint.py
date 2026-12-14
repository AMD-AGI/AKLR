"""Before a PR is pushed: the branch checked as main's CI lints it and as its tests run, on the CPU, every error split
into the branch's own and main's.

  fuse_kernel pr-lint --repo DIR --branch REF [--main REF] [--out DIR] [--skip CHECK,...]

The branch's tree and main's are each taken whole (git archive) into OUT and made a repository of one commit: the
tools and tests that ask git for HEAD get one, and nothing of the checkout's own state (untracked files, another
branch's build) is read. Main's lint scripts run on both: tests-scope and tests-layout over tests/, the copyright
header on the Python files the branch changed; ruff check and format on those files (its version against the one
main's requirements/lint.txt pins); each tree's own env-docs; CI's lint job's `python -m aklr export check` and the
audit without a base (every schema); pytest on the directories of the tests the branch changed. An error both trees
give is main's and does not hold the PR; one only the branch gives is the branch's. A line's number is no part of it
(a branch that adds lines above main's own error moves it). Exit 1 where the branch has one.

MiniMax-M3.1's six PR branches on 12-14: tests-scope, layout, copyright and ruff passed on all six; the MSA branch
failed `aklr export check` (two FlyDSL schemas' kernel.requires named no AITER version), which main passed; every
branch's pytest failed six Kimi-K3 tests that failed on main the same way (the node's FlyDSL import).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CHECKS = (
    "tests-scope",
    "tests-layout",
    "copyright",
    "ruff-check",
    "ruff-format",
    "env-docs",
    "export",
    "audit",
    "pytest",
)
_LINE_NO = re.compile(r"^(\S+?):\d+(?::\d+)?:")
_PYTEST = re.compile(r"^(?:FAILED|ERROR) (\S+)")


def run(cmd: list[str], cwd: Path, timeout: int = 3600, env: dict | None = None) -> tuple[int, str]:
    """(rc, stdout and stderr) of `cmd` in `cwd`; a timeout is rc 124."""
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})}
        )
    except subprocess.TimeoutExpired as e:
        return 124, f"timed out after {timeout} s: {' '.join(cmd)}\n{e.stdout or ''}{e.stderr or ''}"
    return p.returncode, p.stdout + p.stderr


def extract(repo: Path, ref: str, dest: Path) -> str:
    """`ref`'s tree in `dest`, a repository of one commit; its commit's sha."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", ref], capture_output=True, text=True, check=True
    )
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", ref], stdout=subprocess.PIPE)
    # owned by whoever unpacks it: on an NFS mount root's chown is refused and tar exits 2
    subprocess.run(["tar", "-x", "--no-same-owner", "-C", str(dest)], stdin=archive.stdout, check=True)
    archive.wait()
    who = ["-c", "user.name=pr-lint", "-c", "user.email=pr-lint@localhost"]
    for cmd in (["init", "-q"], ["add", "-A"], [*who, "commit", "-qm", f"{ref} {sha.stdout.strip()}"]):
        subprocess.run(["git", "-C", str(dest), *cmd], check=True, capture_output=True)
    return sha.stdout.strip()


def changed(repo: Path, main: str, branch: str) -> list[str]:
    """The files the branch adds or changes since it left main."""
    base = subprocess.run(
        ["git", "-C", str(repo), "merge-base", main, branch], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", "--diff-filter=ACMR", base, branch],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [f for f in out.splitlines() if f]


def errors(check: str, rc: int, out: str, root: Path) -> list[str]:
    """A check's error lines, the tree's path taken off; a failing check that printed nothing it names is one line:
    its output's end."""
    text = out.replace(f"{root}/", "").replace(str(root), ".")
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    if check == "pytest":
        found = [m[1] for l in lines if (m := _PYTEST.match(l))]
    elif check == "ruff-check":
        found = [l for l in lines if _LINE_NO.match(l)]
    elif check == "ruff-format":
        found = [l for l in lines if l.startswith("Would reformat")]
    elif check == "audit":
        found = [
            l for l in lines if re.search(r"\b(error|finding|failed|FAIL)\b", l) and "findings: 0" not in l
        ]
    else:
        found = lines
    if rc and not found:
        found = [f"{check} rc={rc}: " + " | ".join(lines[-3:])]
    return found


def split(branch: list[str], main: list[str]) -> tuple[list[str], list[str]]:
    """(the branch's own errors, main's own) of a check's two runs: an error both give, its line number aside, is
    main's."""

    def key(line: str) -> str:
        return _LINE_NO.sub(r"\1:", line)

    known = {key(l) for l in main}
    return [l for l in branch if key(l) not in known], [l for l in branch if key(l) in known]


def lint(repo: Path, branch: str, main: str, out: Path, skip: set[str]) -> dict:
    """Every check on both trees; {check: {"branch": [...], "main": [...], "rc": rc}} and the trees' shas."""
    trees = {"branch": out / "branch", "main": out / "main"}
    shas = {name: extract(repo, ref, trees[name]) for name, ref in (("branch", branch), ("main", main))}
    files = changed(repo, main, branch)
    lint_dir = trees["main"] / "scripts" / "lint"
    py = sys.executable
    code = [f for f in files if f.endswith(".py")]
    headed = [f for f in code if re.match(r"^(aklr|tests|scripts)/", f)]
    tests = sorted({str(Path(f).parent) for f in files if f.startswith("tests/") and f.endswith(".py")})
    report: dict = {"branch": branch, "main": main, "shas": shas, "changed": files, "checks": {}}
    for check in CHECKS:
        if check in skip:
            continue
        runs = {}
        for name, root in trees.items():
            here = [f for f in headed if (root / f).is_file()]
            mine = [f for f in code if (root / f).is_file()]
            dirs = [d for d in tests if (root / d).is_dir()]
            env = {"PYTHONPATH": str(root)}
            if check in ("tests-scope", "tests-layout"):
                cmd = [py, str(lint_dir / f"check_{check.replace('-', '_')}.py")]
            elif check == "copyright":
                cmd = [py, str(lint_dir / "check_copyright.py"), *here] if here else None
            elif check == "ruff-check":
                cmd = ["ruff", "check", "--output-format", "concise", *mine] if mine else None
            elif check == "ruff-format":
                cmd = ["ruff", "format", "--check", *mine] if mine else None
            elif check == "env-docs":
                own = root / "scripts" / "lint" / "gen_env_docs.py"
                cmd = [py, str(own), "--check"] if own.is_file() else None
            elif check == "export":
                cmd = [py, "-m", "aklr", "export", "check"] if (root / "aklr").is_dir() else None
            elif (
                check == "audit"
            ):  # its report inside the tree: the tree's path comes off both runs' lines alike
                audit = root / ".pr_lint_audit"
                shutil.rmtree(audit, ignore_errors=True)
                cmd = [py, "-m", "aklr", "validate", "--validators", "audit", "--out", str(audit)]
                cmd = cmd if (root / "aklr").is_dir() else None
            else:  # pytest
                cmd = [py, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *dirs] if dirs else None
            if cmd is None:
                runs[name] = (0, [])
                continue
            rc, text = run(cmd, root, env=env)
            runs[name] = (rc, errors(check, rc, text, root))
        own, mains = split(runs["branch"][1], runs["main"][1])
        report["checks"][check] = {"rc": runs["branch"][0], "branch": own, "main": mains}
    pins = trees["main"] / "requirements" / "lint.txt"
    pinned = pins.read_text() if pins.is_file() else ""
    want = re.search(r"^ruff==(\S+)", pinned, re.M)
    have = run(["ruff", "--version"], out)[1].split()[-1:] if shutil.which("ruff") else []
    report["ruff"] = {"pinned": want[1] if want else None, "here": have[0] if have else None}
    return report


def render(report: dict) -> str:
    """The report as text: a line a check, the branch's own errors under it."""
    shas = report["shas"]
    out = [
        f"pr-lint {report['branch']} {shas['branch'][:9]} against {report['main']} {shas['main'][:9]}: "
        f"{len(report['changed'])} files changed"
    ]
    ruff = report.get("ruff") or {}
    if ruff.get("pinned") and ruff.get("here") != ruff["pinned"]:
        out.append(
            f"(!) ruff {ruff.get('here')} here, main pins {ruff['pinned']}: its verdicts may differ from CI's"
        )
    for check, r in report["checks"].items():
        verdict = "FAIL" if r["branch"] else "pass"
        out.append(f"  {check:12s} {verdict}: {len(r['branch'])} the branch's, {len(r['main'])} main's own")
        out += [f"      {l}" for l in r["branch"][:30]]
        if len(r["branch"]) > 30:
            out.append(f"      ... {len(r['branch']) - 30} more")
    held = [c for c, r in report["checks"].items() if r["branch"]]
    out.append(f"the branch's own errors: {', '.join(held) if held else 'none'}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel pr-lint", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True, help="a checkout that has both refs")
    ap.add_argument("--branch", required=True)
    ap.add_argument("--main", default="origin/main", help="what the PR goes into (fetch it first)")
    ap.add_argument(
        "--out", type=Path, default=Path("pr_lint"), help="the two trees and report.{txt,json} here"
    )
    ap.add_argument("--skip", default="", help=f"checks left out, comma-separated, of: {', '.join(CHECKS)}")
    args = ap.parse_args(argv)
    skip = {s for s in args.skip.split(",") if s}
    unknown = skip - set(CHECKS)
    if unknown:
        ap.error(f"no check {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    report = lint(args.repo.resolve(), args.branch, args.main, args.out.resolve(), skip)
    text = render(report)
    (args.out / "report.txt").write_text(text + "\n")
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(text)
    return 1 if any(r["branch"] for r in report["checks"].values()) else 0
