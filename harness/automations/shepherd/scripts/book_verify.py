"""The GPU check of a weekly book change: the claims its agent wrote down, measured twice and judged by rule.

For each statement of its change that only a GPU can confirm, the agent of weekly-book-update writes a claim into
`manifest.json` beside its tests: where the change is (the page, its text before and after), how it is measured
and what the measurement must show. No model reads what is measured: this script runs what the manifest names,
twice when resources allow, and decides by the claim's own conditions.

    book_verify.py check   --manifest M [--book DIR] [--base REF]   the manifest is well formed, its texts where it says
    book_verify.py run     --manifest M --out DIR [--gpus 0-7] [--minutes 140] [--run-minutes 30]
    book_verify.py residue --manifest M --results R [--book DIR] [--base REF]   no unconfirmed claim's new text is left
    book_verify.py forbidden --base REF                                    no line the change adds names a test or a run
    book_verify.py outside --base REF                                      no file the change touches is outside ALLOWED
    book_verify.py uncovered --base REF                 no delivered kernel the case pages covered is left without one
    book_verify.py unclaimed --manifest M --base REF    no measured number the change adds is left out of every claim

A claim:

    {"id": "c1", "page": "gemm/small_m.md", "old": "<the text before, or empty>", "new": "<the text after>",
     "copies": [{"page": "patterns/x.md", "old": "...", "new": "..."}],
     "test": {"kind": "validate", "under": "aklr/plugins/...", "where": {"m": [8, 16]}},
     "expect": [{"value": "speedup", "op": ">=", "bound": 1.05}]}

`copies` (optional) are the other places the change states the same thing: another page, an index row, the evidence
line it rests on. A claim stands or falls with all of them: `residue` checks each.

An `expect` may take `at`, a validate claim's workloads by axis like `where` (`{"m": 1}`), and holds on their values
alone: a sentence that gives a number at one size is checked at that size. An `expect` of op `range`, `bound` [low,
high], holds when the smallest value lies within `tolerance` (default 4%)
of `low` and the largest within it of `high`: the values span the stated range. A claim whose new text changes a
number gives `old_expect`, what the old text's numbers would have to show: a claim both runs find meeting its
`old_expect` as well is NOT_RUN, a check that cannot tell the old text from the new.

`kind` is `validate`: `python -m aklr validate --validators audit,bench --under <under>`, the ruler AKLR's CI times
with, whose values are lists over the matching workloads (`speedup`, `candidate_ms`, `opponent_ms`); or `script`:
`python3 <file>` from the manifest's folder, which prints one line `BOOK_VERIFY {"values": {...}}`. An `expect`
holds for a list when it holds for every element; `op` is one of >=, <=, >, <, ==, within (`bound` [low, high]).

A script declares the number of simultaneous GPUs in test.ranks (default 1). The contract sets it for validate.
Single-rank checks use two GPUs independently. A multi-rank check has the node to itself and repeats
in two separate processes, reusing its group when two disjoint groups do not fit. A claim is PASS when both runs
completed and met every `expect`; FAIL when both
completed and missed the same one; NOT_RUN otherwise: a run that failed, timed out, matched no workload or gave no
finite value, an `expect` one met and the other missed, or a claim the time limit left unstarted. Its `cause` tells
these apart (CAUSES): only `undecided` was measured. The check's `outcome` is `measured` when a claim was; when none
was, `infrastructure` if the required GPUs were unavailable, which is tried again
(book_week.py), else `unmeasured`: the tests' own failures, the same on a second try. Each GPU is tried before the
first claim and after a run that failed on it, and one that does not work takes no more claims: the two left of two
such pairs go on as one. `results.json` also
holds the claims' `attempt` and `claims_run` as the hand-over's `phase.json` gives them, and, for the evidence lines, the date, the platform the runs saw (the GPU, ROCm, torch, aiter, FlyDSL) and
how a validate claim was timed (`ruler`).
"""

import argparse
import contextlib
import fnmatch
import json
import math
import os
import queue
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[4]
BOOK = Path("harness/skills/kernel-optimization-book")
MAX_CLAIMS = 40
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
OPS = (">=", "<=", ">", "<", "==", "within", "range")
# How far a measured end of a stated range may lie from it: two GPUs read the same kernel within 3%, a control
# within 3.5% (12-11, MI355X), so 4% tells a right number from one a few percent off.
TOLERANCE, MAX_TOLERANCE = 0.04, 0.10
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
KINDS = ("validate", "script")
VALIDATE_VALUES = ("speedup", "candidate_ms", "opponent_ms")
# How a validate claim's values are timed, in words, for the evidence lines the update writes: the bench's clock
# (aklr/core/utils/testing.py, bench_cudagraph) and its speedup (the bench's Comparison), with the kernel time this
# script keeps (the median of the trials).
VALIDATE_RULER = (
    "each call's kernel time from a kernel trace in a CUDA graph of about 20 ms of calls replayed 10 times, the L2 "
    "cache flushed before each call and the flush left out, the median call; the kernel and the baseline in a random "
    "order in each of three trials on new inputs; the speedup the geometric mean of the trials' baseline / kernel "
    "time ratios, the kernel time the median of the trials"
)
# a size whose speedups on the two GPUs fall on both sides of one of these is a tie, not a faster or a slower size
TIE_BOUNDS = (1.0, 1.05)
SCRIPT_LINE = "BOOK_VERIFY "
STATUSES = ("PASS", "FAIL", "NOT_RUN")
CAUSES = (
    "infrastructure",  # its GPU, or every GPU, could not be used
    "incomplete",  # only in a partial snapshot, before both results have been recorded
    "time-limit",  # left unstarted, or on one GPU alone, when the time was over
    "run-failed",  # its own test failed, timed out or gave no value, on a GPU that works
    "undecided",  # measured on two GPUs that disagree, or by a check that cannot tell the old text from the new
)
# What no line a weekly change adds to the book may hold: its tests are thrown away and its runs are this
# repository's, so an evidence line gives the conditions and the numbers alone.
FORBIDDEN = (
    # in an evidence line alone: prose says "the bounds check: ..." and means no test
    ("cites a test case", re.compile(r"^\+\s*-\s*[ES]\d+\b.*\bcheck:\s*\S")),
    ("names a test case's folder", re.compile(r"(?<![\w/.-])checks/")),
    ("names a CI run", re.compile(r"/actions/runs/\d+")),
    ("names a kernel definition file", re.compile(r"[0-9a-f]{16}\.json")),
    ("names the run's scratch or its tests", re.compile(r"/tmp/gh-aw/|book-verify")),
)


class ManifestError(Exception):
    pass


def git_show(base, path):
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{base}:{path}"], capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else None


def load_manifest(path):
    try:
        manifest = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ManifestError(f"{path}: {error}") from error
    claims = manifest.get("claims") if isinstance(manifest, dict) else None
    if not isinstance(claims, list):
        raise ManifestError(f"{path}: no list `claims`")
    return claims


def pieces(claim):
    """The (page, old, new) of a claim and of each of its copies."""
    found = [(claim.get("page"), claim.get("old", ""), claim.get("new"))]
    copies = claim.get("copies", [])
    for copy in copies if isinstance(copies, list) else []:
        found.append(
            (copy.get("page"), copy.get("old", ""), copy.get("new"))
            if isinstance(copy, dict)
            else (None, "", None)
        )
    return found


def check_piece(where, page, old, new, book, base):
    if (
        not isinstance(page, str)
        or not page.endswith(".md")
        or ".." in Path(page).parts
        or page.startswith("/")
    ):
        return [f"{where}: page {page!r} is not a page of the book"]
    problems = []
    if not isinstance(new, str) or not new.strip():
        problems.append(f"{where}: no new text")
    if not isinstance(old, str):
        problems.append(f"{where}: old is not text")
    if isinstance(new, str) and new.strip():
        text = (book / page).read_text() if (book / page).is_file() else None
        if text is None:
            problems.append(f"{where}: {page} is not in the book")
        elif new not in text:
            problems.append(f"{where}: its new text is not in {page}")
    if base and isinstance(old, str) and old:
        before = git_show(base, f"{BOOK.as_posix()}/{page}")
        if before is None or old not in before:
            problems.append(f"{where}: its old text is not in {page} at {base}")
    return problems


def check(manifest_path, book=None, base=None):
    """The problems of a manifest: one line each; empty when it may be run."""
    book = Path(book or REPO_ROOT / BOOK)
    folder = Path(manifest_path).parent
    problems = []
    try:
        claims = load_manifest(manifest_path)
    except ManifestError as error:
        return [str(error)]
    if len(claims) > MAX_CLAIMS:
        problems.append(f"{len(claims)} claims: at most {MAX_CLAIMS} a week")
    seen = set()
    for index, claim in enumerate(claims):
        where = f"claim {index}"
        if not isinstance(claim, dict):
            problems.append(f"{where}: not an object")
            continue
        cid = claim.get("id")
        if not isinstance(cid, str) or not ID_PATTERN.fullmatch(cid):
            problems.append(f"{where}: id {cid!r} is not [a-z0-9-], 1 to 32 characters")
        elif cid in seen:
            problems.append(f"{where}: id {cid} twice")
        else:
            where = f"claim {cid}"
            seen.add(cid)
        if "copies" in claim and not isinstance(claim["copies"], list):
            problems.append(f"{where}: copies is not a list")
        for number, (page, old, new) in enumerate(pieces(claim)):
            label = where if number == 0 else f"{where} copy {number}"
            problems += check_piece(label, page, old, new, book, base)
        problems += [f"{where}: {problem}" for problem in check_test(claim.get("test"), folder)]
        problems += [f"{where}: {problem}" for problem in check_expect(claim.get("expect"))]
        test = claim.get("test") if isinstance(claim.get("test"), dict) else {}
        kind, scope = test.get("kind"), test.get("where") if isinstance(test.get("where"), dict) else {}
        for entry in [*(claim.get("expect") or []), *(claim.get("old_expect") or [])]:
            if not isinstance(entry, dict):
                continue
            if kind == "validate" and entry.get("value") not in VALIDATE_VALUES:
                problems.append(
                    f"{where}: expect {entry.get('value')!r}: a validate run gives {', '.join(VALIDATE_VALUES)}"
                )
            if "at" not in entry:
                continue
            if kind != "validate":
                problems.append(f"{where}: expect {entry.get('value')}: `at` needs a validate test")
            elif check_where(entry["at"]):
                problems.append(f"{where}: expect {entry.get('value')}: `at` {check_where(entry['at'])}")
            else:
                listed = lambda want: want if isinstance(want, list) else [want]  # noqa: E731
                outside_where = [
                    axis
                    for axis, want in entry["at"].items()
                    if axis in scope and not set(listed(want)) <= set(listed(scope[axis]))
                ]
                if outside_where:
                    problems.append(
                        f"{where}: expect {entry.get('value')}: `at` takes {', '.join(outside_where)} outside test.where"
                    )
        old, new = claim.get("old", ""), claim.get("new", "")
        old_numbers = NUMBER.findall(old) if isinstance(old, str) else []
        changes_numbers = bool(old_numbers) and isinstance(new, str) and old_numbers != NUMBER.findall(new)
        if changes_numbers and not claim.get("old_expect"):
            problems.append(
                f"{where}: its new text changes a number: give old_expect, what the old numbers would show"
            )
        if claim.get("old_expect"):
            problems += [f"{where}: old_expect: {problem}" for problem in check_expect(claim["old_expect"])]
        tolerance = claim.get("tolerance", TOLERANCE)
        if not isinstance(tolerance, (int, float)) or not 0 < tolerance <= MAX_TOLERANCE:
            problems.append(f"{where}: tolerance {tolerance!r} is not above 0 and at most {MAX_TOLERANCE}")
    return problems


def check_test(test, folder):
    if not isinstance(test, dict) or test.get("kind") not in KINDS:
        return [f"test.kind is not one of {', '.join(KINDS)}"]
    if test["kind"] == "validate":
        under = test.get("under")
        if not isinstance(under, str) or not under.startswith("aklr/plugins/") or ".." in Path(under).parts:
            return [f"test.under {under!r} is not a folder under aklr/plugins/"]
        if not (REPO_ROOT / under).is_dir():
            return [f"test.under {under} is not a folder of this checkout"]
        problem = check_where(test.get("where", {}))
        return [f"test.where {problem}"] if problem else []
    ranks = test.get("ranks", 1)
    if type(ranks) is not int or ranks < 1:
        return ["test.ranks must be a positive integer"]
    name = test.get("file")
    if not isinstance(name, str) or "/" in name or not name.endswith(".py"):
        return [f"test.file {name!r} is not a .py file beside the manifest"]
    if not (folder / name).is_file():
        return [f"test.file {name} is not beside the manifest"]
    try:
        compile((folder / name).read_text(), name, "exec")
    except SyntaxError as error:
        return [f"test.file {name} does not compile: line {error.lineno}: {error.msg}"]
    return []


def check_where(where):
    """What is wrong with a `where` or an `at`, or nothing."""
    if not isinstance(where, dict) or not all(
        isinstance(v, int) or (isinstance(v, list) and v and all(isinstance(x, int) for x in v))
        for v in where.values()
    ):
        return "maps axis names to an integer or a list of integers"
    return ""


def check_expect(expect):
    if not isinstance(expect, list) or not expect:
        return ["no expect"]
    problems = []
    for entry in expect:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("value"), str)
            or entry.get("op") not in OPS
        ):
            problems.append(f"expect {entry!r}: needs value and op ({', '.join(OPS)})")
            continue
        bound = entry.get("bound")
        if entry["op"] in ("within", "range"):
            if not (
                isinstance(bound, list)
                and len(bound) == 2
                and all(isinstance(b, (int, float)) for b in bound)
            ):
                problems.append(f"expect {entry['value']}: {entry['op']} takes [low, high]")
        elif not isinstance(bound, (int, float)) or isinstance(bound, bool):
            problems.append(f"expect {entry['value']}: bound is not a number")
    return problems


def finite(value):
    """A value as a list of numbers, or None when it is none or holds one that is not a finite number."""
    values = value if isinstance(value, list) else [value]
    if values and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return values
    return None


def holds(value, op, bound, tolerance=TOLERANCE):
    values = finite(value)
    if values is None:
        return False
    if op == "range":
        low, high = bound
        return abs(min(values) - low) <= tolerance * abs(low) and abs(max(values) - high) <= tolerance * abs(
            high
        )
    tests = {
        ">=": lambda v: v >= bound,
        "<=": lambda v: v <= bound,
        ">": lambda v: v > bound,
        "<": lambda v: v < bound,
        "==": lambda v: v == bound,
        "within": lambda v: bound[0] <= v <= bound[1],
    }
    return all(tests[op](v) for v in values)


def matches(axes, where):
    """Whether a workload's axes are those `where` names: an integer, or one of a list."""
    return all(axes.get(axis) in (want if isinstance(want, list) else [want]) for axis, want in where.items())


def selected(values, entry):
    """The values an expect is about: all of them, or those of the workloads its `at` names."""
    value = values.get(entry["value"])
    if "at" not in entry or value is None:
        return value
    workloads = values.get("workload") or []
    if not isinstance(value, list) or len(workloads) != len(value):
        return None
    return [v for v, axes in zip(value, workloads, strict=True) if matches(axes, entry["at"])]


def meets(values, expect, tolerance=TOLERANCE):
    """Whether one run's values meet every expect; a value the run did not give, or no workload `at` names, misses."""
    return all(holds(selected(values, entry), entry["op"], entry["bound"], tolerance) for entry in expect)


def described(entry, runs=()):
    """An expect as a reason names it, and what each run gave for it: a value, or the smallest and the largest."""
    text = f"{entry['value']} {entry['op']} {json.dumps(entry['bound'])}"
    text += f" at {json.dumps(entry['at'])}" if "at" in entry else ""
    gave = []
    for run in runs:
        values = finite(selected(run["values"], entry))
        low, high = min(values), max(values)
        gave.append(f"GPU {run['gpu']} {low:g}" + (f" to {high:g}" if high != low else ""))
    return text + (": " + ", ".join(gave) if gave else "")


def judge(claim, runs):
    """PASS, FAIL or NOT_RUN for a claim's two runs, and why, by each expect: FAIL when both runs miss one, NOT_RUN
    when one meets it and the other does not."""
    if len(runs) < 2:
        if runs and runs[0].get("error"):
            return "NOT_RUN", str(runs[0]["error"])
        return "NOT_RUN", "left unstarted by the time limit" if not runs else "one run only"
    units = "runs" if "gpus" in runs[0] else "GPUs"
    failed = [run for run in runs if run.get("error")]
    if failed:
        return "NOT_RUN", f"GPU {failed[0]['gpu']}: {failed[0]['error']}"
    for run in runs:
        for entry in [*claim["expect"], *(claim.get("old_expect") or [])]:
            if finite(selected(run["values"], entry)) is None:
                return "NOT_RUN", f"GPU {run['gpu']} gave no finite value for {described(entry)}"
    tolerance = claim.get("tolerance", TOLERANCE)
    met = [
        (entry, sum(meets(run["values"], [entry], tolerance) for run in runs)) for entry in claim["expect"]
    ]
    missed = [entry for entry, count in met if count == 0]
    if missed:
        return "FAIL", f"both {units} miss {described(missed[0], runs)}"
    split = [entry for entry, count in met if count < len(runs)]
    if split:
        return "NOT_RUN", f"the two {units} disagree on {described(split[0], runs)}"
    if claim.get("old_expect") and all(meets(run["values"], claim["old_expect"], tolerance) for run in runs):
        return (
            "NOT_RUN",
            f"both {units} meet the old text's expect too: the check cannot tell the old from the new",
        )
    return "PASS", f"both {units} meet every expect"


def cause(claim, runs, dead=False):
    """Why a claim is NOT_RUN, one of CAUSES, or None when it is not; `dead`: no two GPUs were left to run it."""
    if judge(claim, runs)[0] != "NOT_RUN":
        return None
    if any(run.get("infrastructure") for run in runs) or (dead and len(runs) < 2):
        return "infrastructure"
    if any(run.get("error") for run in runs):
        return "run-failed"
    if len(runs) < 2:
        return "time-limit"
    entries = [*claim["expect"], *(claim.get("old_expect") or [])]
    values = [finite(selected(run["values"], entry)) for run in runs for entry in entries]
    return "run-failed" if None in values else "undecided"


def outcome(entries):
    """What a check of these claims (results.json's) came to: `none`, `measured`, `infrastructure` or `unmeasured`."""
    causes = [entry["cause"] for entry in entries]
    if not causes:
        return "none"
    if any(why in (None, "undecided") for why in causes):
        return "measured"
    return "infrastructure" if "infrastructure" in causes else "unmeasured"


def validation_schemas(under):
    for path in (REPO_ROOT / under).rglob("*.json"):
        if path.match("impls/*/*/*.json"):
            yield path.relative_to(REPO_ROOT).as_posix(), json.loads(path.read_bytes())


def expected_points(schemas, where, benches):
    """Use the benchmark plan's exclusions. Keep identical axes in different schemas distinct."""
    skipped = {name for bench in benches for name in bench.get("skipped_schemas", {})}
    points = set()
    for name, data in schemas:
        if name in skipped or not data["kernel"]["sources"]:
            continue
        for workload in data["workloads"]:
            axes = workload["axes"]
            if matches(axes, where):
                points.add((name, tuple(sorted(axes.items()))))
    # A filter lists requested axis values. It need not be a Cartesian product.
    for axis, want in where.items():
        missing = set(want if isinstance(want, list) else [want]) - {dict(key)[axis] for _, key in points}
        if missing:
            raise ValueError(f"no eligible benchmark workloads for {axis}={sorted(missing)}")
    return points


def check_validation_exit(validators, code, where, schemas=()):
    """A fault in another size can give exit 3, or exit 1 if audit failed too."""
    aborted = [v for v in validators if v.get("status") == "aborted"]
    if code not in (0, 1, 3) or (code == 3 and not aborted):
        raise ValueError(f"validation aborted (exit {code})")
    for validator in aborted:
        if validator.get("name") != "bench" or not validator.get("findings"):
            raise ValueError("validation aborted without a workload-specific bench finding")
        for finding in validator["findings"]:
            axes = (finding.get("workload") or {}).get("axes", {})
            excluded = any(k in axes and not matches(axes, {k: v}) for k, v in where.items())
            # Under a shared parent, a different operator can use entirely different axes.
            # An absent axis alone is insufficient. Verify the full workload in its own schema.
            if not excluded and not matches(axes, where) and axes:
                excluded = any(
                    w["axes"] == axes
                    for path, data in schemas
                    if path == finding.get("schema_path")
                    for w in data["workloads"]
                )
            if finding.get("code") != "platform_fault" or not excluded:
                raise ValueError("validation aborted within the claim or at an unknown workload")


def validate_values(report, under, where, *, schemas=None):
    """The bench records of a validate report under `under` whose workload matches `where`, as lists."""
    benches = [v for v in report.get("validators", []) if v.get("name") == "bench"]
    records = [r for bench in benches for r in bench.get("records", [])]
    measured = {}
    for record in records:
        if not str(record.get("schema_path", "")).startswith(under.rstrip("/") + "/"):
            continue
        axes = (record.get("workload") or {}).get("axes", {})
        if not matches(axes, where):
            continue
        key = (record["schema_path"], tuple(sorted(axes.items())))
        if not record.get("comparison"):
            raise ValueError(f"no measurement for {key}")
        if key in measured:
            raise ValueError(f"duplicate measurement for {key}")
        measured[key] = record["comparison"]
    if schemas is not None:
        expected = expected_points(schemas, where, benches)
        if missing := expected - measured.keys():
            raise ValueError(f"{len(missing)} missing measurements, first: {min(missing)}")
        if extra := measured.keys() - expected:
            raise ValueError(f"unexpected measurement for {min(extra)}")
    values = {name: [] for name in VALIDATE_VALUES}
    workloads = []
    # A change in completion order must not pair unrelated sizes when checking ties.
    keys = sorted(measured)
    if schemas is not None:
        values["schema_path"] = [name for name, _ in keys]
    for key in keys:
        comparison = measured[key]
        values["speedup"].append(comparison["speedup"])
        values["candidate_ms"].append(statistics.median(comparison["candidate_ms"]))
        values["opponent_ms"].append(statistics.median(comparison["opponent_ms"]))
        workloads.append(dict(key[1]))
    return {**values, "workload": workloads}


def ties(runs):
    """The sizes whose `speedup` on the two GPUs falls on both sides of a TIE_BOUNDS bound, by position (and
    workload, when the runs give one)."""
    if len(runs) < 2 or any(run.get("error") for run in runs):
        return []
    first, second = (run["values"].get("speedup") for run in runs[:2])
    if not isinstance(first, list) or not isinstance(second, list) or len(first) != len(second):
        return []
    workloads = runs[0]["values"].get("workload") or [None] * len(first)

    def number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    return [
        {"size": index, "workload": workloads[index], "speedup": [a, b], "bound": bound}
        for index, (a, b) in enumerate(zip(first, second))
        if number(a) and number(b)
        for bound in TIE_BOUNDS
        if (a - bound) * (b - bound) < 0
    ]


def script_values(stdout):
    lines = [line for line in stdout.splitlines() if line.startswith(SCRIPT_LINE)]
    if not lines:
        raise ValueError(f"printed no {SCRIPT_LINE.strip()} line")
    values = json.loads(lines[-1][len(SCRIPT_LINE) :]).get("values")
    if not isinstance(values, dict):
        raise ValueError("its last BOOK_VERIFY line holds no values object")
    return values


class UnconfirmedShutdown(RuntimeError):
    """The verifier cannot guarantee that every rank has released its devices."""


def run_group(command, cwd, env, seconds):
    """A command in a process group of its own, the whole group killed when it outlives `seconds`: what a test
    starts (validate's workers, a kernel's process) must not stay on its GPU for the next claim. returncode None
    when it was killed."""
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    def signal_group(sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        except OSError as error:
            raise UnconfirmedShutdown(f"could not signal the process group: {error}") from error

    try:
        stdout, stderr = process.communicate(timeout=seconds)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        # validate handles TERM by shutting down its ranks, which start their own sessions.
        signal_group(signal.SIGTERM)
        try:
            # The eight-rank executor may wait up to 5 + 2 seconds per rank during shutdown.
            stdout, stderr = process.communicate(timeout=60)
        except subprocess.TimeoutExpired as stalled:
            signal_group(signal.SIGKILL)
            # A detached rank may still hold the pipes open. Never wait on that rank for EOF.
            process.stdout.close()
            process.stderr.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1)
            raise UnconfirmedShutdown(
                "shutdown unconfirmed after 60 s, devices withheld from further checks"
            ) from stalled
        # EOF does not mean the group is gone. A child can ignore TERM and redirect both pipes.
        signal_group(signal.SIGKILL)
        return subprocess.CompletedProcess(command, None, stdout, stderr)


def validation_ranks(under):
    """The full validate invocation runs every schema under this directory. The where filter is applied later."""
    from aklr.core.contract.registry import ContractRegistry

    registry = ContractRegistry.default()
    counts = []
    for name, data in validation_schemas(under):
        contract = registry.for_schema_json(data)
        # The rank count is a schema attribute, shared by every workload in the file.
        point = contract.point_from_json(data, data["workloads"][0]["axes"])
        ranks = contract.ranks_at(point)
        if type(ranks) is not int or ranks < 1:
            raise ValueError(f"invalid rank count in {name}")
        counts.append(ranks)
    if not counts:
        raise ValueError(f"no validation schema under {under}")
    return max(counts)


class Group(NamedTuple):
    devices: tuple[int, ...]
    repeat: int


def run_one(claim, gpu, folder, out, seconds):
    """A single GPU or one full group per process, with distinct logs and reports even on the same devices."""
    test = claim["test"]
    if isinstance(gpu, Group):
        visible = ",".join(map(str, gpu.devices))
        tag = f"group{gpu.repeat}"
    else:
        visible, tag = str(gpu), f"gpu{gpu}"
    log = out / f"{claim['id']}.{tag}.log"
    env = {**os.environ, "HIP_VISIBLE_DEVICES": visible, "PYTHONDONTWRITEBYTECODE": "1"}
    started = time.monotonic()
    report_dir = out / f"{claim['id']}.{tag}.validation"
    if test["kind"] == "validate":
        command = [
            sys.executable,
            "-m",
            "aklr",
            "validate",
            "--validators",
            "audit,bench",
            "--under",
            test["under"],
        ]
        command += ["--out", str(report_dir)]
        cwd = REPO_ROOT
    else:
        command, cwd = [sys.executable, str(folder / test["file"])], folder
    try:
        done = run_group(command, cwd, env, seconds)
    except UnconfirmedShutdown as error:
        # TimeoutExpired retains the partial byte streams, even for a text-mode Popen.
        partial = error.__cause__
        if isinstance(partial, subprocess.TimeoutExpired):
            with contextlib.suppress(OSError):  # never mask the failure that quarantines these devices
                log.write_bytes((partial.stdout or b"") + b"\n--- stderr\n" + (partial.stderr or b""))
        raise
    log.write_text(done.stdout + "\n--- stderr\n" + done.stderr)
    if done.returncode is None:
        # Detached ranks need not share the process group or its pipes. A device probe cannot rule them out.
        raise UnconfirmedShutdown(f"no result in {seconds} s, devices withheld from further checks")
    run = {"gpu": gpu, "seconds": round(time.monotonic() - started)}
    try:
        if test["kind"] == "validate":
            report = json.loads((report_dir / "report.json").read_text())
            validators = report.get("validators", [])
            where = test.get("where", {})
            schemas = list(validation_schemas(test["under"]))
            check_validation_exit(validators, done.returncode, where, schemas)
            skipped = {
                name: why
                for v in validators
                if v.get("name") == "bench"
                for name, why in v.get("skipped_schemas", {}).items()
            }
            if skipped:
                run["skipped_schemas"] = skipped
            try:
                values = validate_values(report, test["under"], where, schemas=schemas)
            except ValueError as error:
                # A log can name a platform fault at an unrelated size. Prefer the selected records.
                return {**run, "error": str(error)}
            if not values["speedup"]:
                return {**run, "error": "no bench record matched under and where"}
        else:
            if done.returncode != 0:
                raise ValueError(f"exited {done.returncode}")
            values = script_values(done.stdout)
    except (OSError, ValueError) as error:
        # validate that stopped before its report says why on its last line; a missing file says nothing
        said = done.stderr.strip().splitlines() if done.returncode else []
        if test["kind"] == "validate" and done.returncode:
            # A long schema path often precedes the actual fault, followed by a generic workload count.
            for line in said + done.stdout.splitlines():
                if "platform_fault" in line:
                    return {**run, "error": f"exited {done.returncode}: platform_fault {line[-260:]}"}
        return {**run, "error": f"exited {done.returncode}: {said[-1][:300]}" if said else str(error)}
    return {**run, "values": values}


def parse_gpus(text):
    if "-" in text:
        low, high = (int(part) for part in text.split("-"))
        return list(range(low, high + 1))
    return [int(part) for part in text.split(",")]


PROBE_SECONDS = 300
PLATFORM_SCRIPT = """
import importlib.metadata as m, json, torch
def version(name):
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None
assert torch.cuda.is_available(), "torch sees no GPU"
assert torch.ones(1024, device="cuda").sum().item() == 1024, "the GPU adds wrong"
print(json.dumps({"gpu": torch.cuda.get_device_name(0),
                  "arch": torch.cuda.get_device_properties(0).gcnArchName,
                  "rocm": torch.version.hip, "torch": torch.__version__, "aiter": version("amd-aiter"),
                  "flydsl": version("flydsl"), "triton": version("triton")}))
"""


def probe_platform(gpu, seconds=None):
    """What the runs on a GPU run on, for the evidence lines: the GPU, ROCm, torch, aiter, FlyDSL and Triton; or, as
    `error`, why the GPU cannot be used."""
    env = {**os.environ, "HIP_VISIBLE_DEVICES": str(gpu)}
    limit = PROBE_SECONDS if seconds is None else min(PROBE_SECONDS, seconds)
    done = run_group([sys.executable, "-c", PLATFORM_SCRIPT], None, env, limit)
    if done.returncode == 0:
        with contextlib.suppress(ValueError, IndexError):
            return json.loads(done.stdout.strip().splitlines()[-1])
    if done.returncode is None:
        return {"error": f"no answer in {limit} s"}
    said = done.stderr.strip().splitlines() or [f"exited {done.returncode} and said nothing"]
    return {"error": said[-1][:300]}


def handed_on(folder):
    """Which try of the claims this is and the run whose tests they are, as the hand-over's phase.json says."""
    try:
        phase = json.loads((folder / "phase.json").read_text())
    except (OSError, ValueError):
        phase = {}
    return {"attempt": phase.get("attempt") or 1, "claims_run": phase.get("claims_run")}


def run(
    manifest_path,
    out,
    gpus,
    minutes,
    run_minutes,
    runner=run_one,
    clock=time.monotonic,
    platform=None,
):
    """Save single-GPU checks first, then run distributed checks exclusively under the same deadline."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    claims = load_manifest(manifest_path)
    folder = (
        Path(manifest_path).resolve().parent
    )  # a script runs from its own folder: absolute, or it is found twice
    if len(set(gpus)) != len(gpus):
        raise ManifestError("duplicate GPU IDs")
    if len(gpus) < 2:
        raise ManifestError("two GPUs at least")
    deadline = clock() + minutes * 60
    # what each GPU was when it last worked, which its evidence needs though it stops later, and why one stopped
    seen, broken = {}, {}

    def works(gpu):
        left = deadline - clock()
        if left < 60:
            return
        try:
            found = platform(gpu) if platform is not None else probe_platform(gpu, left)
        except UnconfirmedShutdown as error:
            found = {"error": str(error)}
        if found.get("error"):
            broken[gpu] = found["error"]
        else:
            seen[gpu] = found

    def probe(devices):
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(works, devices))

    probe(gpus)
    work = queue.Queue()
    grouped, blocked = [], {}
    for claim in claims:
        test = claim["test"]
        try:
            ranks = validation_ranks(test["under"]) if test["kind"] == "validate" else test.get("ranks", 1)
        except Exception as error:  # noqa: BLE001 -- never guess one rank or lose unrelated claims
            blocked[claim["id"]] = ("run-failed", f"cannot determine validation ranks: {error}")
            continue
        if ranks > len(gpus):
            # A retry gets the same allocation. Only a loss within that allocation is transient.
            blocked[claim["id"]] = ("run-failed", f"test needs {ranks} GPUs, configured pool has {len(gpus)}")
        elif ranks > 1:
            grouped.append((claim, ranks))
        else:
            work.put(claim)
    runs = {claim["id"]: [] for claim in claims}
    lock = threading.Lock()

    def one_run(claim, gpu, seconds):
        try:
            result = runner(claim, gpu, folder, out, seconds)
        except UnconfirmedShutdown as error:
            # A successful probe cannot establish that detached ranks have left the devices.
            devices = gpu.devices if isinstance(gpu, Group) else (gpu,)
            broken.update(dict.fromkeys(devices, str(error)))
            result = {"gpu": gpu, "error": str(error), "infrastructure": True}
        except Exception as error:  # noqa: BLE001 -- a run that raises is a run that failed, not a lost thread
            result = {"gpu": gpu, "error": f"{type(error).__name__}: {error}"}
        if isinstance(gpu, Group):
            result.update(gpu=f"group {gpu.repeat}", gpus=list(gpu.devices))
        if result.get("error") and not result.get("infrastructure"):
            devices = gpu.devices if isinstance(gpu, Group) else (gpu,)
            probe(devices)
            faults = [f"GPU {g}: {broken[g]}" for g in devices if g in broken]
            if faults:
                result.update(infrastructure=True, error=f"{result['error']} ({'; '.join(faults)})")
        with lock:
            prior = runs[claim["id"]]
            if (
                prior
                and claim["test"]["kind"] == "validate"
                and not result.get("error")
                and not prior[0].get("error")
            ):
                before = prior[0]["values"]
                if any(before.get(k) != result["values"].get(k) for k in ("schema_path", "workload")):
                    result["error"] = "the two runs measured different schemas or workloads"
            prior.append(result)
            write(final=False)
        return not result.get("error")

    def pair_after(pair):
        """The pair a worker goes on with when a GPU of its own stopped working: the one left and another left alone,
        or None while there is no other."""
        with lock:
            live.discard(tuple(pair))
            alone.extend(gpu for gpu in pair if gpu not in broken)
            if len(alone) < 2:
                return None
            pair = [alone.pop(0), alone.pop(0)]
            live.add(tuple(pair))
            return pair

    def worker(pair):
        while pair:
            try:
                claim = work.get_nowait()
            except queue.Empty:
                return
            left = deadline - clock()
            if left < 60:
                continue
            seconds = int(min(run_minutes * 60, left))
            threads = [threading.Thread(target=one_run, args=(claim, gpu, seconds)) for gpu in pair]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if broken.keys() & set(pair):
                pair = pair_after(pair)

    date = time.strftime("%Y-%m-%d", time.gmtime())

    def write(final):
        """results.json as it stands: after each run, ready for the runner's next poll."""
        results = {
            "date": date,
            "gpus": gpus,
            "minutes": minutes,
            "platform": next((seen[gpu] for gpu in gpus if gpu in seen), {}),
            "broken": broken,
            **handed_on(folder),
            "ruler": {"validate": VALIDATE_RULER},
            "claims": {},
            "complete": final,
        }
        for claim in claims:
            status, reason = judge(claim, runs[claim["id"]])
            why = cause(claim, runs[claim["id"]], final and not live)
            if why == "infrastructure" and not runs[claim["id"]]:
                reason = "no two GPUs could be used: " + "; ".join(f"GPU {g}: {e}" for g, e in broken.items())
            if claim["id"] in blocked:
                why, reason = blocked[claim["id"]]
                status = "NOT_RUN"
            samples = runs[claim["id"]]
            if not final and why == "time-limit":
                # A snapshot can show a queued or running task with no completed run yet.
                why = "incomplete"
                reason = f"partial report: {len(samples)} of 2 runs recorded"
            if len(samples) == 2 and "gpus" in samples[0]:
                width = len(samples[0]["gpus"])
                layout = "same group" if samples[0]["gpus"] == samples[1]["gpus"] else "disjoint groups"
                reason = f"{reason} (two serial {width}-GPU runs, {layout})"
            results["claims"][claim["id"]] = {
                "status": status,
                "cause": why,
                "reason": reason,
                "runs": runs[claim["id"]],
                "ties": ties(runs[claim["id"]]),
            }
        results["outcome"] = outcome(results["claims"].values())
        pending = out / "results.json.tmp"
        pending.write_text(json.dumps(results, indent=2))
        pending.replace(out / "results.json")
        return results

    usable = [gpu for gpu in gpus if gpu not in broken]
    pairs = [usable[i : i + 2] for i in range(0, len(usable) - 1, 2)]
    live = {tuple(pair) for pair in pairs}
    alone = usable[2 * len(pairs) :]
    workers = [threading.Thread(target=worker, args=(pair,)) for pair in pairs]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()

    # No pair workers are live during a collective. The prior results survive a stalled rank.
    if grouped:
        write(final=False)
    for claim, ranks in grouped:
        available = [gpu for gpu in gpus if gpu not in broken]
        if len(available) < ranks:
            blocked[claim["id"]] = ("infrastructure", f"need {ranks} GPUs together, {len(available)} usable")
            continue
        first = available[:ranks]
        second = available[ranks : 2 * ranks] if len(available) >= 2 * ranks else first
        for repeat, devices in enumerate((first, second), 1):
            left = deadline - clock()
            if left < 60 or broken.keys() & set(devices):
                break
            if not one_run(claim, Group(tuple(devices), repeat), int(min(run_minutes * 60, left))):
                break  # A failed first run cannot be confirmed by a second.

    return write(final=True)


def residue(manifest_path, results_path, book=None, base=None):
    """The claims not PASS whose new text the book holds more often than the base did: one line each. A claim or copy
    the manifest does not give in full is passed over, and a manifest that cannot be read is one line."""
    book = Path(book or REPO_ROOT / BOOK)
    try:
        claims = load_manifest(manifest_path)
    except ManifestError as error:
        return [f"the manifest cannot be read, so no claim is known to have passed: {error}"]
    statuses = json.loads(Path(results_path).read_text()).get("claims", {})
    left = []
    for index, claim in enumerate(claims):
        if not isinstance(claim, dict):
            continue
        ident = claim.get("id", f"claim {index}")
        status = (statuses.get(ident) or {}).get("status", "NOT_RUN") if isinstance(ident, str) else "NOT_RUN"
        if status == "PASS":
            continue
        for page, _, new in pieces(claim):
            if not isinstance(page, str) or not isinstance(new, str) or not new:
                continue
            path = book / page
            text = path.read_text() if path.is_file() else ""
            before = (git_show(base, f"{BOOK.as_posix()}/{page}") if base else None) or ""
            if text.count(new) > before.count(new):
                left.append(f"{ident} ({status}): its new text is still in {page}")
    return left


# The files a weekly change may touch: the book's pages and the files that map its case pages to kernels and hold
# its measured points, beside the book. weekly-book-update's safe outputs hold the same list as `allowed-files` (a
# test keeps the two equal); this copy lets the residue step refuse a change before a safe output does, so a
# refused push never meets a pull request already made ready.
KERNEL_BOOK = "harness/scripts/kernel_book"
BOOK_TOPICS = (
    "attention", "cases", "communication", "flydsl", "gemm", "hardware", "hip", "moe", "patterns", "pitfalls", "triton",
)  # fmt: skip
ALLOWED = (
    f"{BOOK.as_posix()}/SKILL.md",
    f"{BOOK.as_posix()}/profile.md",
    *(f"{BOOK.as_posix()}/{topic}/**" for topic in BOOK_TOPICS),
    f"{KERNEL_BOOK}/cases/*.json",
    f"{KERNEL_BOOK}/points.jsonl",
)


def allowed(path):
    for pattern in ALLOWED:
        if pattern.endswith("/**") and path.startswith(pattern[:-2]):
            return True
        if "*" in pattern and not pattern.endswith("/**"):
            folder, suffix = pattern.split("*")
            if path.startswith(folder) and path.endswith(suffix) and "/" not in path[len(folder) :]:
                return True
        if path == pattern:
            return True
    return False


def outside(base):
    """The files the working tree's commits change against `base` that no ALLOWED pattern covers."""
    names = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "--no-renames", base, "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [f"{name}: outside the book's pages and its case mappings" for name in names if not allowed(name)]


def _git(*args):
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def covered(mappings, names):
    """The kernel definition names among `names` that the case pages' mappings cover: by the folder a whole kernel
    is taken from, or by a pattern over the names a page is written for."""
    folders, patterns = set(), set()
    for record in mappings:
        for entry in (record.get("sources") or {}).values():
            folders.add(Path((entry.get("kernel") or {}).get("dir") or "").name)
        patterns.update(record.get("kernels") or [])
    return {name for name in names if name in folders or any(fnmatch.fnmatchcase(name, p) for p in patterns)}


def uncovered(base):
    """The kernels delivered in the checkout that a case page covered at the merge base with `base` and none covers
    now: a page removed or merged with no other page taking its kernels."""
    names = set()
    for path in REPO_ROOT.glob("aklr/**/impls/**/*.json"):
        with contextlib.suppress(OSError, ValueError):
            names.add(json.loads(path.read_text()).get("name"))
    names.discard(None)
    fork = _git("merge-base", base, "HEAD").strip()
    folder = f"{KERNEL_BOOK}/cases"
    before = [
        json.loads(_git("show", f"{fork}:{name}"))
        for name in _git("ls-tree", "--name-only", fork, f"{folder}/").split()
    ]
    after = [json.loads(path.read_text()) for path in sorted((REPO_ROOT / folder).glob("*.json"))]
    lost = covered(before, names) - covered(after, names)
    return [f"{name}: a delivered kernel no case page covers any more" for name in sorted(lost)]


def diff_lines(base, paths):
    """The lines the working tree adds and removes under `paths` against `base`, `+` or `-` first, each with its
    file (empty for a file the change deletes)."""
    path = ""
    for line in _git("diff", "-U0", "--no-color", base, "--", *paths).splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif line.startswith(("+", "-")) and not line.startswith("--- "):
            yield path, line


def forbidden(base, book=BOOK):
    """The lines the working tree adds to the book, its case mappings and its measured points against `base` that name
    a test, a run, a scratch file or a kernel definition file."""
    paths = [book.as_posix(), f"{KERNEL_BOOK}/cases", f"{KERNEL_BOOK}/points.jsonl"]
    found = []
    for path, line in diff_lines(base, paths):
        if not line.startswith("+") or not path:
            continue
        for what, pattern in FORBIDDEN:
            if pattern.search(line):
                found.append(f"{path}: {what}: {line[1:].strip()[:160]}")
    return found


# A measured number as a page states it: a speedup with its kernel time ("1.07 (48.0)", "1.07 (48.0 µs)"), a time, a
# ratio, a share, a bandwidth or a rate, or a range of one ("1.07–1.35×", "10 to 20%"), and a decimal right after
# "speedup" or "ratio". A size, a shape, a version or a count is none.
TIME = r"(?:µs|us|ms|ns)"
MEASURED = re.compile(
    rf"{NUMBER.pattern}(?:(?:\s*[–-]\s*|\s+to\s+){NUMBER.pattern})?"
    rf"(?:\s*\({NUMBER.pattern}(?:\s*{TIME})?\)|\s*{TIME}\b|\s*×|x(?!\w)|\s*%|\s*(?:[GT]B/s|[GT]FLOPS?|TOPS)\b)"
    r"|(?:(?<=speedup )|(?<=ratio ))\d+\.\d+",
    re.IGNORECASE,
)
# A threshold a rule sets is no measurement: "moved 8% or more", "at least 1.05x".
THRESHOLD_BEFORE = re.compile(r"\b(?:at least|at most|or more than|or less than)\s*$", re.IGNORECASE)
THRESHOLD_AFTER = re.compile(r"^\s*(?:or|and) (?:more|less|above|below|over|under)\b", re.IGNORECASE)


def measured(text):
    """The measured numbers a text states, white space taken out ("1.07 (48.0)" -> "1.07(48.0)"), a threshold aside."""
    return {
        re.sub(r"\s+", "", match.group())
        for match in MEASURED.finditer(text)
        if not THRESHOLD_BEFORE.search(text[: match.start()])
        and not THRESHOLD_AFTER.match(text[match.end() :])
    }


def unclaimed(manifest_path, base):
    """The lines the working tree adds to the book's pages against `base` that state a measured number no claim's or
    copy's `new` text on that page states (on any page, for an index or SKILL.md, whose rows repeat the pages'): one
    line each. A number the page held at `base` is none, and so is a line the change removes from any page and adds
    as it was (a move). A missing manifest is one with no claim, and one that cannot be read is one line."""
    try:
        claims = load_manifest(manifest_path) if Path(manifest_path).is_file() else []
    except ManifestError as error:
        return [str(error)]
    claimed, everywhere = {}, set()
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        for page, _, new in pieces(claim):
            if isinstance(page, str) and isinstance(new, str):
                numbers = measured(new)
                claimed.setdefault(page, set()).update(numbers)
                everywhere |= numbers
    lines = list(diff_lines(base, [BOOK.as_posix()]))
    moved = {line[1:].strip() for _, line in lines if line.startswith("-")}
    found, before = [], {}
    for path, line in lines:
        text = line[1:]
        if not line.startswith("+") or not path.endswith(".md") or text.strip() in moved:
            continue
        page = Path(path).relative_to(BOOK).as_posix()
        if path not in before:
            before[path] = measured(git_show(base, path) or "")
        new = measured(text) - before[path]
        index = Path(page).name in ("INDEX.md", "SKILL.md")
        left = new - (everywhere if index else claimed.get(page, set()))
        if left:
            found.append(
                f"{page}: {', '.join(sorted(left))} in no claim's new text there: {text.strip()[:120]}"
            )
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run", "residue", "unclaimed"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True, type=Path)
        if name in ("check", "residue"):
            command.add_argument("--book", type=Path)
        if name != "run":
            command.add_argument("--base", required=name == "unclaimed")
    sub.add_parser("forbidden").add_argument("--base", required=True)
    sub.add_parser("outside").add_argument("--base", required=True)
    sub.add_parser("uncovered").add_argument("--base", required=True)
    sub.choices["run"].add_argument("--out", required=True, type=Path)
    sub.choices["run"].add_argument("--gpus", default="0-7")
    sub.choices["run"].add_argument("--minutes", type=float, default=140)
    sub.choices["run"].add_argument("--run-minutes", type=float, default=30)
    sub.choices["residue"].add_argument("--results", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "check":
        problems = check(args.manifest, args.book, args.base)
    elif args.command == "forbidden":
        problems = forbidden(args.base)
    elif args.command == "outside":
        problems = outside(args.base)
    elif args.command == "uncovered":
        problems = uncovered(args.base)
    elif args.command == "unclaimed":
        problems = unclaimed(args.manifest, args.base)
    elif args.command == "residue":
        problems = residue(args.manifest, args.results, args.book, args.base)
    else:
        try:
            results = run(args.manifest, args.out, parse_gpus(args.gpus), args.minutes, args.run_minutes)
        except ManifestError as error:
            print(f"book_verify.py run: {error}", file=sys.stderr)
            return 1
        counts = {status: 0 for status in STATUSES}
        for entry in results["claims"].values():
            counts[entry["status"]] += 1
        print(json.dumps({**counts, "outcome": results["outcome"]}))
        if results["outcome"] in ("infrastructure", "unmeasured"):
            print(f"book_verify.py run: no claim was measured: {results['outcome']}", file=sys.stderr)
            return 1
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
