# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Score and time kernels with the task's driver.

Scoring: per workload the anchor's time over the kernel's, averaged over the workloads. Timing: run the driver on the
workspace's kernel or a commit's, alone or in pairs, and read its ``case_ms:`` lines. Also the one place the campaign
runs ``git``.

Standard library only: ``driver_adapter.py`` imports it from a bare ``python``.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

_CASE_MS_RE = re.compile(r"case_ms:\s*(\S+)\s+([\d.eE+-]+)[ \t]*(\S*)")


def parse_case_timings(text: str) -> tuple[dict[str, float], list[str], set[str]]:
    """A driver's ``case_ms: <case> <ms> [unscored]`` lines as ``(case_times, unscored_case_ids,
    duplicate_case_ids)``; a later line of a case replaces an earlier one and marks it duplicated."""
    case_times: dict[str, float] = {}
    unscored: list[str] = []
    duplicates: set[str] = set()
    for case_id, case_ms, tag in _CASE_MS_RE.findall(text):
        try:
            value = float(case_ms)
        except ValueError:
            continue
        if case_id in case_times:
            duplicates.add(case_id)
        case_times[case_id] = value
        if tag == "unscored":
            unscored.append(case_id)
    return case_times, unscored, duplicates


class AnchorError(ValueError):
    """A ``--baseline-json`` file that cannot anchor a speedup."""


def load_anchor(path: str | Path) -> tuple[float, dict[str, float]]:
    """``wall_ms`` and the per-workload ``case_times`` of a ``--baseline-json`` file, every time finite and
    positive. The workloads its ``unscored`` list names are left out, and ``wall_ms`` is then their sum: what is
    scored is the anchor's workloads."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AnchorError(f"--baseline-json could not be read as JSON: {error}") from error
    if not isinstance(payload, dict):
        raise AnchorError("--baseline-json must hold a JSON object")
    try:
        wall_ms = float(payload.get("wall_ms"))
    except (TypeError, ValueError) as error:
        raise AnchorError("--baseline-json needs a numeric 'wall_ms'") from error
    if not math.isfinite(wall_ms) or wall_ms <= 0.0:
        raise AnchorError("--baseline-json 'wall_ms' must be finite and positive")
    raw_cases = payload.get("case_times")
    if not isinstance(raw_cases, dict) or not raw_cases:
        raise AnchorError("--baseline-json needs a non-empty 'case_times' object")
    case_times: dict[str, float] = {}
    for case_id, value in raw_cases.items():
        try:
            ms = float(value)
        except (TypeError, ValueError) as error:
            raise AnchorError(f"--baseline-json case {case_id!r} has a non-numeric time") from error
        if not math.isfinite(ms) or ms <= 0.0:
            raise AnchorError(f"--baseline-json case {case_id!r} must be finite and positive")
        case_times[str(case_id)] = ms
    unscored = payload.get("unscored") or []
    if not isinstance(unscored, list):
        raise AnchorError("--baseline-json 'unscored' must be a list of case ids")
    if unscored:
        case_times = {case: ms for case, ms in case_times.items() if case not in set(map(str, unscored))}
        if not case_times:
            raise AnchorError("--baseline-json leaves no workload scored")
        wall_ms = sum(case_times.values())
    return wall_ms, case_times


def load_presentation(path: str | Path) -> tuple[str, float | None]:
    """The ``label`` and ``serving_speedup`` a ``--baseline-json`` file gives its anchor."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    label = str(payload.get("label") or "the --baseline-json anchor")
    serving = payload.get("serving_speedup")
    if serving is None:
        return label, None
    try:
        serving = float(serving)
    except (TypeError, ValueError) as error:
        raise AnchorError("--baseline-json 'serving_speedup' must be a number") from error
    if not math.isfinite(serving) or serving <= 0.0:
        raise AnchorError("--baseline-json 'serving_speedup' must be finite and positive")
    return label, serving


def mean_case_speedup(anchor: dict[str, float], case_times: dict[str, float]) -> float:
    """The anchor's time over ``case_times`` per workload, averaged over the anchor's workloads."""
    missing = sorted(set(anchor) - set(case_times))
    if missing:
        raise ValueError(f"no time for {', '.join(missing)}")
    bad = sorted(case for case in anchor if not (math.isfinite(case_times[case]) and case_times[case] > 0))
    if bad:
        raise ValueError(f"no positive time for {', '.join(bad)}")
    return sum(anchor[case] / case_times[case] for case in anchor) / len(anchor)


_PR_SET_PDEATHSIG = 1
# How long a driver that outran its time has to write its stacks after SIGUSR1, before it is killed.
_STACK_GRACE_SEC = 10.0
# How long it then has after SIGTERM to stop what it started and clean up, before its process group is killed.
_TERM_GRACE_SEC = 15.0


class TimingError(RuntimeError):
    """A driver run that gave no time for every workload."""


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def _die_with_parent() -> None:
    """A driver this process started dies with it: a killed adapter leaves no driver holding the GPU."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    except (OSError, AttributeError):
        pass


def run_driver(driver: Path, args: list[str], *, timeout: float | None, cwd: Path | None = None) -> Completed:
    """``python <driver> <args>``; past ``timeout`` seconds the driver gets SIGUSR1, which makes the AKLR driver
    print every thread's stack, then its process group SIGTERM and SIGKILL: nothing it started, such as AKLR's
    validate, keeps the GPU once it is given up on."""
    process = subprocess.Popen(
        [sys.executable, str(driver), *args],
        cwd=str(cwd or driver.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_die_with_parent,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return Completed(process.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGUSR1)
    try:
        stdout, stderr = process.communicate(timeout=_STACK_GRACE_SEC)
    except subprocess.TimeoutExpired:
        _signal_group(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=_TERM_GRACE_SEC)
        except subprocess.TimeoutExpired:
            _signal_group(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
    _signal_group(process.pid, signal.SIGKILL)
    return Completed(process.returncode if process.returncode is not None else -9, stdout, stderr, True)


def _signal_group(pgid: int, signum: int) -> None:
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        pass


def run_git(
    workspace: Path, *args: str, stdin: str | None = None, check: bool = False
) -> subprocess.CompletedProcess:
    """``git -C <workspace> <args>``; with ``check`` a failure raises, otherwise the caller reads ``returncode``."""
    return subprocess.run(
        ["git", "-C", str(workspace), *args], input=stdin, capture_output=True, text=True, check=check
    )


def git(workspace: Path, *args: str, stdin: str | None = None, strip: bool = True) -> str:
    """What ``git`` printed; a failure raises."""
    out = run_git(workspace, *args, stdin=stdin, check=True).stdout
    return out.strip() if strip else out


def tree_of(workspace: Path, commit: str) -> str:
    return git(workspace, "rev-parse", f"{commit}^{{tree}}")


def checkout_tree(workspace: Path, commit: str, root: Path) -> Path:
    """The files of ``commit`` in a directory of their own under ``root``, with the workspace's driver: what the
    driver times there is that commit's kernel. Reused while its files are still that commit's: the directory sits
    in the workspace a round's agent works in, so one that changed is removed and refused (TimingError)."""
    tree = tree_of(workspace, commit)
    target = root / tree
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        target.unlink()
        raise TimingError(f"invalid checkout of {commit[:12]}: expected a directory")
    if target.is_dir():
        changed = _changed_files(workspace, tree, target)
        if not changed:
            return target
        shutil.rmtree(target, ignore_errors=True)
        raise TimingError(
            f"the checkout of {commit[:12]} was changed after it was made: {', '.join(changed[:5])}"
        )
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{tree[:12]}.", dir=root))
    archive = subprocess.run(
        ["git", "-C", str(workspace), "archive", "--format=tar", tree], capture_output=True, check=True
    ).stdout
    with tempfile.TemporaryFile() as handle:
        handle.write(archive)
        handle.seek(0)
        with tarfile.open(fileobj=handle) as tar:
            tar.extractall(staging, filter="data")
    shutil.copyfile(workspace / "driver.py", staging / "driver.py")
    try:
        staging.rename(target)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise TimingError(f"could not install the checkout of {commit[:12]}: {error}") from error
    return target


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _changed_files(workspace: Path, tree: str, target: Path) -> list[str]:
    """The files under ``target`` other than ``tree``'s and the workspace's driver: changed, missing or added. Python's
    bytecode caches are removed instead: one put there would run in place of its source."""
    want = {}
    for entry in filter(None, git(workspace, "ls-tree", "-r", "-z", tree, strip=False).split("\0")):
        meta, path = entry.split("\t", 1)
        if meta.split()[1] == "blob":
            want[path] = meta.split()[2]
    want["driver.py"] = _blob((workspace / "driver.py").read_bytes())
    have = {}
    for folder, folders, files in os.walk(target):
        if "__pycache__" in folders:
            folders.remove("__pycache__")
            cache = Path(folder, "__pycache__")
            try:
                if cache.is_symlink():
                    cache.unlink()
                else:
                    shutil.rmtree(cache)
            except OSError as error:
                raise TimingError(f"could not remove the bytecode cache {cache}: {error}") from error
        for name in [*files, *(name for name in folders if Path(folder, name).is_symlink())]:
            path = Path(folder, name)
            data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
            have[path.relative_to(target).as_posix()] = _blob(data)
    return sorted(path for path in want.keys() | have.keys() if want.get(path) != have.get(path))


def _failure_output(stdout_text: str, stderr_text: str, limit: int = 1500) -> str:
    """The tail of a failed driver run, keeping stdout's findings before a bounded stderr tail."""
    stdout = stdout_text.strip()
    stderr = stderr_text.strip()
    if not stderr:
        return stdout[-limit:].strip()
    if not stdout:
        return stderr[-limit:].strip()
    marker = "\n[stderr]\n"
    findings = [line.strip() for line in stdout.splitlines() if line.strip().startswith("aklr_findings:")]
    reserve = min(len(stderr), max(0, min(limit // 2, max(100, limit // 4))))
    stdout_room = max(0, limit - reserve - len(marker))
    if len(stdout) <= stdout_room:
        out = stdout
    elif findings and not all(line in stdout[-stdout_room:] for line in findings):
        selected = " ".join(dict.fromkeys(findings))[:stdout_room]
        rest = stdout_room - len(selected) - 1
        out = selected + ("\n" + stdout[-rest:] if rest > 0 else "")
    else:
        out = stdout[-stdout_room:] if stdout_room else ""
    out = out.strip()
    room = limit - len(out) - len(marker)
    if room > 0:
        tail = stderr[-room:].strip()
        if tail:
            out = f"{out}{marker}{tail}".strip() if out else tail
    return out


def time_once(driver: Path, *, warmup: int, iters: int, timeout: float | None) -> dict[str, float]:
    """Each scored workload's time, from one ``--bench-mode`` run of ``driver``: a workload the driver tags
    ``unscored`` is left out."""
    completed = run_driver(
        driver, ["--bench-mode", "--warmup", str(warmup), "--iters", str(iters)], timeout=timeout
    )
    case_times, unscored, _duplicates = parse_case_timings(completed.stdout)
    for case in unscored:
        case_times.pop(case, None)
    if completed.returncode or not case_times:
        why = "timed out" if completed.timed_out else f"exit {completed.returncode}"
        tail = _failure_output(completed.stdout, completed.stderr)
        raise TimingError(f"{driver} gave no timing ({why}):\n{tail}")
    return case_times


def median_cases(runs: list[dict[str, float]]) -> dict[str, float]:
    cases = set.intersection(*(set(run) for run in runs)) if runs else set()
    return {case: statistics.median(run[case] for run in runs) for case in sorted(cases)}


def time_pairs(
    first: Path,
    second: Path,
    *,
    pairs: int,
    warmup: int,
    iters: int,
    deadline: float | None,
    timeout: float | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """``first`` and ``second`` timed alternately, ``pairs`` times each (ABAB...), as each workload's median: a drift
    of the machine during the pairs moves both alike. Each run has ``timeout`` seconds, and no more than is left
    until ``deadline``; past the deadline no run starts."""
    runs_a: list[dict[str, float]] = []
    runs_b: list[dict[str, float]] = []
    for _ in range(max(1, pairs)):
        for driver, runs in ((first, runs_a), (second, runs_b)):
            left = timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimingError(f"the paired timing ran past its deadline before timing {driver}")
                left = remaining if left is None else min(left, remaining)
            runs.append(time_once(driver, warmup=warmup, iters=iters, timeout=left))
    return median_cases(runs_a), median_cases(runs_b)


# Only rejection may stop a KEEP trial early. Test its lower bound once at the planned sample size.
# NULL_PAIRS pairs measure noise. A failed driver run is retried, ARM_RUNS runs in all.
MAX_PAIRS = 5
NULL_PAIRS = 5
MIN_MARGIN = 0.001
PAIR_METHOD = "anchor-score-v1"
ARM_RUNS = 3
# One-sided 95% Student-t critical values by degrees of freedom (the first four keep the published table).
_T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132}


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    max_iterations, epsilon, tiny = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    beta = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return beta * _betacf(a, b, x) / a
    return 1.0 - beta * _betacf(b, a, 1.0 - x) / b


@functools.lru_cache(maxsize=None)
def _t95(degrees: int) -> float:
    """The one-sided 95% Student-t critical value for the actual degrees of freedom."""
    if degrees in _T95:
        return _T95[degrees]
    # Student-t CDF(t) = 1 - I_{df/(df+t^2)}(df/2, 1/2) / 2; solve CDF(t) = 0.95.
    low, high = 0.0, 1.0
    for _ in range(80):
        middle = (low + high) / 2.0
        if _betai(degrees / 2.0, 0.5, middle) < 0.1:
            low = middle
        else:
            high = middle
    x = (low + high) / 2.0
    return math.sqrt(degrees * (1.0 / x - 1.0))


def _bound(scores: list[float], sign: int) -> float:
    """The one-sided 95% bound on the mean of ``scores``: the upper one with ``sign`` 1, the lower one with -1."""
    spread = _t95(len(scores) - 1) * statistics.stdev(scores) / math.sqrt(len(scores))
    return statistics.fmean(scores) + sign * spread


def bounds(scores: list[float]) -> tuple[float, float]:
    """The one-sided 95% lower and upper bounds on the mean of two or more pairs' scores."""
    return _bound(scores, -1), _bound(scores, 1)


def time_driver(
    driver: Path, *, warmup: int, iters: int, timeout: float | None = None, deadline: float | None = None
) -> dict[str, float]:
    """``time_once``, in a fresh process again where it fails, ARM_RUNS runs in all; none starts past ``deadline``."""
    failure = None
    for run in range(1, ARM_RUNS + 1):
        left = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        if left is not None and left <= 0:
            raise TimingError(f"the timing ran past its deadline before timing {driver}")
        try:
            return time_once(driver, warmup=warmup, iters=iters, timeout=left)
        except TimingError as error:
            failure = error
            print(f"kernelforge: run {run} of {ARM_RUNS}: {error}", file=sys.stderr)
    raise TimingError(f"{failure}\n(failed in each of {ARM_RUNS} fresh processes)")


def _arm(name: str, driver: Path, **run) -> dict[str, float]:
    try:
        return time_driver(driver, **run)
    except TimingError as error:
        raise TimingError(f"{name}: {error}") from error


def _pair(first: Path, second: Path, rng, names=("the candidate", "the kept kernel"), *, anchor=None, **run):
    """A run of each, in an order ``rng`` draws. Score both arms against the same campaign anchor and
    divide their scores. Averaging the per-case ratios would change the weights whenever the incumbent changes.
    A ratio above 1 means the first arm is faster."""
    if rng.random() < 0.5:
        a = _arm(names[0], first, **run)
        b = _arm(names[1], second, **run)
    else:
        b = _arm(names[1], second, **run)
        a = _arm(names[0], first, **run)
    if set(a) != set(b):
        raise TimingError(f"the two kernels timed different workloads: {sorted(set(a) ^ set(b))}")
    if anchor is None:
        if len(a) != 1:
            raise TimingError("a multi-workload pair needs the campaign's anchor")
        anchor = b
    return a, b, mean_case_speedup(anchor, a) / mean_case_speedup(anchor, b)


def null_floor(driver: Path, *, rng, **run) -> float:
    """How far apart two runs of one kernel read: the upper bound of NULL_PAIRS pairs of it beside itself, less 1."""
    pairs = [
        _pair(driver, driver, rng, ("the kept kernel", "the kept kernel"), **run)[2]
        for _ in range(NULL_PAIRS)
    ]
    return max(0.0, _bound(pairs, 1) - 1.0)


def measure_pairs(first: Path, second: Path, *, pairs: int, rng, screen_margin: float | None = None, **run):
    """Time a fixed number of pairs. With a screening margin, stop after the initial pairs only on a loss
    and otherwise finish all planned pairs before testing for a win."""
    runs_a, runs_b, scores = [], [], []
    initial = max(pairs, 2)
    planned = initial if screen_margin is None else max(initial, MAX_PAIRS)
    for _ in range(planned):
        a, b, score = _pair(first, second, rng, **run)
        runs_a.append(a)
        runs_b.append(b)
        scores.append(score)
        if screen_margin is not None and len(scores) == initial and statistics.fmean(scores) < screen_margin:
            break
    return runs_a, runs_b, scores


def paired_keep(candidate: Path, incumbent: Path, *, pairs: int, floor: float, rng, **run) -> dict:
    """Screen on the initial mean. A KEEP requires the lower bound at the final, preplanned sample size
    to clear the margin, including the campaign's measured noise."""
    margin = 1.0 + max(floor, MIN_MARGIN)
    runs_c, runs_i, scores = measure_pairs(
        candidate,
        incumbent,
        pairs=pairs,
        screen_margin=margin,
        rng=rng,
        **run,
    )
    lower = _bound(scores, -1)
    return {
        "candidate": median_cases(runs_c),
        "incumbent": median_cases(runs_i),
        "scores": scores,
        "lower": lower,
        "required": margin,
        "kept": len(scores) >= MAX_PAIRS and lower >= margin,
    }
