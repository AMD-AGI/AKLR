# SPDX-License-Identifier: MIT
"""What a version serves of the workload: every call an AKLR kernel served, and every fallback with its reason."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from e2e_perf.runtime import await_ready, dry_run
from utils.files import utc_now, write_json

from workload.session import Session
from workload.version import Version

# aklr/core/runtime/dispatch/_trace.py; a process logs each distinct call once
CALL = re.compile(
    r"\[aklr op\] pid=(?P<pid>\d+) contract=(?P<contract>\S+) scenario=(?P<scenario>\S+) "
    r"point=(?P<point>.*?) result=(?P<result>\S+) kernel=(?P<kernel>\S+) reason=(?P<reason>\S+)"
)
# The same file; a call of an engine's function that a route of AKLR replaces
ROUTE = re.compile(
    r"\[aklr plugin\] pid=\d+ framework=\S+ target=(?P<target>\S+) route=(?P<route>\S+) "
    r"result=(?P<result>\S+) reason=(?P<reason>\S+)"
)
# The prompts sent per concurrent request when the workload defines no dry run.
PROMPTS_PER_CONC = 2


def read_calls(log: Path) -> list[dict]:
    """The distinct calls of a server's log, each with the number of processes that made it."""
    processes = defaultdict(set)
    with log.open(errors="replace") as lines:
        for match in filter(None, map(CALL.search, lines)):
            call = match.groupdict()
            processes[tuple(call.items())[1:]].add(call["pid"])
    return [{**dict(call), "processes": len(pids)} for call, pids in processes.items()]


def read_routes(log: Path) -> list[dict]:
    """The routes that a server's log shows were called, with each result once."""
    with log.open(errors="replace") as lines:
        called = {match.groups(): match.groupdict() for match in filter(None, map(ROUTE.search, lines))}
    return list(called.values())


def judge(calls: list[dict], kernels: list[dict]) -> list[dict]:
    """Whether each expected kernel served a call, and where; and where its contract's other calls went, by the
    kernel that served them or the reason they fell back."""
    judged = []
    for kernel in kernels:
        points, others, fallbacks = [], defaultdict(list), defaultdict(list)
        for call in calls:
            if call["contract"] != kernel["contract"]:
                continue
            if call["result"] != "served":
                fallbacks[call["reason"]].append(call["point"])
            elif call["kernel"].endswith(f":{kernel['kernel']}"):
                points.append(call["point"])
            else:
                others[call["kernel"]].append(call["point"])
        judged.append(
            {
                **kernel,
                "served": bool(points),
                "points": points,
                "other_kernels": dict(others),
                "fallbacks": dict(fallbacks),
            }
        )
    return judged


def why_not_served(kernel: dict) -> str:
    reasons = [f"fell back for {reason} at {'; '.join(at)}" for reason, at in kernel["fallbacks"].items()]
    reasons += [f"{other} served {'; '.join(at)}" for other, at in kernel["other_kernels"].items()]
    return f"{kernel['path']} was not served: {', '.join(reasons) or 'no call reached ' + kernel['contract']}"


def check(session: Session, version: Version) -> list[dict]:
    """Serve the workload's dry run with AKLR's trace on, add the version to served.json, and return its expected
    kernels, judged. The trace slows the server, so this server measures nothing."""
    print(f"[{utc_now()}] version {version.label} · what AKLR serves", flush=True)
    plan, out = session.plan, session.out / "served" / version.label
    with session.server(version, out, {"AKLR_TRACE": "all"}) as server:
        if down := await_ready(server, plan["recipe"]["runtime"], session.host):
            raise RuntimeError(f"version {version.label}: {down}")
        for workload in plan["workloads"]:
            prompts = workload["dry_run_prompts_per_conc"] or PROMPTS_PER_CONC
            for conc in workload["concurrency"]:
                traffic = {**workload, "dry_run_prompts_per_conc": prompts}
                dry_run(plan, server, session.host, traffic, conc, out / f"c{conc}", {})
    calls = read_calls(out / "server.log")
    expected = judge(calls, version.kernels)
    session.results.setdefault("served", {})[version.label] = expected
    session.save()
    report = {
        "expected": expected,
        "served": [call for call in calls if call["result"] == "served"],
        "fallbacks": [call for call in calls if call["result"] == "fallback"],
        "routes": read_routes(out / "server.log"),
    }
    session.served_reports[version.label] = report
    write_json(session.out / "served.json", session.served_reports)
    print(f"  -> {len(report['served'])} calls served, {len(report['fallbacks'])} fell back", flush=True)
    return expected


def check_versions(session: Session, versions: list[Version]) -> str | None:
    """Check each version; the outcome "invalid" when an expected kernel is not served, else None."""
    missing = [
        f"version {version.label}: {why_not_served(kernel)}"
        for version in versions
        for kernel in check(session, version)
        if not kernel["served"]
    ]
    session.results["error"] = "; ".join(missing) or None
    return "invalid" if missing else None


def run(session: Session) -> str:
    return check_versions(session, session.versions) or "served"
