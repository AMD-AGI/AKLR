# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fetch an approved Crystal export and render its section of the site, crystal/."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BYTES = 2_000_000
MAX_RUNS = 100
MAX_TASKS = 32
STATUSES = {"success": "ok", "neutral": "informational", "failure": "failed", "cancelled": "not-run"}
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._/,()+:@-]{0,119}")
REPO = "https://github.com/AMD-AGI/AKLR"


def validate_export(data: object) -> list[dict]:
    if (
        not isinstance(data, dict)
        or not {"schema", "runs"} <= data.keys() <= {"schema", "runs", "superseded_result_ids"}
        or type(data["schema"]) is not int
        or data["schema"] != 1
        or not isinstance(data["runs"], list)
        or len(data["runs"]) > MAX_RUNS
    ):
        raise ValueError("invalid Crystal export envelope")
    seen = set()
    for run in data["runs"]:
        required = {"result_id", "commit_sha", "completed_at", "conclusion"}
        if not isinstance(run, dict) or not required <= run.keys() <= required | {"model", "tasks"}:
            raise ValueError("invalid Crystal result fields")
        if (
            not isinstance(run["result_id"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", run["result_id"])
            or run["result_id"] in seen
            or not isinstance(run["commit_sha"], str)
            or not re.fullmatch(r"[0-9a-f]{40}", run["commit_sha"])
            or not isinstance(run["conclusion"], str)
            or run["conclusion"] not in STATUSES
            or not isinstance(run["completed_at"], str)
            or not re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", run["completed_at"]
            )
        ):
            raise ValueError("invalid Crystal result metadata")
        datetime.strptime(run["completed_at"], "%Y-%m-%dT%H:%M:%SZ")
        seen.add(run["result_id"])
        if "model" in run and (not isinstance(run["model"], str) or not LABEL.fullmatch(run["model"])):
            raise ValueError("invalid Crystal model label")
        tasks = run.get("tasks", [])
        if not isinstance(tasks, list) or len(tasks) > MAX_TASKS:
            raise ValueError("invalid Crystal task list")
        for task in tasks:
            if not isinstance(task, dict) or set(task) != {"label", "metric", "score", "samples"}:
                raise ValueError("invalid Crystal task fields")
            if any(not isinstance(task[k], str) or not LABEL.fullmatch(task[k]) for k in ("label", "metric")):
                raise ValueError("invalid Crystal task label or metric")
            score = task["score"]
            samples = task["samples"]
            if (
                type(score) not in (int, float)
                or not 0 <= score <= 1
                or not math.isfinite(score)
                or type(samples) is not int
                or not 1 <= samples <= 2**31 - 1
            ):
                raise ValueError("invalid Crystal score or sample count")
    retired = data.get("superseded_result_ids", [])
    if (
        not isinstance(retired, list)
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value) for value in retired)
        or len(set(retired)) != len(retired)
        or seen.intersection(retired)
    ):
        raise ValueError("invalid superseded Crystal result IDs")
    return data["runs"]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_export(url: str, token: str) -> dict:
    target = urlsplit(url)
    if (
        target.scheme != "https"
        or not target.hostname
        or target.username is not None
        or target.query
        or target.fragment
        or not token
    ):
        raise ValueError("configure an HTTPS Crystal export URL and read token")
    request = Request(
        target.geturl() + "?include_superseded=1",
        headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
    )
    with build_opener(NoRedirect()).open(request, timeout=30) as response:
        if response.status != 200:
            raise ValueError("unexpected Crystal export response")
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Crystal export exceeds the response limit")
    snapshot = json.loads(raw)
    validate_export(snapshot)
    return snapshot


def require_main_commit(sha: str, main: str) -> None:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, main],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        raise ValueError("Crystal result references a commit outside the checked AKLR main history")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def render_section(
    section: Path,
    incoming: list[dict],
    main: str,
    *,
    superseded_result_ids: Sequence[str] = (),
) -> None:
    datafile = section / "data.json"
    previous = (
        json.loads(datafile.read_text(encoding="utf-8")) if datafile.exists() else {"schema": 1, "runs": []}
    )
    old_runs = validate_export(previous)
    retired = set(previous.get("superseded_result_ids", ())) | set(superseded_result_ids)
    by_id = {run["result_id"]: run for run in old_runs if run["result_id"] not in retired}
    for sha in {run["commit_sha"] for run in incoming}:
        require_main_commit(sha, main)
    for run in incoming:
        if run["result_id"] in retired:
            continue
        if by_id.setdefault(run["result_id"], run) != run:
            raise ValueError("Crystal reused a published result ID with different data")
    runs = sorted(by_id.values(), key=lambda run: (run["completed_at"], run["result_id"]), reverse=True)[
        :MAX_RUNS
    ]
    if not runs and not retired:
        return

    rows = []
    counts: dict[str, int] = {}
    for run in runs:
        sha = run["commit_sha"]
        conclusion = run["conclusion"]
        status = STATUSES[conclusion]
        counts[status] = counts.get(status, 0) + 1
        tasks = [
            f"<li>{escape(task['label'])} ({escape(task['metric'])}): "
            f"{task['score']:.2%} · {task['samples']} samples</li>"
            for task in run.get("tasks", [])
        ]
        summary = "<ul>" + "".join(tasks) + "</ul>" if tasks else "Status only"
        rows.append(
            f'<tr><td>{run["completed_at"]}</td><td><a href="{REPO}/commit/{sha}">{sha[:12]}</a></td>'
            f"<td>{conclusion}</td><td>{escape(run.get('model', '—'))}</td><td>{summary}</td></tr>"
        )

    section.mkdir(parents=True, exist_ok=True)
    (section / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Crystal correctness</title><a href="../index.html">AKLR Dashboard</a>
<h1>Crystal correctness</h1><table><thead><tr><th>Completed (UTC)</th><th>AKLR commit</th>
<th>Conclusion</th><th>Model</th><th>Approved scores</th></tr></thead><tbody>"""
        + "".join(rows)
        + "</tbody></table></html>\n",
        encoding="utf-8",
    )
    snapshot = {"schema": 1, "runs": runs}
    if retired:
        snapshot["superseded_result_ids"] = sorted(retired)
    write_json(datafile, snapshot)
    write_json(
        section / "section.json",
        {
            "schema": 1,
            "id": "crystal",
            "title": {"en": "Crystal correctness", "zh": "Crystal 正确性"},
            "path": "index.html",
            "updated_at": runs[0]["completed_at"] if runs else None,
            "last_run": {"commit": runs[0]["commit_sha"]} if runs else None,
            "status_counts": counts,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("output", type=Path)
    render = sub.add_parser("render")
    render.add_argument("input", type=Path)
    render.add_argument("main")
    render.add_argument("section", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            snapshot = fetch_export(
                os.environ.get("CRYSTAL_RESULTS_URL", ""), os.environ.get("CRYSTAL_RESULTS_TOKEN", "")
            )
            write_json(args.output, snapshot)
        else:
            snapshot = json.loads(args.input.read_text(encoding="utf-8"))
            render_section(
                args.section,
                validate_export(snapshot),
                args.main,
                superseded_result_ids=snapshot.get("superseded_result_ids", ()),
            )
    except (ValueError, OSError, URLError):
        # The fetch environment may expose private hosts and credentials in exception text.
        print(
            f"Crystal site-data {args.command} failed; check the export and workflow configuration.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
