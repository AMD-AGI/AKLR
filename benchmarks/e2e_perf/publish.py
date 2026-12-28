# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Merge one run's report site into site-data's e2e/ section; groups the run skipped keep their results,
and so do groups whose attempt did not complete while they hold measured results, beside a note of it.

The section's previous state, without the runs/ archive, is kept under history/<its run id>/
(utils.history), re-rendered like the latest one. `rerender` rebuilds that section's pages, and
those of its past states, from the results they already hold, with this checkout's code.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from utils import history
from utils.files import read_json
from utils.gh import ConfigError, repo_url
from utils.site import git_descends, merge_groups, rerender_groups, write_summary

from e2e_perf.model_config import (
    DEFAULT_CONFIG,
    group_key,
    group_path,
    groups,
    load_config,
)
from e2e_perf.report import TITLE, entry, render_group, render_index
from e2e_perf.utils import SCHEMA


def index_workloads(section: Path, rows: list[dict], configured: list[dict]) -> list[dict]:
    """The workloads the shown results measured, from their own records; the config's when none hold any."""
    measured: dict[tuple, dict] = {}
    for row in rows:
        path = section / group_path(row["model"]["id"], row["target"]["id"], row["framework"]["id"])
        if not row.get("report") or not (path / "results.json").is_file():
            continue
        for workload in read_json(path / "results.json")["run"].get("workloads") or []:
            measured.setdefault((workload["id"], workload["isl"], workload["osl"]), workload)
    return list(measured.values()) or configured


def usable(row: dict | None) -> bool:
    """Whether a group's row has a report with at least one matched AKLR on / off pair."""
    return bool(row and row.get("report") and row.get("matched"))


def merge(
    site: Path,
    section: Path,
    source: dict,
    *,
    config: Path | str = DEFAULT_CONFIG,
    descends: Callable[[str, str], bool] = git_descends,
) -> dict:
    """Replace the run's groups, keep the others, drop groups no longer configured, and rebuild the index.

    A group published from a newer main commit is kept: re-running an older commit must not replace it.
    Only a completed attempt replaces a group's measured results: an incomplete one keeps them, noting
    itself in `last_attempt`, and their run key still differs from the plan's, so the next scheduled run
    retries the group. An incomplete attempt still replaces a group that holds no matched pair.
    Groups are dropped only when no published group is newer than this run, so an older config cannot
    remove groups added since.
    """
    loaded = load_config(config)
    configured = [
        group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]) for g in groups(loaded)
    ]
    latest, previous = merge_groups(
        site,
        section,
        source,
        configured,
        group_path=group_path,
        keeps=lambda published, _attempt: usable(published),
        descends=descends,
        schema=SCHEMA,
    )
    rows = list(latest["groups"].values())
    workloads = index_workloads(section, rows, loaded["workloads"])
    (section / "index.html").write_text(render_index(rows, repo_url(), workloads))
    write_summary(section, "e2e", TITLE, latest, source)
    if previous is not None:
        rerender_past(previous, config=config)
    history.prune(section)
    return latest


def rerender(section: Path, *, config: Path | str = DEFAULT_CONFIG, home: str = "../index.html") -> dict:
    """Re-render every group page and the index from the section's own results; no data changes.

    `home` is the dashboard home seen from the section's index.
    """
    latest = rerender_groups(
        section, group_path=group_path, entry=entry, render_group=render_group, schema=SCHEMA
    )
    rows = list(latest["groups"].values())
    workloads = index_workloads(section, rows, load_config(config)["workloads"])
    (section / "index.html").write_text(render_index(rows, repo_url(), workloads, home=home))
    summary = section / "section.json"
    write_summary(
        section, "e2e", TITLE, latest, read_json(summary).get("last_run") if summary.is_file() else None
    )
    return latest


def rerender_past(snapshot: Path, *, config: Path | str = DEFAULT_CONFIG) -> bool:
    """Re-render one past state in place; one this code can no longer read keeps its pages."""
    try:
        rerender(snapshot, config=config, home=history.HOME)
    except (ConfigError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"warning: kept the pages of history/{snapshot.name}: {error}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m e2e_perf publish", description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="this run's report site")
    parser.add_argument("--section", type=Path, required=True, help="e2e/ in a site-data checkout")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--commit", required=True, help="the main commit this run measured")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--event", required=True)
    args = parser.parse_args(argv)
    source = {
        "run_id": args.run_id,
        "run_url": args.run_url,
        "commit": args.commit,
        "ref": args.ref,
        "event": args.event,
    }
    try:
        latest = merge(args.site, args.section, source, config=args.config)
    except (ConfigError, ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for key, row in latest["groups"].items():
        print(f"{key}: {row['status']} from run {row['source']['run_id']}")
    return 0


def rerender_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m e2e_perf rerender",
        description="Re-render site-data/e2e pages from the results it holds, with this checkout's code.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("section", type=Path, help="e2e/ in a site-data checkout; edited in place")
    args = parser.parse_args(argv)
    if not (args.section / "latest.json").is_file():
        print(f"{args.section} has no latest.json; nothing to re-render")
        return 0
    try:
        latest = rerender(args.section, config=args.config)
    except (ConfigError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for key, row in latest["groups"].items():
        print(f"{key}: {row['status']}" + (" (re-rendered)" if row.get("report") else " (index only)"))
    for snapshot in history.snapshots(args.section):
        if rerender_past(snapshot, config=args.config):
            print(f"history/{snapshot.name}: re-rendered")
    return 0
