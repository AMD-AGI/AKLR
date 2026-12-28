# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Merge one run's report site into site-data's mono/ section; groups the run skipped keep their results, and so
do groups whose incomplete attempt missed a side they hold (`keeps`), beside a note of it.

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
from utils.site import git_descends, group_key, merge_groups, rerender_groups, write_summary

from mono.config import DEFAULT_CONFIG, SCHEMA, SIDES, group_path, groups, load_config
from mono.report import THROUGHPUT, TITLE, entry, render_group, render_index


def measured(row: dict | None) -> set[str]:
    """The sides a group's row holds a measurement of."""
    return {side for side in SIDES if row and row.get(f"{side}_{THROUGHPUT}") is not None}


def keeps(published: dict | None, attempt: dict) -> bool:
    """Whether a group's published row stays over this run's incomplete attempt: it holds a side the attempt did
    not measure. A group whose framework side keeps failing so shows each run's AKLR side."""
    return bool(measured(published) - measured(attempt))


def merge(
    site: Path,
    section: Path,
    source: dict,
    *,
    config: Path | str = DEFAULT_CONFIG,
    descends: Callable[[str, str], bool] = git_descends,
) -> dict:
    """Merge the run's groups as e2e does (utils.site.merge_groups) and rebuild the index."""
    configured = [
        group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"])
        for g in groups(load_config(config))
    ]
    latest, previous = merge_groups(
        site,
        section,
        source,
        configured,
        group_path=group_path,
        keeps=keeps,
        descends=descends,
        schema=SCHEMA,
    )
    (section / "index.html").write_text(render_index(list(latest["groups"].values()), repo_url()))
    write_summary(section, "mono", TITLE, latest, source)
    if previous is not None:
        rerender_past(previous)
    history.prune(section)
    return latest


def rerender(section: Path, *, home: str = "../index.html") -> dict:
    """Re-render every group page and the index from the section's own results; no data changes.

    `home` is the dashboard home seen from the section's index.
    """
    latest = rerender_groups(
        section, group_path=group_path, entry=entry, render_group=render_group, schema=SCHEMA
    )
    (section / "index.html").write_text(render_index(list(latest["groups"].values()), repo_url(), home))
    summary = section / "section.json"
    write_summary(
        section, "mono", TITLE, latest, read_json(summary).get("last_run") if summary.is_file() else None
    )
    return latest


def rerender_past(snapshot: Path) -> bool:
    """Re-render one past state in place; one this code can no longer read keeps its pages."""
    try:
        rerender(snapshot, home=history.HOME)
    except (ConfigError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"warning: kept the pages of history/{snapshot.name}: {error}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mono publish", description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="this run's report site")
    parser.add_argument("--section", type=Path, required=True, help="mono/ in a site-data checkout")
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
        prog="python3 -m mono rerender",
        description="Re-render site-data/mono pages from the results it holds, with this checkout's code.",
    )
    parser.add_argument("section", type=Path, help="mono/ in a site-data checkout; edited in place")
    args = parser.parse_args(argv)
    if not (args.section / "latest.json").is_file():
        print(f"{args.section} has no latest.json; nothing to re-render")
        return 0
    try:
        latest = rerender(args.section)
    except (ConfigError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for key, row in latest["groups"].items():
        print(f"{key}: {row['status']}" + (" (re-rendered)" if row.get("report") else " (index only)"))
    for snapshot in history.snapshots(args.section):
        if rerender_past(snapshot):
            print(f"history/{snapshot.name}: re-rendered")
    return 0
