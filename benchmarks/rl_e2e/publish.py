# SPDX-License-Identifier: MIT
"""Merge one run's report site into site-data's rl/ section, as mono and e2e do (utils.site.merge_groups): a red run
is shown red, and a run without a measurement is noted beside the results it did not replace.

The section's previous state, without the runs/ archive, is kept under history/<its run id>/ (utils.history),
re-rendered like the latest one. `rerender` rebuilds that section's pages, and those of its past states, from the
results they already hold, with this checkout's code.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from agentx.utils import target_path
from utils import history
from utils.files import read_json, write_json
from utils.gh import ConfigError, repo_url
from utils.site import git_descends, merge_groups, rerender_groups, write_summary

from rl_e2e.plan import SCHEMA, configured_groups
from rl_e2e.report import TITLE, entry, render_group, render_index

SECTION = "rl"


def keeps(published: dict | None, attempt: dict) -> bool:
    """Whether a group's published row stays over this run's incomplete attempt: it has a comparison, the attempt
    has none."""
    return bool(published and published.get("tok_ratio") is not None and attempt.get("tok_ratio") is None)


def groups_of(section: Path) -> dict:
    path = section / "latest.json"
    return read_json(path).get("groups", {}) if path.is_file() else {}


def finish(section: Path, latest: dict, before: dict, last_run: dict | None, home: str) -> None:
    """Carry each group's last green commit, where triage.py's range starts, over from the rows `before`; then write
    latest.json, the index and the section's entry on the home page."""
    for key, row in latest["groups"].items():
        green = row["aklr_sha"] if row["status"] == "ok" else before.get(key, {}).get("last_green")
        row["last_green"] = green
    write_json(section / "latest.json", latest)
    (section / "index.html").write_text(render_index(list(latest["groups"].values()), repo_url(), home))
    write_summary(section, SECTION, TITLE, latest, last_run)


def merge(
    site: Path, section: Path, source: dict, *, descends: Callable[[str, str], bool] = git_descends
) -> dict:
    """Merge the run's groups and rebuild the index. A re-test of one commit is refused."""
    if retests := [row["key"] for row in read_json(site / "manifest.json")["groups"] if not row["publish"]]:
        raise ConfigError(f"a re-test is never published: {', '.join(retests)}")
    before = groups_of(section)
    latest, previous = merge_groups(
        site,
        section,
        source,
        configured_groups(),
        group_path=target_path,
        keeps=keeps,
        descends=descends,
        schema=SCHEMA,
    )
    finish(section, latest, before, source, "../index.html")
    if previous is not None:
        rerender_past(previous)
    history.prune(section)
    return latest


def rerender(section: Path, *, home: str = "../index.html") -> dict:
    """Re-render every group page and the index from the section's own results; no data changes.

    `home` is the dashboard home seen from the section's index.
    """
    before = groups_of(section)
    latest = rerender_groups(
        section, group_path=target_path, entry=entry, render_group=render_group, schema=SCHEMA
    )
    summary = section / "section.json"
    finish(section, latest, before, read_json(summary).get("last_run") if summary.is_file() else None, home)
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
    parser = argparse.ArgumentParser(prog="python3 -m rl_e2e publish", description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="this run's report site")
    parser.add_argument("--section", type=Path, required=True, help="rl/ in a site-data checkout")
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
        latest = merge(args.site, args.section, source)
    except (ConfigError, ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for key, row in latest["groups"].items():
        print(f"{key}: {row['status']} from run {row['source']['run_id']}")
    return 0


def rerender_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m rl_e2e rerender",
        description="Re-render site-data/rl pages from the results it holds, with this checkout's code.",
    )
    parser.add_argument("section", type=Path, help="rl/ in a site-data checkout; edited in place")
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
