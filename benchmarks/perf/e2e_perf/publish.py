# SPDX-License-Identifier: MIT
"""Merge one run's report site into site-data's e2e/ section; groups the run skipped keep their results,
and so do groups whose attempt did not complete while they hold measured results, beside a note of it.

The section's previous state, without the runs/ archive, is kept under history/<its run id>/
(perf_utils.history), re-rendered like the latest one. `rerender` rebuilds that section's pages, and
those of its past states, from the results they already hold, with this checkout's code.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from perf_utils import history
from perf_utils.gh import ConfigError, repo_url

from e2e_perf.model_config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    group_key,
    group_path,
    groups,
    load_config,
)
from e2e_perf.report import TITLE, entry, render_group, render_index
from e2e_perf.utils import SCHEMA, read_json, utc_now, write_json


def git_descends(commit: str, ancestor: str) -> bool:
    """Whether commit strictly descends from ancestor in this checkout; unknown commits do not."""
    if commit == ancestor:
        return False
    done = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", ancestor, commit],
        capture_output=True,
        check=False,
    )
    return done.returncode == 0


def remove_tree(path: Path, root: Path) -> None:
    """Remove a group directory and the parents it leaves empty, up to the section root."""
    shutil.rmtree(path, ignore_errors=True)
    for parent in path.parents:
        if parent == root or not parent.is_relative_to(root):
            break
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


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


def attempt(row: dict, source: dict) -> dict:
    """A failed attempt to note beside the last good results it did not replace."""
    return {
        "status": row["status"],
        "error": row.get("error"),
        "run_key": row.get("run_key"),
        "run_id": source["run_id"],
        "run_url": row.get("run_url") or source["run_url"],
        "commit": source["commit"],
        "at": utc_now(),
    }


def write_summary(
    section: Path, latest: dict, last_run: dict | None, section_id: str = "e2e", title: dict = TITLE
) -> None:
    """The section's entry for the dashboard home page: its groups' status counts and last run."""
    rows = list(latest["groups"].values())
    counts: dict[str, int] = {}
    for row in rows:
        # a row kept over an incomplete attempt counts as that attempt
        status = (row.get("last_attempt") or row)["status"]
        counts[status] = counts.get(status, 0) + 1
    write_json(
        section / "section.json",
        {
            "schema": 1,
            "id": section_id,
            "title": dict(title),
            "path": "index.html",
            "updated_at": latest["updated_at"],
            "last_run": last_run,
            "targets": len(rows),
            "status_counts": counts,
        },
    )


def merge_groups(
    site: Path,
    section: Path,
    source: dict,
    configured: list[str],
    *,
    keeps: Callable[[dict | None, dict], bool],
    descends: Callable[[str, str], bool],
    schema: int = SCHEMA,
) -> tuple[dict, Path | None]:
    """Replace the run's groups in a section of model/target/framework groups, keep the others, drop groups no
    longer configured, and write its latest.json; `configured` lists the configured group keys in page order.
    Returns the new latest.json and the section's previous state, copied to history/ (history.archive) for the
    caller to re-render.

    A group published from a newer main commit is kept: re-running an older commit must not replace it.
    A completed attempt replaces a group's results; an incomplete one replaces them unless
    `keeps(published row, attempt row)`, and then notes itself in `last_attempt`; the kept run key still differs
    from the plan's, so the next scheduled run retries the group.
    Groups are dropped only when no published group is newer than this run, so an older config cannot
    remove groups added since.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source["run_id"]):
        raise ConfigError(f"invalid run id {source['run_id']!r}")
    run = {row["key"]: row for row in read_json(site / "manifest.json")["groups"]}
    if missing := sorted(key for key in run if key not in configured):
        raise ConfigError(f"the run measured groups that are not configured: {', '.join(missing)}")
    previous = history.archive(section, source["run_id"], skip=("runs",))
    latest_path = section / "latest.json"
    prior = read_json(latest_path) if latest_path.is_file() else {}
    entries = dict(prior.get("groups", {})) if prior.get("schema") == schema else {}
    newer = {
        key
        for key, entry in entries.items()
        if (commit := (entry.get("source") or {}).get("commit")) and descends(commit, source["commit"])
    }
    for key, row in run.items():
        if key in newer:
            print(f"{key}: kept the result of newer commit {entries[key]['source']['commit'][:12]}")
            continue
        relative = group_path(*key.split("/"))
        prior_row = entries.get(key)
        if (
            not row.get("complete")
            and keeps(prior_row, row)
            and (section / relative / "results.json").is_file()
        ):
            entries[key] = {**prior_row, "last_attempt": attempt(row, source)}
            print(f"{key}: {row['status']}; kept the results of run {prior_row['source']['run_id']}")
            continue
        remove_tree(section / relative, section)
        if (site / relative).is_dir():
            shutil.copytree(site / relative, section / relative)
            if (site / relative / "results.json").is_file():
                archive = section / "runs" / source["run_id"] / relative / "results.json"
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(site / relative / "results.json", archive)
        entries[key] = {**row, "run_url": row.get("run_url") or source["run_url"], "source": source}
    if newer:
        entries = {key: entries[key] for key in [*configured, *entries] if key in entries}
    else:
        entries = {key: entries[key] for key in configured if key in entries}
    for path in section.glob("models/*/targets/*/frameworks/*"):
        if path.is_dir() and group_key(path.parts[-5], path.parts[-3], path.parts[-1]) not in entries:
            remove_tree(path, section)
    latest = {"schema": schema, "updated_at": utc_now(), "groups": entries}
    write_json(latest_path, latest)
    return latest, previous


def merge(
    site: Path,
    section: Path,
    source: dict,
    *,
    config: Path | str = DEFAULT_CONFIG,
    descends: Callable[[str, str], bool] = git_descends,
) -> dict:
    """Merge the run's groups (merge_groups) and rebuild the index; a group needs a matched AKLR on / off pair to
    keep its results over an incomplete attempt."""
    loaded = load_config(config)
    configured = [
        group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]) for g in groups(loaded)
    ]
    latest, previous = merge_groups(
        site,
        section,
        source,
        configured,
        keeps=lambda published, _attempt: usable(published),
        descends=descends,
    )
    rows = list(latest["groups"].values())
    workloads = index_workloads(section, rows, loaded["workloads"])
    (section / "index.html").write_text(render_index(rows, repo_url(), workloads))
    write_summary(section, latest, source)
    if previous is not None:
        rerender_past(previous, config=config)
    history.prune(section)
    return latest


def rerender_groups(
    section: Path,
    entry: Callable[[dict, dict, str | None], dict],
    render_group: Callable[[dict, dict, str], str],
    schema: int = SCHEMA,
) -> dict:
    """Re-render every group page of a section from its own results with `entry` and `render_group`, and write
    the refreshed rows to its latest.json; no data changes."""
    latest_path = section / "latest.json"
    latest = read_json(latest_path)
    if latest.get("schema") != schema:
        raise ValueError(f"{section / 'latest.json'} schema {latest.get('schema')!r} is not {schema}")
    repo = repo_url()
    for key, row in latest["groups"].items():
        path = section / group_path(*key.split("/")) / "results.json"
        if not row.get("report") or not path.is_file():
            continue
        results = read_json(path)
        if group_key(results["model"]["id"], results["target"]["id"], results["framework"]["id"]) != key:
            raise ValueError(f"{key} holds results of another group")
        fresh = {**entry(row, results, row.get("run_url")), "source": row.get("source")}
        if row.get("last_attempt"):
            fresh["last_attempt"] = row["last_attempt"]
        (path.parent / "index.html").write_text(render_group(results, fresh, repo))
        latest["groups"][key] = fresh
    write_json(latest_path, latest)
    return latest


def rerender(section: Path, *, config: Path | str = DEFAULT_CONFIG, home: str = "../index.html") -> dict:
    """Re-render every group page and the index from the section's own results; no data changes.

    `home` is the dashboard home seen from the section's index.
    """
    latest = rerender_groups(section, entry, render_group)
    rows = list(latest["groups"].values())
    workloads = index_workloads(section, rows, load_config(config)["workloads"])
    (section / "index.html").write_text(render_index(rows, repo_url(), workloads, home=home))
    summary = section / "section.json"
    write_summary(section, latest, read_json(summary).get("last_run") if summary.is_file() else None)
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
