# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Merge one run's report site into site-data's accuracy/ section; groups the run skipped keep their results.

Each group keeps its reference (the newest complete one) in latest.json, where the next plan reads it, and
its score history of the last 30 days in history.json, from which its page draws the trend. Every run's
results are archived under runs/<run-id>/.

The section's previous state, without the runs/ archive, is kept under history/<its run id>/
(utils.history), re-rendered like the latest one. `rerender` rebuilds that section's pages, and those of
its past states, from the results they already hold, with this checkout's code.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from utils import history as past
from utils.files import read_json, utc_now, write_json
from utils.gh import ConfigError, repo_url
from utils.site import git_descends, remove_tree, write_summary

from accuracy.model_config import DEFAULT_CONFIG, group_key, group_path, groups, load_config
from accuracy.report import TITLE, entry, history_point, merge_history, render_group, render_index
from accuracy.utils import SCHEMA


def read_history(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    history = read_json(path)
    return (
        [item for item in history if isinstance(item, dict) and item.get("date")]
        if isinstance(history, list)
        else []
    )


def keep_reference(row: dict, prior: dict | None) -> dict | None:
    """The reference the next plan reuses: this run's new one when complete, else the one it judged with,
    else the one published before."""
    built = row.get("new_reference")
    if built and built.get("complete"):
        return built
    return row.get("reference") or (prior or {}).get("reference")


MAIN = "refs/heads/main"


def check_publishable(site_manifest: dict, source: dict) -> None:
    """Only main's non-PR runs reach the site: PR runs evaluate unmerged code. Both the run's own record (its
    report's trigger) and the publisher's source must say so, and name the same run."""
    trigger = site_manifest.get("trigger") or {}
    for origin, event, ref in (
        ("the run's report", trigger.get("event"), trigger.get("ref")),
        ("the source", source.get("event"), source.get("ref")),
    ):
        if not event or event.startswith("pull_request"):
            raise ConfigError(
                f"{origin} is from event {event!r}; PR runs and runs of unknown trigger are not published"
            )
        if ref != MAIN:
            raise ConfigError(f"{origin} is from ref {ref!r}; only {MAIN} is published")
    if str(site_manifest.get("run_id")) != str(source["run_id"]):
        raise ConfigError(f"the site is of run {site_manifest.get('run_id')!r}, not {source['run_id']!r}")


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
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source["run_id"]):
        raise ConfigError(f"invalid run id {source['run_id']!r}")
    site_manifest = read_json(site / "manifest.json")
    check_publishable(site_manifest, source)
    loaded = load_config(config)
    enabled = {
        group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]): g for g in groups(loaded)
    }
    run = {row["key"]: row for row in site_manifest["groups"]}
    if missing := sorted(key for key in run if key not in enabled):
        raise ConfigError(f"the run evaluated groups that are not configured: {', '.join(missing)}")
    previous = past.archive(section, source["run_id"], skip=("runs",))
    latest_path = section / "latest.json"
    prior = read_json(latest_path) if latest_path.is_file() else {}
    entries = dict(prior.get("groups", {})) if prior.get("schema") == SCHEMA else {}
    newer = {
        key
        for key, item in entries.items()
        if (commit := (item.get("source") or {}).get("commit")) and descends(commit, source["commit"])
    }
    repo = repo_url()
    for key, row in run.items():
        if key in newer:
            print(f"{key}: kept the result of newer commit {entries[key]['source']['commit'][:12]}")
            continue
        relative = group_path(*key.split("/"))
        row = {**row, "run_url": row.get("run_url") or source["run_url"], "source": source}
        row["reference"] = keep_reference(row, entries.get(key))
        history = read_history(section / relative / "history.json")
        remove_tree(section / relative, section)
        if (site / relative / "results.json").is_file():
            shutil.copytree(site / relative, section / relative)
            results = read_json(site / relative / "results.json")
            archive = section / "runs" / source["run_id"] / relative / "results.json"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(site / relative / "results.json", archive)
            history = merge_history(history, history_point(row))
            (section / relative / "index.html").write_text(render_group(results, row, history, repo))
        else:
            history = merge_history(history, history_point(row))
        write_json(section / relative / "history.json", history)
        entries[key] = row
    if newer:
        entries = {key: entries[key] for key in [*enabled, *entries] if key in entries}
    else:
        entries = {key: entries[key] for key in enabled if key in entries}
    for path in section.glob("models/*/targets/*/frameworks/*"):
        if path.is_dir() and group_key(path.parts[-5], path.parts[-3], path.parts[-1]) not in entries:
            remove_tree(path, section)
    latest = {"schema": SCHEMA, "updated_at": utc_now(), "groups": entries}
    write_json(latest_path, latest)
    (section / "index.html").write_text(render_index(list(entries.values()), loaded, repo))
    write_summary(section, "accuracy", TITLE, latest, source)
    if previous is not None:
        rerender_past(previous, config=config)
    past.prune(section)
    return latest


def rerender(section: Path, *, config: Path | str = DEFAULT_CONFIG, home: str = "../index.html") -> dict:
    """Re-render every group page and the index from the section's own results; no data changes.

    `home` is the dashboard home seen from the section's index.
    """
    latest_path = section / "latest.json"
    latest = read_json(latest_path)
    if latest.get("schema") != SCHEMA:
        raise ValueError(f"site-data/accuracy latest.json schema {latest.get('schema')!r} is not {SCHEMA}")
    repo = repo_url()
    for key, row in latest["groups"].items():
        directory = section / group_path(*key.split("/"))
        path = directory / "results.json"
        if not row.get("report") or not path.is_file():
            continue
        results = read_json(path)
        if group_key(results["model"]["id"], results["target"]["id"], results["framework"]["id"]) != key:
            raise ValueError(f"{key} holds results of another group")
        fresh = {**entry(row, results, row.get("run_url"), row.get("reference")), "source": row.get("source")}
        fresh["reference"] = keep_reference(fresh, row)
        directory.joinpath("index.html").write_text(
            render_group(results, fresh, read_history(directory / "history.json"), repo)
        )
        latest["groups"][key] = fresh
    write_json(latest_path, latest)
    (section / "index.html").write_text(
        render_index(list(latest["groups"].values()), load_config(config), repo, home=home)
    )
    summary = section / "section.json"
    write_summary(
        section, "accuracy", TITLE, latest, read_json(summary).get("last_run") if summary.is_file() else None
    )
    return latest


def rerender_past(snapshot: Path, *, config: Path | str = DEFAULT_CONFIG) -> bool:
    """Re-render one past state in place; one this code can no longer read keeps its pages."""
    try:
        rerender(snapshot, config=config, home=past.HOME)
    except (ConfigError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"warning: kept the pages of history/{snapshot.name}: {error}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m accuracy publish", description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="this run's report site")
    parser.add_argument("--section", type=Path, required=True, help="accuracy/ in a site-data checkout")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--commit", required=True, help="the main commit this run evaluated")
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
        prog="python3 -m accuracy rerender",
        description="Re-render site-data/accuracy pages from the results it holds, with this checkout's code.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("section", type=Path, help="accuracy/ in a site-data checkout; edited in place")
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
    for snapshot in past.snapshots(args.section):
        if rerender_past(snapshot, config=args.config):
            print(f"history/{snapshot.name}: re-rendered")
    return 0
