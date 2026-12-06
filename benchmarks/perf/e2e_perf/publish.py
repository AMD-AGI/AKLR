# SPDX-License-Identifier: MIT
"""Merge one run's report site into site-data's e2e/ section; groups the run skipped keep their results,
and so do groups whose attempt did not complete while they hold measured results, beside a note of it.

`rerender` rebuilds that section's pages from the results it already holds, with this checkout's code.
Both rebuild the history.json of the groups they render from the runs archived under runs/.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from perf_utils.gh import ConfigError, repo_url
from perf_utils.git_history import landed

from e2e_perf import history
from e2e_perf.model_config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    group_key,
    group_path,
    groups,
    load_config,
)
from e2e_perf.report import TITLE, entry, render_group, render_index
from e2e_perf.utils import SCHEMA, pair, read_json, utc_now, write_json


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


def git_changes(repo: str) -> history.Changes:
    """The commits landed on main between two measured commits, from this checkout's history."""
    return lambda base, head: landed(base, head, REPO_ROOT, repo)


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


def archive(site: Path, section: Path, key: str, row: dict, source: dict) -> None:
    """Keep this run's results of a group under runs/<run id>/, where the group's history reads them.

    An attempt that saved no results is kept as attempt.json. A retry of a run keeps the same run id,
    so an incomplete retry does not replace complete results archived by an earlier attempt of it.
    """
    relative = group_path(*key.split("/"))
    folder = section / "runs" / source["run_id"] / relative
    archived = folder / "results.json"
    if (site / relative / "results.json").is_file():
        if archived.is_file() and not row.get("complete") and pair(read_json(archived))["complete"]:
            print(f"{key}: kept the complete results archived by this run")
            return
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(site / relative / "results.json", archived)
        (folder / "attempt.json").unlink(missing_ok=True)
    elif not archived.is_file():
        write_json(
            folder / "attempt.json",
            {
                "schema": 1,
                "run_id": source["run_id"],
                "run_url": row.get("run_url") or source["run_url"],
                "at": utc_now(),
                "commit": source["commit"],
                "status": row["status"],
                "error": row.get("error"),
                "expected": row.get("expected"),
            },
        )


def render_history(
    section: Path, key: str, row: dict, model: dict, repo: str, changes: history.Changes, prior: dict | None
) -> dict:
    """Rebuild the group's history, render its page with it, and note the change against the last run."""
    path = section / group_path(*key.split("/")) / "results.json"
    if not row.get("report") or not path.is_file():
        return {**row, "vs_last": None}
    found = history.update(section, key, model, repo, changes, prior)
    run = history.find(found, row.get("run_id"))
    row = {**row, "vs_last": run["delta"] if run else None}
    (path.parent / "index.html").write_text(render_group(read_json(path), row, repo, found))
    return row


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


def write_summary(section: Path, latest: dict, last_run: dict | None) -> None:
    """The section's entry for the dashboard home page: its groups' status counts and last run."""
    rows = list(latest["groups"].values())
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    write_json(
        section / "section.json",
        {
            "schema": 1,
            "id": "e2e",
            "title": dict(TITLE),
            "path": "index.html",
            "updated_at": latest["updated_at"],
            "last_run": last_run,
            "targets": len(rows),
            "status_counts": counts,
        },
    )


def merge(
    site: Path,
    section: Path,
    source: dict,
    *,
    config: Path | str = DEFAULT_CONFIG,
    descends: Callable[[str, str], bool] = git_descends,
    changes: history.Changes | None = None,
) -> dict:
    """Replace the run's groups, keep the others, drop groups no longer configured, and rebuild the index.

    A group published from a newer main commit is kept: re-running an older commit must not replace it.
    Only a completed attempt replaces a group's measured results: an incomplete one keeps them, noting
    itself in `last_attempt`, and their run key still differs from the plan's, so the next scheduled run
    retries the group. An incomplete attempt still replaces a group that holds no matched pair, and is
    archived either way, so the group's history shows it.
    Groups are dropped only when no published group is newer than this run, so an older config cannot
    remove groups added since.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source["run_id"]):
        raise ConfigError(f"invalid run id {source['run_id']!r}")
    loaded = load_config(config)
    repo = repo_url()
    changes = changes or git_changes(repo)
    enabled = {
        group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]): g for g in groups(loaded)
    }
    run = {row["key"]: row for row in read_json(site / "manifest.json")["groups"]}
    if missing := sorted(key for key in run if key not in enabled):
        raise ConfigError(f"the run measured groups that are not configured: {', '.join(missing)}")
    latest_path = section / "latest.json"
    prior = read_json(latest_path) if latest_path.is_file() else {}
    entries = dict(prior.get("groups", {})) if prior.get("schema") == SCHEMA else {}
    newer = {
        key
        for key, entry in entries.items()
        if (commit := (entry.get("source") or {}).get("commit")) and descends(commit, source["commit"])
    }
    prior_histories = {key: history.read(section, key) for key in run}
    for key, row in run.items():
        if key in newer:
            print(f"{key}: kept the result of newer commit {entries[key]['source']['commit'][:12]}")
            continue
        archive(site, section, key, row, source)
        relative = group_path(*key.split("/"))
        prior_row = entries.get(key)
        if not row.get("complete") and usable(prior_row) and (section / relative / "results.json").is_file():
            entries[key] = {**prior_row, "last_attempt": attempt(row, source)}
            print(f"{key}: {row['status']}; kept the results of run {prior_row['source']['run_id']}")
        else:
            remove_tree(section / relative, section)
            if (site / relative).is_dir():
                shutil.copytree(site / relative, section / relative)
            entries[key] = {**row, "run_url": row.get("run_url") or source["run_url"], "source": source}
        model = loaded["models"][key.split("/")[0]]
        entries[key] = render_history(section, key, entries[key], model, repo, changes, prior_histories[key])
    if newer:
        entries = {key: entries[key] for key in [*enabled, *entries] if key in entries}
    else:
        entries = {key: entries[key] for key in enabled if key in entries}
    for path in section.glob("models/*/targets/*/frameworks/*"):
        if path.is_dir() and group_key(path.parts[-5], path.parts[-3], path.parts[-1]) not in entries:
            remove_tree(path, section)
    latest = {"schema": SCHEMA, "updated_at": utc_now(), "groups": entries}
    write_json(latest_path, latest)
    rows = list(entries.values())
    workloads = index_workloads(section, rows, loaded["workloads"])
    (section / "index.html").write_text(render_index(rows, repo, workloads))
    write_summary(section, latest, source)
    return latest


def rerender(
    section: Path, *, config: Path | str = DEFAULT_CONFIG, changes: history.Changes | None = None
) -> dict:
    """Re-render every group page, its history and the index from the section's own results and archive."""
    latest_path = section / "latest.json"
    latest = read_json(latest_path)
    if latest.get("schema") != SCHEMA:
        raise ValueError(f"site-data/e2e latest.json schema {latest.get('schema')!r} is not {SCHEMA}")
    loaded = load_config(config)
    repo = repo_url()
    changes = changes or git_changes(repo)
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
        model = loaded["models"].get(key.split("/")[0]) or results["model"]
        latest["groups"][key] = render_history(section, key, fresh, model, repo, changes, None)
    write_json(latest_path, latest)
    rows = list(latest["groups"].values())
    workloads = index_workloads(section, rows, loaded["workloads"])
    (section / "index.html").write_text(render_index(rows, repo, workloads))
    summary = section / "section.json"
    write_summary(section, latest, read_json(summary).get("last_run") if summary.is_file() else None)
    return latest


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
    return 0
