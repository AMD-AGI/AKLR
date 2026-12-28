# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Edit a section of the site-data checkout: merge a run's model/target/framework groups into it, re-render its
group pages, remove a group's pages, order commits, and write the section's entry for the dashboard home page."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from utils import history
from utils.files import read_json, utc_now, write_json
from utils.gh import ConfigError, repo_url
from utils.identity import REPO_ROOT

GroupPath = Callable[[str, str, str], Path]


def remove_tree(path: Path, root: Path) -> None:
    """Remove a group's directory and the parents it leaves empty, up to the section root."""
    shutil.rmtree(path, ignore_errors=True)
    for parent in path.parents:
        if parent == root or not parent.is_relative_to(root):
            break
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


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


def machine_summaries(rows: Iterable[dict]) -> dict[str, dict]:
    """Each target's part of a section, for the dashboard's machine switch: its rows' status counts, when its
    results last changed and the newest run that wrote one."""
    machines: dict[str, dict] = {}
    for row in rows:
        entry = machines.setdefault(
            row["target"]["id"], {"updated_at": None, "last_run": None, "targets": 0, "status_counts": {}}
        )
        # a row kept over an incomplete attempt counts as that attempt
        attempt = row.get("last_attempt")
        status = (attempt or row)["status"]
        entry["targets"] += 1
        entry["status_counts"][status] = entry["status_counts"].get(status, 0) + 1
        at = (attempt or {}).get("at") or row.get("measured_at")
        if at and (entry["updated_at"] is None or str(at) > entry["updated_at"]):
            entry["updated_at"] = str(at)
        run = attempt or row.get("source")
        if isinstance(run, dict) and str(run.get("run_id", "")).isdigit():
            last = entry["last_run"]
            if last is None or int(run["run_id"]) > int(last["run_id"]):
                entry["last_run"] = {key: run.get(key) for key in ("run_id", "run_url", "commit")}
    return machines


def write_summary(section: Path, section_id: str, title: dict, latest: dict, last_run: dict | None) -> None:
    """The section's entry for the dashboard home page: its groups' status counts and last run, in all and on
    each machine."""
    counts: dict[str, int] = {}
    for row in latest["groups"].values():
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
            "targets": len(latest["groups"]),
            "status_counts": counts,
            "machines": machine_summaries(latest["groups"].values()),
        },
    )


def group_key(model: str, target: str, framework: str) -> str:
    return f"{model}/{target}/{framework}"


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


def merge_groups(
    site: Path,
    section: Path,
    source: dict,
    configured: list[str],
    *,
    group_path: GroupPath,
    keeps: Callable[[dict | None, dict], bool],
    descends: Callable[[str, str], bool],
    schema: int,
) -> tuple[dict, Path | None]:
    """Replace the run's groups in a section, keep the others, drop groups no longer configured, and write its
    latest.json; `configured` lists the configured group keys in page order. Returns the new latest.json and the
    section's previous state, copied to history/ (history.archive) for the caller to re-render.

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


def rerender_groups(
    section: Path,
    *,
    group_path: GroupPath,
    entry: Callable[[dict, dict, str | None], dict],
    render_group: Callable[[dict, dict, str], str],
    schema: int,
) -> dict:
    """Re-render every group page of a section from its own results with `entry` and `render_group`, and write
    the refreshed rows to its latest.json; no data changes."""
    latest_path = section / "latest.json"
    latest = read_json(latest_path)
    if latest.get("schema") != schema:
        raise ValueError(f"{latest_path} schema {latest.get('schema')!r} is not {schema}")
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
