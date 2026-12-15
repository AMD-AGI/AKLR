# SPDX-License-Identifier: MIT
"""Edit a section of the site-data checkout: remove a group's pages, order commits, and write the section's
entry for the dashboard home page."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from utils.files import write_json
from utils.identity import REPO_ROOT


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


def write_summary(section: Path, section_id: str, title: dict, latest: dict, last_run: dict | None) -> None:
    """The section's entry for the dashboard home page: its groups' status counts and last run."""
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
        },
    )
