# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Past states of a site-data section, kept under history/<run id>/ for the dashboard's history menu.

Publishing a run first copies the section as it stands, without its history and archives, into
history/<the run id of its section.json>/; the section's renderer then re-renders that copy with the
current code, so every past state reads like the latest one. Only the newest KEEP copies are kept.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

HISTORY = "history"
# Past states kept per section, newest first.
KEEP = 30
# The dashboard home, seen from a page at the root of history/<key>/.
HOME = "../../../index.html"
KEY = re.compile(r"[A-Za-z0-9_-]+")


def run_key(section: Path) -> str | None:
    """The run id that section.json names as the section's last run, if any."""
    path = section / "section.json"
    if not path.is_file():
        return None
    key = str((json.loads(path.read_text()).get("last_run") or {}).get("run_id") or "")
    return key if KEY.fullmatch(key) else None


def archive(section: Path, run_id: str, *, skip: tuple[str, ...] = ()) -> Path | None:
    """Copy the section's current state into history/<its run id>/ before run_id replaces it.

    Nothing is copied when the section holds no published run, or when run_id is that run again.
    Returns the copy, which still needs re-rendering for its new place.
    """
    key = run_key(section)
    if key is None or key == run_id:
        return None
    target = section / HISTORY / key
    shutil.rmtree(target, ignore_errors=True)
    top = {HISTORY, *skip}
    shutil.copytree(
        section, target, ignore=lambda folder, names: top & set(names) if Path(folder) == section else ()
    )
    return target


def snapshots(section: Path) -> list[Path]:
    """The section's past states, newest first."""
    root = section / HISTORY
    if not root.is_dir():
        return []
    found = [path for path in root.iterdir() if path.is_dir() and KEY.fullmatch(path.name)]

    def updated(path: Path) -> str:
        summary = path / "section.json"
        return str(json.loads(summary.read_text()).get("updated_at") or "") if summary.is_file() else ""

    return sorted(found, key=lambda path: (updated(path), path.name), reverse=True)


def prune(section: Path, keep: int | None = None) -> None:
    """Remove all but the newest `keep` (KEEP by default) past states."""
    for path in snapshots(section)[KEEP if keep is None else keep :]:
        shutil.rmtree(path)
