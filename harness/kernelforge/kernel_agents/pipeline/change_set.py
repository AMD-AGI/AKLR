# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Change-set primitives: an atomic multi-file edit expressed as a ``Lever``
whose ``patch_bundle`` lists one ``FilePatch`` per file.

Used by the Codex patch-only backend (``orchestrator/patch_only.py``) to parse
and validate the bundle the model returns before it is applied.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class FilePatch:
    """One file's change inside an atomic change-set. Exactly one of
    ``unified_diff`` (a ``git apply``-able patch) or ``new_content`` (full-file
    replacement) must be set. ``path`` is repo-relative."""

    path: str
    unified_diff: str = ""
    new_content: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> FilePatch:
        return cls(
            path=d["path"],
            unified_diff=d.get("unified_diff", ""),
            new_content=d.get("new_content"),
        )


@dataclass
class Lever:
    """A named optimization. A non-empty ``patch_bundle`` makes it a
    **change-set**: a coordinated multi-file edit applied all-or-nothing."""

    name: str
    serve_args: list[str] = field(default_factory=list)
    env: dict = field(default_factory=dict)
    prepare: str = ""
    kind: str = "config"
    patch_bundle: list[FilePatch] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> Lever:
        bundle = [FilePatch.from_dict(p) for p in d.get("patch_bundle", [])]
        return cls(
            name=d["name"],
            serve_args=list(d.get("serve_args", [])),
            env=dict(d.get("env", {})),
            prepare=d.get("prepare", ""),
            kind=d.get("kind", "change_set" if bundle else "config"),
            patch_bundle=bundle,
        )


def validate_change_set(lever: Lever) -> list[str]:
    """Return a list of problems that make the bundle un-appliable (empty ⇒ valid).

    Every patch must name a path and set EXACTLY one of ``unified_diff`` /
    ``new_content``, and no path may appear twice."""
    problems: list[str] = []
    seen: set[str] = set()
    for i, p in enumerate(lever.patch_bundle):
        if not p.path:
            problems.append(f"patch[{i}] has an empty path")
        has_diff = bool(p.unified_diff)
        has_content = p.new_content is not None
        if has_diff == has_content:
            problems.append(
                f"patch[{i}] ({p.path or '?'}) must set exactly one of "
                "unified_diff / new_content"
            )
        if p.path in seen:
            problems.append(f"path {p.path} appears more than once in the bundle")
        seen.add(p.path)
    return problems


def parse_patch_bundle(text: str) -> list[FilePatch]:
    """Extract the ``patch_bundle`` from a model answer (the last valid
    ```json block wins, so trailing corrections supersede). Returns [] if no
    parsable bundle."""
    patches: list[FilePatch] = []
    for m in _JSON_BLOCK.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except (ValueError, TypeError):
            continue
        bundle = obj.get("patch_bundle")
        if isinstance(bundle, list):
            parsed = []
            for p in bundle:
                if isinstance(p, dict) and p.get("path"):
                    parsed.append(FilePatch.from_dict(p))
            patches = parsed
    return patches
