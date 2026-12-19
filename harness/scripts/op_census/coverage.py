# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What an AKLR checkout's schemas cover: every impl schema under aklr/plugins, read as the facts a problem is set by.

One record a schema file: its contract and name (the variant), its constant axes, its var axes, each input's dtype,
its attrs and each workload with whether it is measured (a workload with no speedup or time is a definition, a
problem still open).
"""

from __future__ import annotations

import json
from pathlib import Path


def schemas(root: Path) -> list[dict]:
    out = []
    for f in sorted((root / "aklr" / "plugins").rglob("impls/**/*.json")):
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if "contract_id" not in s:
            continue
        axes = s.get("axes", {})
        out.append(
            {
                "file": str(f.relative_to(root)),
                "contract": s["contract_id"],
                "name": s.get("name"),
                "const": {k: v.get("value") for k, v in axes.items() if v.get("type") == "const"},
                "var": [k for k, v in axes.items() if v.get("type") != "const"],
                "inputs": {
                    k: v.get("dtype") for k, v in (s.get("inputs") or {}).items() if isinstance(v, dict)
                },
                "attrs": s.get("attrs", {}),
                "workloads": [
                    {"axes": w.get("axes", {}), "measured": "speedup" in w or "microseconds" in w}
                    for w in s.get("workloads", [])
                ],
            }
        )
    return out


def measured(records: list[dict]) -> set:
    """The values of the first var axis the records' workloads measure."""
    out = set()
    for r in records:
        var = r["var"][0] if r["var"] else None
        out |= {w["axes"].get(var) for w in r["workloads"] if w["measured"]}
    return out - {None}
