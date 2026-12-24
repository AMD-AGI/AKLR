# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What an AKLR checkout's schemas cover: every impl schema under aklr/plugins, read as the facts a problem is set by.

One record a schema file: its contract and name (the variant), its constant axes, its var axes, its operands (each
input and output with its shape in axes, its dtype, its layout and whether it is optional), its attrs and each
workload with whether it is measured (a workload with no speedup or time is a definition, a problem still open).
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
        layouts = {}  # operand -> its layout's kind, in the schema's layout variant (one a schema)
        for v in (s.get("layout_variants") or {}).get("by_name", {}).values():
            layouts |= {k: x.get("kind") for k, x in (v.get("layouts") or {}).items()}
        operands = [
            {
                "name": k,
                "io": io,
                "shape": list(v.get("shape") or []),
                "dtype": v.get("dtype"),
                "layout": layouts.get(k),
                "optional": v.get("present_when") is not None,  # there only where its condition holds
            }
            for io, key in (("in", "inputs"), ("out", "outputs"))
            for k, v in (s.get(key) or {}).items()
            if isinstance(v, dict)
        ]
        out.append(
            {
                "file": str(f.relative_to(root)),
                "contract": s["contract_id"],
                "name": s.get("name"),
                "const": {k: v.get("value") for k, v in axes.items() if v.get("type") == "const"},
                "var": [k for k, v in axes.items() if v.get("type") != "const"],
                "inputs": {o["name"]: o["dtype"] for o in operands if o["io"] == "in"},
                "operands": operands,
                "attrs": s.get("attrs", {}),
                "workloads": [
                    {"axes": w.get("axes", {}), "measured": "speedup" in w or "microseconds" in w}
                    for w in s.get("workloads", [])
                ],
            }
        )
    return out


def workload(record: dict, axes: dict):
    """A workload of `record`: the values of all its var axes in order, a lone var axis's value bare."""
    key = tuple(axes.get(a) for a in record["var"])
    return key[0] if len(key) == 1 else key


def measured(records: list[dict]) -> set:
    """The workloads the records measure, each as `workload` gives it."""
    return {workload(r, w["axes"]) for r in records for w in r["workloads"] if w["measured"]}
