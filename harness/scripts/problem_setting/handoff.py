# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A consumer's view of a run's problems: which could be handed on as they stand, checked against the rules of what
would take them, and which need a person first.

  reachable candidates         the run's dispatchable problems (lanes.py): the captured path reaches their op, and
                               no more: nothing here says AKLR serves them, or would
  submittable without manual   a candidate whose change is generated whole here (add_rows: its schema with the new
                               rows, in AKLR's canonical text, at the path its new content names), that every rule
                               below accepts, and whose schema fixes no fact the capture did not show

The rules are those of the work's next steps: AKLR's schema parser (the contract's canonical text), forge_task's
scored Points and the op's GPU count (Shepherd's check-campaign, schema_validation_errors), Shepherd's request and
target fields (read_status). A fact a candidate's schema fixes that the capture did not show is classed by what AKLR's
generated dispatch key does with a wrong value: `declined` (a tensor's dtype, an attr's values, a tensor's storage
test, a layout's detect facts: the call falls back and the rows would not serve) or `unchecked` (a wrong value could
change results), `unknown` where the field names nothing of the contract.

No intake takes a problem on its own: an optimization is a request a member writes for Shepherd, after the schema
change lands. This checks a change and a target against the rules they would meet and submits nothing.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SHEPHERD = Path(__file__).resolve().parents[2] / "automations" / "shepherd" / "scripts"


def tensor_of(role: str, tensors: list[str]) -> str | None:
    """The contract's tensor a problem's operand role names: the same name, else the one tensor it prefixes."""
    if role in tensors:
        return role
    found = [t for t in tensors if t.startswith(f"{role}_")]
    return found[0] if len(found) == 1 else None


def classify(field: str, value, contract) -> dict:
    """What AKLR's dispatch key does with a wrong value of `field` (kind:role) for this contract."""
    kind, _, role = field.partition(":")
    tensors = list(contract.tensors())
    if kind == "attr":
        if role in contract.attrs:
            return {"check": "declined", "how": "its values are in the dispatch key"}
        return {"check": "unknown", "how": f"{role} is no attr of {contract.contract_id}"}
    tensor = tensor_of(role, tensors)
    if tensor is None:
        return {"check": "unknown", "how": f"{role} names no one tensor of {contract.contract_id}"}
    if kind == "dtype":
        return {"check": "declined", "how": f"{tensor}'s dtype is in the dispatch key"}
    if kind == "layout":
        if value == "plain":
            return {"check": "declined", "how": f"{tensor}'s storage test (its strides)"}
        facts = [
            f"{f.name} == {f.expected_value}"
            for v in contract.layout_variants.by_name.values()
            for f in v.detect_facts
            if f.name.split(".")[0] == tensor
        ]
        if facts:
            return {"check": "declined", "how": f"the layout's detect facts: {', '.join(sorted(set(facts)))}"}
        return {"check": "unchecked", "how": f"no detect fact tells {tensor}'s {value} layout apart"}
    return {"check": "unknown", "how": f"{kind} is no kind of fact the key reads"}


class Rules:
    """AKLR's contracts and Shepherd's rules, from the checkout at `aklr`."""

    def __init__(self, aklr: Path):
        self.root = aklr
        for p in (str(aklr), str(aklr / "harness" / "scripts")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from aklr.core.contract.registry import ContractRegistry

        self.registry = ContractRegistry.default()
        spec = importlib.util.spec_from_file_location(
            "shepherd_manager", SHEPHERD / "campaign" / "manager.py"
        )
        self.manager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.manager)
        self.progress = self.manager.progress

    def contract(self, schema_file: str):
        return self.registry.for_schema_json(json.loads((self.root / schema_file).read_text()))

    def change(self, schema_file: str, rows: list[dict]) -> dict:
        """The schema with `rows` ({axes, scalars}) added as definitions, in its canonical text, and its path."""
        parsed = json.loads((self.root / schema_file).read_text())
        contract = self.registry.for_schema_json(parsed)
        first = contract.point_from_json(parsed, parsed["workloads"][0]["axes"])
        base = contract.narrow(first, workloads=parsed["workloads"], kernel=parsed["kernel"])
        new = [
            base.workload_for(contract.point_from_json(parsed, r["axes"]), r["scalars"]).model_dump(
                mode="json"
            )
            for r in rows
        ]
        schema = contract.narrow(first, workloads=parsed["workloads"] + new, kernel=parsed["kernel"])
        directory = Path(schema_file).parents[3]  # <op>/impls/<language>/<name>/<uuid>.json
        return {
            "from": schema_file,
            "to": str(directory / schema.relative_path()),
            "rows": new,
            "text": schema.schema_text(),
        }

    def check(self, change: dict, points: list[dict], slug: str) -> tuple[list[str], dict | None]:
        """Every rule's objections to the change and its target, and the target ({slug, schema, points, mode,
        backend, gpus}) a request for its rows would name."""
        reasons, ranks = self.manager.schema_validation_errors(
            self.root, change["to"], change["text"].encode(), points
        )
        language = Path(change["to"]).parts[-3]
        parsed = json.loads(change["text"])
        target = {
            "slug": slug,
            "schema": change["to"],
            "points": points,
            "mode": "reoptimize" if parsed["kernel"].get("sources") else "new",
            "backend": language,
            **({"gpus": ranks} if ranks else {}),
        }
        request = {
            "issue": 1,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "goal": "measure the problem's rows",
            "targets": [target],
        }
        try:
            self.progress.read_status(request, datetime.now(timezone.utc))
        except (ValueError, TypeError, KeyError) as error:
            reasons.append(f"Shepherd's request rules: {error}")
        return reasons, target


def hand_off(problem: dict, placed: dict, index: int, rules) -> dict:
    """One reachable candidate as a consumer would take it."""
    record = {
        "problem": index,
        "status": problem["status"],
        "contract": problem["contract"],
        "kernels": [k["kernel"] for k in problem.get("kernels") or []],
        "sites": problem.get("sites") or [],
        "facts_locked": {
            k: v
            for k, v in (problem.get("facts") or {}).items()
            if k.startswith(("dtype:", "layout:", "attr:"))
        },
        "to_confirm": {},
        "blocks": [],
    }
    if problem["status"] != "add_rows":
        record["blocks"].append("a new variant is a schema written by hand")
        return record | {"submittable_without_manual": False}
    schema_files = problem.get("schema_files") or []
    contract = rules.contract(schema_files[0])
    record["to_confirm"] = {
        k: {"schema_fixes": v, **classify(k, v, contract)}
        for k, v in sorted((problem.get("unverified") or {}).items())
    }
    if record["to_confirm"]:
        record["blocks"].append(
            f"{len(record['to_confirm'])} facts its schema fixes the capture did not show"
        )
    rows = placed.get("rows") or []
    points = [r["axes"] for r in rows]
    record["changes"] = []
    for i, f in enumerate(schema_files):
        try:
            change = rules.change(f, rows)
        except (ValueError, KeyError, TypeError) as error:
            record["blocks"].append(f"{f}: its rows do not make a schema: {str(error).splitlines()[0]}")
            continue
        slug = (
            re.sub(r"[^a-z0-9]+", "-", f"p{index}-{i}-{Path(f).parts[-2]}".lower()).strip("-")[:60].strip("-")
        )
        reasons, target = rules.check(change, points, slug)
        record["changes"].append(
            {
                "from": change["from"],
                "to": change["to"],
                "rows": change["rows"],
                "target": target,
                "rejected": reasons,
            }
        )
        record["blocks"] += [f"{change['to']}: {r}" for r in reasons]
    record["submittable_without_manual"] = not record["blocks"]
    return record


def hand_off_run(run: Path, aklr: Path, rules=None) -> dict:
    """problems/handoff.json of a run whose problems have lanes: its reachable candidates, each as a consumer would
    take it, and those submittable without a person's help."""
    plist = json.loads((run / "problems" / "problems.json").read_text())["problems"]
    placed = json.loads((run / "problems" / "lanes.json").read_text())
    candidates = [(i, p, x) for i, (p, x) in enumerate(zip(plist, placed), 1) if x["lane"] == "dispatchable"]
    rules = rules or (Rules(aklr) if candidates else None)
    records = [hand_off(p, x, i, rules) for i, p, x in candidates]
    out = {
        "schema": "set-problems-handoff/1",
        "boundary": (
            "no intake takes a problem on its own: these are checked against the rules their next steps would meet "
            "(AKLR's schema text, forge_task's scored Points, Shepherd's request and target rules) and submitted nowhere; "
            "reachable is not served"
        ),
        "reachable_candidates": records,
        "submittable_without_manual": [r["problem"] for r in records if r["submittable_without_manual"]],
    }
    (run / "problems" / "handoff.json").write_text(json.dumps(out, indent=1, default=str))
    return out
