# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A consumer's view of a run's problems: which could be handed on as they stand, checked against the rules of what
would take them, and which need a person first.

  reachable candidates         the run's reachable problems (lanes.py): the captured path reaches their op, and
                               no more: nothing here says AKLR serves them, or would
  submittable without manual   a candidate whose change is generated whole here (add_rows: a schema of the new rows
                               with its variant and kernel, in AKLR's canonical text, at the path its content names;
                               no file where one of its schemas defines the rows already), that every rule below
                               accepts, and whose schema fixes no fact the capture did not show

The rules are those of the work's next steps: AKLR's schema parser (the contract's canonical text), forge_task's
scored Points and the op's GPU count (Shepherd's check-campaign, schema_validation_errors), Shepherd's request and
target fields (read_status), and a kernel forge_task can start from. Of several schemas whose changes pass, the
target is the one measured nearest the new rows. A fact a candidate's schema fixes that the capture did not show is classed by what AKLR's
generated dispatch key does with a wrong value: `declined` (a tensor's dtype, an attr's values, a tensor's storage
test, a layout's detect facts: the call falls back and the rows would not serve) or `unchecked` (a wrong value could
change results), `unknown` where the field names nothing of the contract.

This checks a change and a target against the rules they would meet and submits nothing: Shepherd takes the
submittable ones on as campaigns of the same issue (automations/shepherd/scripts/problem_forge.py).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import tempfile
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
        self.campaign_io = sys.modules[self.manager.read_target_schema.__module__]

    def contract(self, schema_file: str):
        return self.registry.for_schema_json(json.loads((self.root / schema_file).read_text()))

    def change(self, schema_file: str, rows: list[dict]) -> dict:
        """What measuring `rows` ({axes, scalars}) takes of the schema: nothing where it defines them all already, else
        a draft, the schema of those rows alone in its canonical text at the path its content names (`draft` makes it
        again anywhere). The schema's own file is left as it is: rows added to it would rename it and drop its
        measurements."""
        text = (self.root / schema_file).read_text()
        defined = [w["axes"] for w in json.loads(text)["workloads"]]
        if all(r["axes"] in defined for r in rows):
            return {"from": schema_file, "to": schema_file, "rows": [], "draft": None, "text": text}
        rows = [{k: r[k] for k in ("axes", "scalars") if r.get(k)} for r in rows]
        path, text = self.campaign_io.draft_schema(schema_file, text, rows)
        draft = {"from": schema_file, "rows": rows}
        return {"from": schema_file, "to": path, "rows": rows, "draft": draft, "text": text}

    def start(self, change: dict) -> str | None:
        """Why forge_task has no kernel to start the change's target from, or None: it starts from the schema's own
        kernel in a language it writes, and writes a first one only for a plain gemm."""
        language = Path(change["to"]).parts[-3]
        if language not in self.progress.BACKENDS:
            return (
                f"forge_task starts from no {language} kernel and writes none; a first kernel of this contract in "
                f"{', '.join(self.progress.BACKENDS[:-1])} or {self.progress.BACKENDS[-1]}, by hand, opens it"
            )
        if json.loads(change["text"])["kernel"].get("sources"):
            return None
        from forge_task import schema, workspace

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / change["to"]  # forge_task reads the op from the path
            file.parent.mkdir(parents=True)
            file.write_text(change["text"])
            try:
                workspace.builtin_starting_kernel(schema.load(file), self.root)
            except (schema.SchemaError, workspace.StartingKernelError) as error:
                return f"forge_task: {str(error).splitlines()[0]}"
        return None

    def distance(self, schema_file: str, rows: list[dict]) -> tuple[float, float]:
        return distance(json.loads((self.root / schema_file).read_text()), rows)

    def check(self, change: dict, points: list[dict], slug: str) -> tuple[list[str], dict | None]:
        """Every rule's objections to the change and its target, and the target ({slug, schema, points, mode,
        backend, gpus, draft}) a request for its rows would name."""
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
            **({"draft": change["draft"]} if change["draft"] else {}),
        }
        if why := self.start(change):  # what the request's rules would say of its backend, and why
            return [*reasons, why], target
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


def distance(schema: dict, rows: list[dict]) -> tuple[float, float]:
    """How far the rows are from those the schema measures (each axis by its ratio, the nearest measured workload a
    row, summed), then its measured speedup, the higher first: a kernel starts nearest where it was tuned."""
    measured = [w for w in schema["workloads"] if "speedup" in w or "microseconds" in w]

    def apart(a: dict, b: dict) -> float:
        return sum(abs(math.log(max(a[k], 1) / max(b.get(k, 1), 1))) for k in a)

    if not measured:
        return math.inf, 0.0
    far = sum(min(apart(r["axes"], w["axes"]) for w in measured) for r in rows)
    return far, -math.exp(sum(math.log(w.get("speedup") or 1) for w in measured) / len(measured))


def slug_of(contract: str, schema: str, points: list[dict]) -> str:
    """A target's slug: its contract's op and a digest of the schema and Points it scores, so that the same work has
    the same slug in every run and issue."""
    op = re.sub(r"[^a-z0-9]+", "-", contract.split("@")[0].lower()).strip("-")[:40].strip("-")
    scored = json.dumps([schema, sorted(json.dumps(p, sort_keys=True) for p in points)])
    return f"{op}-{hashlib.sha1(scored.encode()).hexdigest()[:10]}"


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
    refused = []
    for f in schema_files:
        try:
            change = rules.change(f, rows)
        except (ValueError, KeyError, TypeError) as error:
            refused.append(f"{f}: its rows do not make a schema: {str(error).splitlines()[0]}")
            continue
        reasons, target = rules.check(change, points, slug_of(problem["contract"], change["to"], points))
        record["changes"].append(
            {
                "from": change["from"],
                "to": change["to"],
                "rows": change["rows"],
                "target": target,
                "rejected": reasons,
            }
        )
        refused += [f"{change['to']}: {r}" for r in reasons]
    passed = [c for c in record["changes"] if not c["rejected"]]
    if passed:  # the others are other kernels of the variant, not needed
        near = min(passed, key=lambda c: (rules.distance(c["from"], rows), c["from"]))
        record["target"] = near["target"]
    else:
        record["blocks"] += refused or ["no schema of its variant"]
    record["submittable_without_manual"] = not record["blocks"]
    return record


def hand_off_run(run: Path, aklr: Path, rules=None) -> dict:
    """problems/handoff.json of a run whose problems have lanes: its reachable candidates, each as a consumer would
    take it, and those submittable without a person's help."""
    plist = json.loads((run / "problems" / "problems.json").read_text())["problems"]
    placed = json.loads((run / "problems" / "lanes.json").read_text())
    candidates = [(i, p, x) for i, (p, x) in enumerate(zip(plist, placed), 1) if x["lane"] == "reachable"]
    rules = rules or (Rules(aklr) if candidates else None)
    records = [hand_off(p, x, i, rules) for i, p, x in candidates]
    out = {
        "schema": "set-problems-handoff/1",
        "boundary": (
            "checked against the rules their next steps would meet (AKLR's schema text, forge_task's scored Points and "
            "starting kernel, Shepherd's request and target rules) and submitted nowhere; reachable is not served"
        ),
        "reachable_candidates": records,
        "submittable_without_manual": [r["problem"] for r in records if r["submittable_without_manual"]],
    }
    (run / "problems" / "handoff.json").write_text(json.dumps(out, indent=1, default=str))
    return out
