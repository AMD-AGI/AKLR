# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A consumer's view of a run's reachable candidates, CPU only: a candidate is submittable without a person only
where its change is whole, every next step's rule takes it and its schema fixes nothing the capture did not show;
what a wrong unshown fact would do is read from the contract's dispatch key."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "harness" / "scripts"))

from problem_setting import handoff


def fake_contract():
    """A contract with tensors x_in, w and out, an attr flag, and w's layout told apart by a detect fact."""
    fact = SimpleNamespace(name="w.is_packed", expected_value=True)
    variants = {"plain": SimpleNamespace(detect_facts=[]), "packed": SimpleNamespace(detect_facts=[fact])}
    return SimpleNamespace(
        contract_id="toy@1",
        tensors=lambda: ["x_in", "w", "out", "scale"],
        attrs={"flag": None},
        layout_variants=SimpleNamespace(by_name=variants),
    )


@pytest.mark.parametrize(
    "field, value, check",
    [
        ("dtype:x", "bfloat16", "declined"),  # an operand role naming one tensor by prefix
        ("layout:out", "plain", "declined"),  # its storage test
        ("layout:w", "packed", "declined"),  # its detect fact
        ("layout:scale", "packed", "unchecked"),  # no fact tells it apart: a wrong value could change results
        ("attr:flag", True, "declined"),
        ("attr:bias", False, "unknown"),  # no attr of the contract
        ("dtype:y", "float32", "unknown"),  # no tensor of the contract
    ],
)
def test_a_wrong_unshown_fact_is_classed_by_what_the_dispatch_key_does_with_it(field, value, check):
    assert handoff.classify(field, value, fake_contract())["check"] == check


class FakeRules:
    def __init__(self, reasons=(), far=None):
        self.reasons, self.far = list(reasons), far or {}

    def contract(self, schema_file):
        return fake_contract()

    def change(self, schema_file, rows):
        return {
            "from": schema_file,
            "to": schema_file.replace("a.json", "b.json"),
            "rows": rows,
            "text": "{}",
        }

    def distance(self, schema_file, rows):
        return self.far.get(schema_file, 0), 0

    def check(self, change, points, slug):
        return list(self.reasons), {"slug": slug, "schema": change["to"], "points": points}


def candidate(status="add_rows", unverified=None):
    problem = {
        "status": status,
        "contract": "toy@1",
        "schema_files": ["aklr/plugins/fw/toy/impls/triton/toy_v/a.json"],
        "facts": {"dtype:x": "bfloat16", "m": 4},
        "unverified": unverified or {},
    }
    return problem, {"lane": "reachable", "rows": [{"axes": {"m": 64}, "scalars": {}}]}


@pytest.mark.parametrize(
    "status, unverified, reasons, submittable",
    [
        ("add_rows", {}, (), True),
        ("add_rows", {"layout:w": "packed"}, (), False),  # reachable, its schema fixes an unshown fact
        ("add_rows", {}, ("backend hip is no target backend",), False),  # a next step's rule refuses it
        ("new_variant", {}, (), False),  # a schema written by hand
    ],
)
def test_reachable_is_submittable_only_whole_accepted_and_fully_shown(
    status, unverified, reasons, submittable
):
    p, x = candidate(status, unverified)
    record = handoff.hand_off(p, x, 1, FakeRules(reasons))
    assert record["submittable_without_manual"] is submittable
    assert record["facts_locked"] == {"dtype:x": "bfloat16"}
    if unverified:
        assert record["to_confirm"]["layout:w"]["check"] == "declined"


def test_a_run_s_handoff_keeps_candidates_and_submittables_apart(tmp_path):
    (tmp_path / "problems").mkdir()
    shown, unshown = candidate(), candidate(unverified={"layout:scale": "packed"})
    other = ({"status": "manual"}, {"lane": "by_hand"})
    (tmp_path / "problems/problems.json").write_text(
        json.dumps({"problems": [shown[0], unshown[0], other[0]]})
    )
    (tmp_path / "problems/lanes.json").write_text(json.dumps([shown[1], unshown[1], other[1]]))
    out = handoff.hand_off_run(tmp_path, tmp_path, FakeRules())
    assert [r["problem"] for r in out["reachable_candidates"]] == [1, 2]
    assert out["submittable_without_manual"] == [1]
    assert out["reachable_candidates"][1]["to_confirm"]["layout:scale"]["check"] == "unchecked"
    assert "reachable is not served" in out["boundary"]


def test_of_several_kernels_the_target_starts_from_the_one_measured_nearest_the_rows():
    p, x = candidate()
    p["schema_files"] = [f"aklr/plugins/fw/toy/impls/triton/toy_v{i}/a.json" for i in range(3)]
    far = dict(zip(p["schema_files"], (3.0, 0.5, 2.0)))
    record = handoff.hand_off(p, x, 1, FakeRules(far=far))
    assert record["target"]["schema"] == "aklr/plugins/fw/toy/impls/triton/toy_v1/b.json"
    again = handoff.hand_off(p, x, 9, FakeRules(far=far))  # the same work, whatever its number in a run
    assert record["target"]["slug"] == again["target"]["slug"] and record["target"]["slug"].startswith("toy-")

    def schema(m, **measured):
        return {"workloads": [{"axes": {"m": m}, **measured}]}

    rows = [{"axes": {"m": 64}}]
    near, faster, slow = (schema(32, speedup=1.1), schema(8, speedup=2.0), schema(8, speedup=1.5))
    undone = schema(64)  # a definition is no measurement
    assert sorted([undone, slow, faster, near], key=lambda s: handoff.distance(s, rows)) == [
        near,
        faster,
        slow,
        undone,
    ]


def test_rows_drafted_from_a_real_schema_meet_aklr_s_and_shepherd_s_rules():
    """On this checkout: the schema of a new row alone, drafted from a gemm's, is in its contract's canonical text at
    its content's path, the gemm's own file untouched, and its target meets Shepherd's rules; rows the gemm defines
    need no draft; a row outside the domain makes no schema."""
    files = subprocess.run(
        ["git", "grep", "-l", '"contract_id": "gemm@1.0"', "--", "aklr/plugins/*/impls/flydsl/*.json"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout.split()
    rules = handoff.Rules(REPO)
    f = files[0]
    change = rules.change(f, [{"axes": {"m": 12345}, "scalars": {}}])
    assert change["to"] != f and [r["axes"] for r in change["rows"]] == [{"m": 12345}]
    rules.registry.parse_schema(change["text"].encode(), change["to"])  # raises where it is not canonical
    reasons, target = rules.check(change, [{"m": 12345}], "p1-gemm")
    assert reasons == [] and target["backend"] == "flydsl" and target["gpus"] == 1
    assert target["draft"] == {"from": f, "rows": [{"axes": {"m": 12345}}]}
    assert [w["axes"] for w in json.loads(change["text"])["workloads"]] == [{"m": 12345}]
    defined = json.loads((REPO / f).read_text())["workloads"][0]["axes"]
    same = rules.change(f, [{"axes": defined, "scalars": {}}])
    assert (same["to"], same["draft"]) == (f, None)
    with pytest.raises(ValueError):
        rules.change(f, [{"axes": {"m": 0}, "scalars": {}}])


@pytest.mark.parametrize(
    "language, sources, op_type, why",
    [
        ("triton", ["kernel.py"], "topk", None),
        ("hip", ["kernel.hip"], "topk", "starts from no hip kernel"),  # its schema's own kernel does not help
        ("triton", [], "topk", "only a plain gemm has a built-in starting kernel"),
    ],
)
def test_a_target_needs_a_kernel_forge_task_can_start_from(language, sources, op_type, why):
    kernel = {"language": language, "sources": [{"path": s, "content": ""} for s in sources]}
    text = json.dumps(
        {"name": "toy", "op_type": op_type, "contract_id": "toy@1", "kernel": kernel}
        | {"axes": {}, "inputs": {}, "outputs": {}, "workloads": [{"axes": {"m": 4}}]}
    )
    rules = handoff.Rules(REPO)
    found = rules.start({"to": f"aklr/plugins/x/impls/{language}/toy/a.json", "text": text})
    assert found is None if why is None else why in found
