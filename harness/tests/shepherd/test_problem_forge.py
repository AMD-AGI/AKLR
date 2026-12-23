"""From a run's problems to the campaigns of the same issue, CPU only: what is dispatched, what stays a draft and why,
and how far the issue is told each got."""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

import problem_forge
from campaign import progress
from github.run_on_safe import CAMPAIGN_TITLE_PATTERN as TITLES

ASK = problem_forge.ASK
OP = "aklr/plugins/fw/toy/impls/triton/toy_v"
NOW = datetime(2026, 12, 22, 12, tzinfo=timezone.utc)
RECORD = {"issue": 7, "source_sha256": "s", "plan": {}, "forge": {"asked": True, "why": None}}
SOURCE = {"id": 50, "attempt": 1, "head_sha": "b" * 40}


@pytest.mark.parametrize(
    "body, asked",
    [
        (f"Set problems for Toy-1.\n\n{ASK}\n", True),
        ("text\r\n  - kernelforge：启动  \r\nmore", True),
        ("Set problems for Toy-1.", False),  # nothing said
        ("Set problems and optimize what you find with KernelForge.", False),  # a wish in prose
        ("Could KernelForge: start be used here?", False),  # not a line of its own
        ("KernelForge: maybe later", False),
        ("KernelForge:", False),
        ("- [ ] KernelForge: start", False),  # a box no one ticked
        (f"{ASK}\nKernelForge: stop", False),  # two answers
        (f"{ASK}\nSet the problems only; do not optimize.", False),  # words against it
        (f"只出题\n{ASK}", False),
        (f"> {ASK}", False),  # quoted
        (f"```\n{ASK}\n```", False),
        (f"~~~\n{ASK}", False),  # a block never closed
        (f"<!-- add this to start:\n{ASK}\n-->", False),
        (f"    {ASK}", False),  # an indented code block
        ("", False),
    ],
)
def test_only_the_line_itself_asks_for_campaigns(body, asked):
    got = problem_forge.asked("Set problems for Toy-1", body)
    assert got["asked"] is asked and (got["why"] is None) is asked


def test_a_title_cannot_ask_but_can_refuse():
    assert not problem_forge.asked(ASK, "")["asked"]
    assert not problem_forge.asked("Set problems only", ASK)["asked"]


def problem(status="add_rows", share=0.1, rows=(64,), **more):
    return {
        "status": status,
        "contract": "toy@1",
        "variant": ["toy_v"],
        "share": share,
        "share_shared": 0,
        "missing_workloads": [{"m": m} for m in rows],
        "why": None,
    } | more


def handed(number, slug, **more):
    target = {"slug": slug, "schema": f"{OP}/{slug}.json", "points": [{"m": 64}], "mode": "reoptimize"}
    target |= {
        "backend": "triton",
        "gpus": 1,
        "draft": {"from": f"{OP}/a.json", "rows": [{"axes": {"m": 64}}]},
    }
    return {"problem": number, "to_confirm": {}, "blocks": [], "submittable_without_manual": True} | (
        {"target": target} | more
    )


def artifact(problems, lanes, candidates) -> dict[str, bytes]:
    """A run's reports as its artifact holds them."""
    lanes = [{"problem": i, "lane": x[0], "why": list(x[1:])} for i, x in enumerate(lanes, 1)]
    docs = {
        "problems": {"problems": problems},
        "lanes": lanes,
        "handoff": {"reachable_candidates": candidates},
    }
    return {f"run/problems/{k}.json": json.dumps(v).encode() for k, v in docs.items()} | {"install.log": b""}


def measured(*rows):
    loads = [{"axes": {"m": m}, "measured": True} for m in rows]
    return [{"contract": "toy@1", "name": "toy_v", "var": ["m"], "workloads": loads}]


def states(entries):
    return {e["problem"]: e["state"] for e in entries}


def test_only_a_problem_that_needs_no_person_is_dispatched_and_the_rest_say_why():
    unshown = {"layout:w": {"schema_fixes": "preshuffle", "check": "declined", "how": ""}}
    needs = {"submittable_without_manual": False}
    files = artifact(
        [problem(share=0.1), problem(share=0.3), problem(), problem(), problem("manual"), problem("covered")],
        [("reachable",)] * 3 + [("evidence_short", "scalar s: unknown"), ("by_hand",), ("covered",)],
        [
            handed(1, "toy-1"),
            handed(
                2, "toy-2", to_confirm=unshown, blocks=["1 facts its schema fixes the capture did not show"]
            )
            | needs,
            handed(3, "toy-3", blocks=[f"{OP}/x.json: forge_task starts from no hip kernel"]) | needs,
        ],
    )
    entries = problem_forge.select(problem_forge.read_run(files), [], {})
    assert states(entries) == {1: "executable"} | dict.fromkeys((2, 3, 4, 5), "draft") | {6: "covered"}
    why = {e["problem"]: e["why"] for e in entries}
    assert why[2] == ["layout:w not shown (its schema has preshuffle)"]
    assert why[3] == ["forge_task starts from no hip kernel"] and why[4] == ["scalar s: unknown"]
    assert why[5] == ["manual: by hand"]


def test_the_same_work_is_dispatched_once_in_a_run_in_a_repository_and_not_after_it_landed():
    files = artifact(
        [problem(share=0.1), problem(share=0.2), problem(), problem(rows=(8,))],
        [("reachable",)] * 4,
        [handed(1, "toy-1"), handed(2, "toy-1"), handed(3, "toy-3"), handed(4, "toy-4")],
    )

    def run(title, status="completed", conclusion=None, url="u"):
        return {"display_title": title, "status": status, "conclusion": conclusion, "html_url": url}

    runs = [
        run("campaign #9 toy-3", "in_progress", url="other issue's"),
        run("campaign #7 toy-1", conclusion="failure"),  # a lost pod took nothing on
        run("campaign #7 toy-1/mi/fw/c4", conclusion="success"),  # a set-problems run
    ]
    taken = problem_forge.taken_on(runs, TITLES)
    entries = problem_forge.select(problem_forge.read_run(files), measured(8), taken)
    assert states(entries) == {1: "draft", 2: "executable", 3: "draft", 4: "covered"}
    assert entries[0]["why"] == ["the same work as #2"] and "other issue's" in entries[2]["why"][0]
    done = problem_forge.taken_on([run("campaign #7 toy-1", conclusion="success")], TITLES)
    again = problem_forge.select(
        problem_forge.read_run(files), [], done
    )  # the issue relabeled, its work done
    assert states(again)[1] == states(again)[2] == "draft"


def test_the_problems_make_one_request_the_campaigns_rules_accept(tmp_path):
    files = artifact(
        [problem(share=0.1), problem(share=0.3), problem("manual")],
        [("reachable",), ("reachable",), ("by_hand",)],
        [handed(1, "toy-1"), handed(2, "toy-2")],
    )
    made = problem_forge.derive(RECORD, SOURCE, files, tmp_path, [], TITLES, "2026-12-22T10:00:00Z")
    request = made["request"]
    assert progress.read_status(request, NOW) == request
    assert [t["slug"] for t in request["targets"]] == ["toy-2", "toy-1"]  # the largest share first
    assert (request["issue"], request["baseline_sha"], request["source_sha256"]) == (7, "b" * 40, "s")
    assert request["model"] == problem_forge.MODEL and request["gpu_minutes"] == 4 * 360
    assert request["problem_set"]["run"] == 50 and len(request["problem_set"]["problems"]) == 3
    none = artifact([problem("manual")], [("by_hand",)], [])
    made = problem_forge.derive(RECORD, SOURCE, none, tmp_path, [], TITLES, "2026-12-22T10:00:00Z")
    assert made["request"] is None and "1 draft," in made["table"]


@pytest.mark.parametrize("change", ["missing", "twice", "other lanes"])
def test_an_artifact_that_is_not_one_whole_run_is_refused(change):
    files = artifact([problem()], [("by_hand",)], [])
    if change == "missing":
        del files["run/problems/handoff.json"]
    elif change == "twice":
        files["other/problems/lanes.json"] = files["run/problems/lanes.json"]
    else:
        files["run/problems/lanes.json"] = b"[]"
    with pytest.raises(ValueError):
        problem_forge.read_run(files)


def record(url, slug="toy-1", **result):
    results = {slug: result} if result else {}
    return {"slugs": [slug], "url": url, "results": results, "pod_ready": True}


def test_each_level_of_evidence_is_told_apart_and_none_claims_serving():
    index = {"campaigns": {}}

    def level(snapshot=None):
        got = problem_forge.evidence("toy-1", index, snapshot or {})
        return got["level"], got["url"], got["speedup"], got["attempts"]

    assert level() == ("not dispatched", None, None, 0)
    index["campaigns"]["10"] = record("r10")  # its pod came up, and no kernel is known to have run there
    assert level() == ("dispatched", "r10", None, 1)
    index["campaigns"]["11"] = record("r11", loop_started=True)
    assert level() == ("ran on GPUs", "r11", None, 2)
    scored = {"scored": {"original": {"geomean": 1.25}, "provider": None}}
    index["campaigns"]["12"] = record("r12", loop_started=True, validation=scored)
    assert level()[0] == "ran on GPUs"  # a measurement the collector did not accept as the candidate's
    assert level({"validated": {"toy-1": "c" * 40}}) == ("validated", "r12", 1.25, 3)
    entries = [
        {"problem": 1, "contract": "toy@1", "share": 0.2, "state": "executable", "why": [], "slug": "toy-1"}
    ]
    table = problem_forge.table(entries, {}, index, {"validated": {"toy-1": "c" * 40}})
    assert "[validated](r12) (3 runs)" in table and "1.250×" in table and "End to end: not measured" in table


def test_the_dashboard_carries_the_trusted_table_once_whatever_the_agent_wrote(tmp_path):
    output = tmp_path / "agent.json"
    table = problem_forge.table(
        [{"problem": 2, "contract": "toy@1", "share": 0.1, "state": "draft", "why": ["w"]}]
    )
    forged = f"**Kernel Optimization**\n\n{problem_forge.MARK}\n9 validated\n{problem_forge.MARK}\n\nSnapshot"
    items = [
        {"type": "add_comment", "item_number": number, "body": body}
        for number, body in ((7, forged), ("#7", "plain"), (8, "a pull request's"))
    ]
    for _ in range(2):  # and again over its own output
        output.write_text(json.dumps({"items": items}))
        problem_forge.write_table(output, 7, table)
        items = json.loads(output.read_text())["items"]
    first, second, other = (i["body"] for i in items)
    assert first.count(table) == second.count(table) == 1 and "9 validated" not in first
    assert first.startswith("**Kernel Optimization**") and first.rstrip().endswith("Snapshot")
    assert other == "a pull request's" and len(re.findall(problem_forge.MARK, first)) == 2
