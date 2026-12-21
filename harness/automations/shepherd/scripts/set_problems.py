"""The shepherd's side of a set-problems request (playbooks/set-problems.md): its record, its GPU run and the checks
that keep both to what the issue asks of a trusted point (harness/scripts/problem_setting).

  record       the routing pass: the issue's words -> the plan, as the request record the agent keeps
  collect      a continuation's pre-agent step: the request's runs of run-on-safe -> progress.json
  check-plan   safe outputs (manager.py check-plan hands a set-problems record here): the record is the plan of the
               issue's current words; a continuation dispatches at most one run, the task of that plan, while no run
               of it is open or done, within ATTEMPTS
  check-run    run-on-safe's check: the dispatch is the accepted request's task, its issue still running, no other run
               of its target open or done -> the plan for the GPU job

A request is identified by its issue and its plan's target (task.target): the same words dispatch at most one
successful run; changed words make another plan.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))

from github import run_on_safe  # noqa: E402
from github.api import GitHubApiError, fetch_paginated_items, get_github_json  # noqa: E402
from problem_setting import request as ps_request  # noqa: E402
from problem_setting import task as ps_task  # noqa: E402

PLAYBOOK = "set-problems"
SCHEMA = "set-problems-request/1"
RUNNING_LABEL = "shepherd:running"
ATTEMPTS = 2  # dispatches of one request: a run the queue or a node lost is tried once more
OPEN = ("requested", "pending", "queued", "waiting", "in_progress")


def is_record(request) -> bool:
    return isinstance(request, dict) and request.get("playbook") == PLAYBOOK


def source_sha256(title: str, body: str) -> str:
    """shepherd.md's fingerprint of an issue's words: sha256 of JSON.stringify([title, body])."""
    return hashlib.sha256(
        json.dumps([title, body], ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def record(issue: int, title: str, body: str) -> dict:
    """The request record of an issue's words: its plan, ready or why not (only a ready one is accepted)."""
    return {
        "schema": SCHEMA,
        "playbook": PLAYBOOK,
        "issue": issue,
        "plan": ps_request.resolve(f"{title}\n{body}"),
    }


def runs_of(issue: int, target: str) -> list[dict]:
    """The dispatched runs of run-on-safe on main for this issue's target, newest first."""
    title = f"campaign #{issue} {target}"
    query = {"event": "workflow_dispatch", "branch": "main"}
    found, _, _ = fetch_paginated_items(
        f"/actions/workflows/{run_on_safe.WORKFLOW}/runs", "workflow_runs", query, 10
    )
    return [
        {
            "id": run["id"],
            "attempt": run.get("run_attempt"),
            "status": run.get("status"),
            "conclusion": run.get("conclusion"),
            "url": run.get("html_url"),
            "created_at": run.get("created_at"),
        }
        for run in found
        if run.get("display_title") == title
        and run_on_safe.is_main_dispatch(run, os.environ["GITHUB_REPOSITORY"])
    ]


def progress(request: dict) -> dict:
    plan = request["plan"]
    target = ps_task.target(plan) if plan.get("status") == "ready" else None
    runs = runs_of(request["issue"], target) if target else []
    return {
        "request": request,
        "target": target,
        "runs": runs,
        "open": [r["id"] for r in runs if r["status"] in OPEN],
        "succeeded": [r["id"] for r in runs if r["conclusion"] == "success"],
        "attempts_left": max(0, ATTEMPTS - len(runs)),
    }


def dispatches(items: list[dict]) -> list[dict]:
    return [item["inputs"] for item in items if item.get("type") == "dispatch_workflow"]


def check_dispatch(inputs: dict, request: dict, state: dict, request_run: str, workspaces: list[str]) -> None:
    if state["open"] or state["succeeded"]:
        raise ValueError(f"{state['target']} has a run open or done: {state['open'] or state['succeeded']}")
    if not state["attempts_left"]:
        raise ValueError(f"{state['target']} has had its {ATTEMPTS} runs")
    if inputs.get("workspace") not in workspaces:
        raise ValueError("Select an allowed SaFE workspace")
    want = ps_task.task(request["plan"], request["issue"], request_run, inputs["workspace"])
    if {k: str(v) for k, v in inputs.items()} != want:
        raise ValueError("A set-problems dispatch is its plan's task as problem_setting task makes it")


def check_plan(temp: Path, environ, workspaces: list[str]) -> None:
    """manager.py check-plan for a set-problems record (temp: RUNNER_TEMP)."""
    proposal = temp / "proposed/request.json"
    request = json.loads(proposal.read_text())
    issue = int(environ["ISSUE"])
    if request.get("issue") != issue or request.get("schema") != SCHEMA:
        raise ValueError("Wrong request")
    if not environ.get("CAMPAIGN"):  # routing: the record is the plan of the words the run routed
        current = get_github_json(f"/issues/{issue}")
        title, body = current.get("title") or "", current.get("body") or ""
        if source_sha256(title, body) != environ["SOURCE_SHA256"]:
            raise ValueError("Issue changed during planning. Route the current request again.")
        if request != record(issue, title, body) or request["plan"]["status"] != "ready":
            raise ValueError("A set-problems record is the ready plan of the issue's words")
        proposal.write_text(json.dumps(request | {"source_sha256": environ["SOURCE_SHA256"]}) + "\n")
        return
    state = json.loads((temp / "campaign-progress/progress.json").read_text())
    accepted = state["request"]
    if {k: v for k, v in request.items() if k != "source_sha256"} != {
        k: v for k, v in accepted.items() if k != "source_sha256"
    }:
        raise ValueError("Accepted parameters are immutable")
    batch = dispatches(json.loads(Path(environ["AGENT_OUTPUT"]).read_text())["items"])
    if len(batch) > 1:
        raise ValueError("A set-problems request dispatches one run at a time")
    for inputs in batch:
        check_dispatch(inputs, accepted, progress(accepted), environ["REQUEST_RUN"], workspaces)


def check_run(inputs: dict, accepted: dict, own_run: int) -> dict:
    """run-on-safe's check of a set-problems dispatch: its plan, for the GPU job."""
    if not is_record(accepted) or accepted.get("schema") != SCHEMA:
        raise ValueError("the accepted request is not a set-problems record")
    plan, issue = accepted["plan"], accepted["issue"]
    if str(issue) != inputs["issue"] or plan.get("status") != "ready":
        raise ValueError("the dispatch is not of the accepted request's issue, or its plan is not ready")
    current = get_github_json(f"/issues/{issue}")
    if current.get("state") != "open" or RUNNING_LABEL not in [
        x.get("name") for x in current.get("labels", [])
    ]:
        raise ValueError(f"#{issue} is not an open request labeled {RUNNING_LABEL}")
    want = ps_task.task(plan, issue, inputs["request_run_id"], inputs["workspace"])
    given = {k: inputs.get(k) or "" for k in want}
    if given != want:
        raise ValueError("the dispatch is not the accepted plan's task")
    others = [r for r in progress(accepted)["runs"] if r["id"] != own_run]
    if any(r["status"] in OPEN or r["conclusion"] == "success" for r in others):
        raise ValueError(f"another run of {ps_task.target(plan)} is open or done")
    # The shepherd's check-plan holds the same budget; this holds it for a dispatch that did not pass there.
    if len(others) >= ATTEMPTS:
        raise ValueError(f"{ps_task.target(plan)} has had its {ATTEMPTS} runs")
    return plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--issue", type=int, required=True)
    r.add_argument("--words", type=Path, required=True, help="JSON: the issue's title and body")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collect")
    c.add_argument("--request", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("check-run")
    k.add_argument("--inputs", type=Path, required=True, help="the dispatch's inputs as JSON")
    k.add_argument("--request", type=Path, required=True, help="the accepted request record")
    k.add_argument("--out", type=Path, required=True, help="the plan, for the GPU job")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            words = json.loads(a.words.read_text())
            rec = record(a.issue, words.get("title") or "", words.get("body") or "")
            a.out.write_text(json.dumps(rec, indent=1) + "\n")
            print(f"{a.out}: {rec['plan']['status']} {rec['plan'].get('why') or ps_task.target(rec['plan'])}")
        elif a.cmd == "collect":
            state = progress(json.loads(a.request.read_text()))
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(state, indent=1) + "\n")
            print(f"{a.out}: {state['target']}: {len(state['runs'])} runs, open {state['open']}")
        else:
            inputs = json.loads(a.inputs.read_text())
            plan = check_run(inputs, json.loads(a.request.read_text()), int(os.environ["GITHUB_RUN_ID"]))
            a.out.write_text(json.dumps(plan, indent=1) + "\n")
            print(f"{a.out}: {ps_task.target(plan)}")
    except (ValueError, KeyError, GitHubApiError) as error:
        print(f"set_problems.py {a.cmd}: refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
