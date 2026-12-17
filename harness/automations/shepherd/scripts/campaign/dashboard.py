"""Rebuild one issue's dashboard from accepted requests, Actions and validated artifacts."""

import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import manager
from campaign.pod.result import OUTPUT_MAX_BYTES
from campaign.runtime.campaign_io import is_positive_finite
from github.api import GitHubClient, fetch_paginated_items
from safe.config import build_pod_url, read_json_block, read_safe_origin

MARKER = "<!-- shepherd-kernel-dashboard -->\n"
PHASES = ("created", "ready", "running", "validating", "finished")
STATES = ("Pending", "Assigned", "Goal met", "Stopped", "Blocked")


def plain(value):
    return re.sub(r"[`*~|\[\]<>@!\\]", "", " ".join(str(value).split()))[:500]


def render(request, report, runs, signals, repository):
    repo = f"https://github.com/{repository}"
    names = {t["slug"]: plain(t.get("name") or t["slug"]) for t in request["targets"]}
    resources, statuses = [], {}
    for run_id, run in sorted(runs.items()):
        attempt = run["attempt"]
        # Sequential slots and their phases advance independently of notification delivery order.
        index, phase = max(
            ((i, PHASES.index(p)) for r, a, i, p in signals if (r, a) == (run_id, attempt)),
            default=(0, -1),
        )
        done = run["status"] == "completed"
        slugs = run["slugs"]
        for i, slug in enumerate(slugs):
            state = "Assigned"
            if done or i < index or (i == index and phase == 4):
                state = "Awaiting review"
            elif i == index and phase >= 2:
                state = PHASES[phase].title()
            statuses[slug] = state
        pod = "—"
        resource = "Queued in Actions"
        if run.get("workload_id"):
            url = build_pod_url(read_safe_origin(manager.SAFE_CONFIG_PATH), run["workload_id"])
            pod = f"[Pod]({url}) · {run['gpus']} GPU"
            resource = "Ready" if phase >= 1 else "Waiting for SaFE"
        if done:
            resource = plain(run.get("conclusion") or "Completed")
        link = f"[Run]({repo}/actions/runs/{run_id}/attempts/{attempt})"
        resources.append(f"| {', '.join(names[s] for s in slugs)} | {resource} | {pod} | {link} |")

    counts = Counter()
    rows, bench = [], []
    for target in request["targets"]:
        slug = target["slug"]
        name = names[slug]
        item = report.get("results", {}).get(slug, {})
        state = statuses.get(slug, "Pending")
        if state in ("Pending", "Awaiting review"):
            if item.get("status") in STATES[2:]:
                state = item["status"]
            elif slug in request.get("retired", []):
                state = "Stopped"
        speedup = measurement(request, target, item, runs, bench)
        if state == "Goal met" and speedup == "—":
            state = "Blocked"
        counts[state if state in STATES else "Assigned"] += 1
        pr = item.get("pr")
        link = f"[#{pr}]({repo}/pull/{pr})" if type(pr) is int and pr > 0 else "—"
        path = f"{repo}/blob/{request['baseline_sha']}/{target['schema']}"
        rows.append(f"| [`{name}`]({path}) | {state} | {speedup} | {link} |")

    total = " · ".join(f"{counts[s]} {s}" for s in STATES)
    body = [
        MARKER + "### Kernel optimization",
        plain(request["goal"]),
        f"**Total {len(rows)}** · {total}",
        "### Campaigns\n\n| Kernel | Status | Speedup | PR |\n|---|---|---:|---|\n" + "\n".join(rows),
    ]
    for title, header, data in (
        ("GPU resources", "| Kernels | State | Resource | Actions |\n|---|---|---|---|", resources),
        (
            "Benchmark results",
            "| Kernel | Point | Before → after (µs) | Speedup |\n|---|---|---:|---:|",
            bench,
        ),
    ):
        if data:
            body.append(
                f"<details><summary>{title}</summary>\n\n{header}\n" + "\n".join(data) + "\n\n</details>"
            )
    if report.get("summary"):
        body.append(plain(report["summary"]))
    return "\n\n".join(body)


def measurement(request, target, item, runs, bench):
    best = item.get("best")
    if not isinstance(best, dict) or not all(
        type(best.get(k)) is int for k in ("run_id", "attempt", "index")
    ):
        return "—"
    run_id, attempt, index = best["run_id"], best["attempt"], best["index"]
    run = runs.get(run_id)
    if (
        not run
        or run["attempt"] != attempt
        or not 0 <= index < len(run["slugs"])
        or run["slugs"][index] != target["slug"]
    ):
        return "—"
    files = manager.read_artifact_files(
        artifacts(run_id), f"campaign-{attempt}", len(run["slugs"]) * OUTPUT_MAX_BYTES
    )
    prefix = f"{index}/" if len(run["slugs"]) > 1 else ""
    result = json.loads((files or {}).get(prefix + "result.json", "{}"))
    validation = result.get("validation") or {}
    points = validation.get("points") or []
    if (
        str(result.get("issue")) != str(request["issue"])
        or result.get("stage") != "validated"
        or validation.get("problems")
        or validation.get("missing_points")
        or result.get("target") != {"schema": target["schema"], "points": target["points"]}
        or validation.get("base") != request["baseline_sha"]
        or validation.get("head") != result.get("head")
        or not points
        or any(p.get("accuracy") != "passed" for p in points)
    ):
        return "—"
    comparison = item.get("comparison", "original" if target["mode"] == "reoptimize" else "provider")
    metric = item.get("metric", "geomean")
    score = ((validation.get("scored") or {}).get(comparison) or {}).get(metric)
    for point in points:
        if comparison == "original":
            before, after = point.get("original_ms"), point.get("delivered_ms")
            if not all(map(is_positive_finite, (before, after))):
                continue
            before, after = before * 1000, after * 1000
            ratio = before / after
        else:
            after, ratio = point.get("microseconds"), point.get("direct_speedup")
            if not all(map(is_positive_finite, (after, ratio))):
                continue
            before = after * ratio
        axes = ", ".join(f"{k}={v}" for k, v in point["axes"].items())
        name = plain(target.get("name") or target["slug"])
        bench.append(f"| {name} | {plain(axes)} | {before:.3f} → {after:.3f} | {ratio:.3f}× |")
    return f"{score:.3f}×" if is_positive_finite(score) else "—"


def publish(client, issue, body):
    page = 1
    while True:
        comments = client.request("GET", f"/issues/{issue}/comments?per_page=100&page={page}")
        for comment in comments:
            if comment["user"]["login"] == "github-actions[bot]" and comment["body"].startswith(MARKER):
                if comment["body"] != body:
                    client.request("PATCH", f"/issues/comments/{comment['id']}", {"body": body})
                return
        if len(comments) < 100:
            break
        page += 1
    client.request("POST", f"/issues/{issue}/comments", {"body": body})


@lru_cache(maxsize=None)
def artifacts(run_id):
    return fetch_paginated_items(f"/actions/runs/{run_id}/artifacts", "artifacts")[0]


def dispatches(source, queued, targets):
    """Join successful gh-aw receipts with validated inputs until the GPU runner uploads its specs."""
    files = manager.read_artifact_files(artifacts(source), "safe-outputs-items", 2 << 20)
    if not files:
        return
    receipts = [json.loads(line) for line in files["safe-output-items.jsonl"].splitlines()]
    ids = {
        r["metadata"]["run_id"]
        for r in receipts
        if r["type"] == "dispatch_workflow" and r["status"] == "success"
    }
    if not ids.intersection(queued):
        return
    records = manager.read_artifact_files(artifacts(source), "agent-output-fallback", 4 << 20)
    if not records:
        return
    for item in json.loads(records["agent_output.json"])["items"]:
        if item["type"] != "dispatch_workflow":
            continue
        payload = json.loads(item["inputs"]["payload"])
        slugs = payload["targets"]
        if isinstance(slugs[0], dict):
            slugs = [
                next(
                    t["slug"]
                    for t in targets
                    if all(t[k] == row.get(k) for k in ("schema", "points", "mode", "backend"))
                )
                for row in slugs
            ]
        for run_id in ids.intersection(queued):
            if queued[run_id] == slugs[0]:
                yield run_id, slugs


def refresh(client, issue):
    records = fetch_paginated_items("/actions/artifacts", "artifacts", {"name": f"shepherd-request-{issue}"})[
        0
    ]
    if not records:
        return
    records = sorted(records, key=lambda record: record["created_at"], reverse=True)
    history = fetch_paginated_items(
        "/actions/workflows/shepherd-dashboard.yml/runs",
        "workflow_runs",
        {"branch": "main", "event": "workflow_dispatch", "created": ">=" + records[-1]["created_at"]},
    )[0]
    plans, signals = set(), []
    for event in history:
        match = re.fullmatch(rf"dashboard #{issue} (\d+)-(\d+) (\d+) (\w+)", event["display_title"])
        if not match or event["actor"]["login"] != "github-actions[bot]":
            continue
        source, attempt, index = map(int, match.groups()[:3])
        phase = match[4]
        if phase == "plan":
            plans.add(source)
        elif phase in PHASES:
            signals.append((source, attempt, index, phase))
    accepted = next((r for r in records if not r["expired"] and r["workflow_run"]["id"] in plans), None)
    if not accepted:
        return
    source = accepted["workflow_run"]["id"]
    plan = client.request("GET", f"/actions/runs/{source}")
    if plan["path"] != ".github/workflows/shepherd.lock.yml" or plan["head_branch"] != "main":
        raise ValueError("The plan must come from Shepherd on main")
    files = manager.read_artifact_files([accepted], accepted["name"], 2 << 20)
    request = json.loads(files["request.json"])
    report = json.loads(files.get("report.json", "{}"))
    if not isinstance(report, dict) or not isinstance(report.get("results", {}), dict):
        report = {}
    elif "results" in report:
        report["results"] = {slug: row for slug, row in report["results"].items() if isinstance(row, dict)}
    if request["issue"] != issue:
        raise ValueError("Wrong request")
    runs, queued = {}, {}
    workspaces = read_json_block(manager.SAFE_CONFIG_PATH, manager.RESOURCE_SECTION)["allowed_workspaces"]
    listed, error = manager.list_campaign_runs({"branch": "main", "created": ">=" + request["started"]})
    if error:
        raise RuntimeError(error)

    def inspect(run):
        run_id, attempt = run["id"], run["run_attempt"]
        items = artifacts(run_id)
        slugs, _ = manager.read_checked_campaign(attempt, items, request["targets"])
        if not slugs:
            queued[run_id] = run["display_title"].split()[2]
        pod = manager.read_workload_record(run, attempt, items, workspaces)
        runs[run_id] = dict(
            pod, slugs=slugs or [], attempt=attempt, status=run["status"], conclusion=run["conclusion"]
        )

    owned = [
        run
        for run in listed
        if manager.issue_number_from_title(run) == str(issue)
        and run["actor"]["login"] == "aklr-shepherd[bot]"
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(inspect, owned))
    for plan_id in sorted(plans, reverse=True):
        if not queued:
            break
        for run_id, slugs in dispatches(plan_id, queued, request["targets"]):
            runs[run_id]["slugs"] = slugs
            del queued[run_id]
    publish(client, issue, render(request, report, runs, signals, client.repository))


if __name__ == "__main__":
    refresh(GitHubClient(), int(os.environ["ISSUE"]))
