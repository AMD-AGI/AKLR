# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The issue's comment on a set-problems run: what ran, where the GPU time goes, the problems by what they need next,
the capture's checks, and links to the evidence. The problem table is op_census's (problems.md): contracts, variants,
kernels, ops and call sites by neutral ref, which problems.json gives back."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from op_census import problems as census_problems  # noqa: E402

TITLES = {
    "actionable": "actionable: a definition row or a new variant to write",
    "manual": "by hand: no rule, no contract, several contracts, or no op around the launch",
    "evidence": "evidence missing: the capture did not show what tells the candidates apart, or did not launch it",
    "covered": "covered, or pure communication",
}
LIMIT = 60_000  # GitHub's comment body is at most 65 536 characters


def capture_lines(capture: dict) -> list[str]:
    """What the capture verified, what it changed in the recipe, and where its traces are."""
    verified, weights = capture.get("verified", {}), capture.get("weights") or {}
    image = verified.get("image")
    reused = weights.get("reused")
    out = [
        "",
        "#### Capture",
        "",
        "- image: "
        + (
            f"`{image[:19]}`, as its registry names it"
            if image
            else "stack.json's pin, not checked against its registry"
        ),
        f"- weights: {weights.get('repo', '?')}@{str(weights.get('revision'))[:12]} at `{weights.get('path')}`, "
        + (
            f"every file a server reads checked by its {verified['weights']}"
            + (f" (hashed by {reused['from']}, unchanged since)" if reused else "")
            if verified.get("weights")
            else "not verified"
        ),
    ]
    for name, p in capture.get("passes", {}).items():
        server = p.get("server") or {}
        changes = "; ".join(f"`{flag}`: {why}" for flag, _, why in server.get("changes", []))
        traces = p.get("traces", [])
        out.append(
            f"- {name} pass: {'complete' if p.get('complete') else 'INCOMPLETE: ' + str(p.get('error'))}; "
            f"the recipe as it serves but {changes or 'nothing'}; its {len(traces)} traces "
            f"({sum(t['bytes'] for t in traces) / 2**30:.1f} GiB) are not in the evidence: capture.json names each "
            "by size and sha256"
        )
    return out


LANES = {
    "reachable": "path reachable, a candidate (not a dispatch, not a hit): its route's target is on the captured path, "
    "or its provider is in the image",
    "provider_limited": "waits on a provider the served image does not have",
    "evidence_short": "evidence short: a path, provider or scalar the capture did not show",
    "by_hand": "by hand",
    "covered": "covered, or pure communication",
}


def lane_lines(summary: dict, rows: list[dict]) -> list[str]:
    """Each lane's problems and GPU time, every kernel counted once, then the actionable problems' lanes and why."""
    out = [
        "",
        "#### Where each problem stands at this point",
        "",
        "| lane | problems | GPU time (each kernel once, in the first lane it shows in) |",
        "|---|---:|---:|",
    ]
    out += [
        f"| {title} | {summary[k]['problems']} | {summary[k]['share_first']:.1%} |"
        for k, title in LANES.items()
    ]
    for row in rows:
        if row["status"] not in ("add_rows", "new_variant"):
            continue
        scalars = ", ".join(
            f"{k}={v['value']}" for k, v in (row.get("scalars") or {}).items() if v["value"] is not None
        )
        notes = "; ".join(
            row["why"]
            + ([f"scalars from its calls: {scalars}"] if scalars else [])
            + ([f"to confirm: {', '.join(row['confirm'])}"] if row.get("confirm") else [])
        )
        out.append(
            f"- #{row['problem']} `{row['contract']}` ({row['status']}): "
            f"**{'path reachable (a candidate)' if row['lane'] == 'reachable' else row['lane']}**"
            f"{': ' + notes if notes else ''}"
        )
    out.append(
        "- reachable is a candidate, not a dispatch: the capture ran without AKLR serving and claims no hit; "
        "what can be handed on without a person is the hand-off's to say"
    )
    return out


def handoff_lines(handed: dict) -> list[str]:
    """The reachable candidates as a consumer would take them: a schema draft at most, and how many need no person."""
    out = [
        "",
        f"#### Hand-off: {len(handed['reachable_candidates'])} path-reachable candidates, "
        f"{len(handed['submittable_without_manual'])} submittable without a person, hits not shown",
        "",
    ]
    for r in handed["reachable_candidates"]:
        changes = r.get("changes") or []
        refused = sorted({x.split(": ", 1)[-1] for c in changes for x in c["rejected"]})
        if target := r.get("target"):
            made = (
                "its rows as a schema of their own" if target.get("draft") else "its rows are defined already"
            )
            draft = (
                f"{made}, to start from its {target['backend']} kernel measured nearest them, not submitted"
            )
        elif changes:
            draft = f"schema drafts generated for {len(changes)} schema(s), refused: {'; '.join(refused)}"
        else:
            draft = "no draft: " + "; ".join(r["blocks"])
        checks = sorted({v["check"] for v in r["to_confirm"].values()})
        confirm = (
            f"; {len(r['to_confirm'])} unshown facts to confirm by hand ({'/'.join(checks)} at dispatch: a wrong one "
            "keeps the rows from ever serving)"
            if r["to_confirm"]
            else ""
        )
        verdict = "submittable without a person" if r["submittable_without_manual"] else "needs a person"
        out.append(f"- #{r['problem']} `{r['contract']}`: {verdict}: {draft}{confirm}")
    out.append(f"- {handed['boundary']}")
    return out


def comment(
    result: dict,
    plist: list[dict],
    links: dict[str, str],
    capture: dict | None = None,
    lanes: list[dict] | None = None,
    handed: dict | None = None,
) -> str:
    """`links`: the run, the GPU job and each evidence file's URL, by name; `capture`: capture.json, if any; `lanes`:
    problems/lanes.json, if any; `handed`: problems/handoff.json, if any."""
    plan, census = result["plan"], result["census"]
    point, workload = plan["point"], plan["workload"]
    fails = [c for c in result["checks"] if c["status"] == "fail"]
    warns = [c for c in result["checks"] if c["status"] == "warn"]
    out = [
        f"### Set problems: {point['model']['display_name']} · {point['framework']['id']} · "
        f"{point['target']['id']} {point['gpus']} GPUs · {workload['id']} ({workload['isl']} in, {workload['osl']} out) "
        f"· concurrency {plan['concurrency']} · AKLR {plan['mode']}",
        "",
        f"- point `{point['key']}`: recipe `{point['recipe']}` (sha256 `{point['recipe_sha256'][:12]}`), weights "
        f"`{point['weights']['repo']}@{point['weights'].get('revision', 'main')[:12]}`, AITER from the {point['aiter']}",
        f"- capture: {'complete' if result['complete'] else 'INCOMPLETE'}; checks "
        f"{sum(c['status'] == 'pass' for c in result['checks'])} pass, {len(warns)} warn, {len(fails)} fail"
        + "".join(
            f"; {c['status']} {c['name']}: {json.dumps(c['value'])[:120]} (want {c['want']})"
            for c in fails + warns
        ),
    ]
    if runs := [f"[{k}]({v})" for k, v in links.items() if k in ("run", "gpu job")]:
        out.insert(3, "- " + ", ".join(runs))
    if client := result.get("client"):
        out.append(
            f"- serving (the timing pass's client run, unprofiled): {client.get('completed')} requests, output "
            f"{client.get('output_throughput', 0):.1f} tok/s, total {client.get('total_token_throughput', 0):.1f} tok/s, "
            f"median TPOT {client.get('median_tpot_ms', 0):.2f} ms, median TTFT {client.get('median_ttft_ms', 0):.0f} ms"
        )
    out += [
        "",
        "#### Where the GPU time goes",
        "",
        "| phase | share of all | steps | median batch | µs a step |",
        "|---|---:|---:|---:|---:|",
    ]
    for ph, v in sorted(census["phases"].items(), key=lambda kv: -kv[1]["share_of_all"]):
        if not v["steps"] and v["share_of_all"] < 0.001:  # a phase of no step and no time
            continue
        step = "" if v["us_per_step"] is None else f"{v['us_per_step']:.0f}"
        out.append(f"| {ph} | {v['share_of_all']:.1%} | {v['steps']} | {v['bs_median']} | {step} |")
    out += [
        "",
        "#### Problems",
        "",
        "| class | entries | share of all GPU time (own kernels) |",
        "|---|---:|---:|",
    ]
    for cls, title in TITLES.items():
        out.append(f"| {title} | {census['classes'].get(cls, 0)} | {census['class_share'].get(cls, 0):.1%} |")
    table = census_problems.render([], plist).split("\n", 2)[2]  # without its heading
    out += [
        "",
        "<details><summary>The problem table (problems.md)</summary>",
        "",
        table.strip(),
        "",
        "</details>",
    ]
    if lanes and result.get("lanes"):
        out += lane_lines(result["lanes"], lanes)
    if handed:
        out += handoff_lines(handed)
    if capture:
        out += capture_lines(capture)
    out += ["", "#### Next", ""]
    ready = len((handed or {}).get("submittable_without_manual") or [])
    out.append(
        f"- {ready} submittable without a person"
        + (
            ": Shepherd takes them on as kernel campaigns of this issue and tells their progress in its dashboard here"
            if plan.get("forge") and ready
            else ""
            if ready
            else ": no campaign follows; each reachable one's reasons are in the hand-off above"
        )
    )
    actionable = [p for p in plist if census_problems.ORDER.index(p["status"]) < 2]
    out.append(
        f"- {len(actionable)} actionable: each `add rows` a definition row on its schema, each `new variant` a schema "
        "written by hand; then the usual definition and measurement"
    )
    out.append(
        f"- {census['classes'].get('manual', 0)} by hand and {census['classes'].get('evidence', 0)} short of "
        "evidence: their reasons are in the table"
    )
    if fails:
        out.append("- the capture is incomplete: its failed checks first, then capture again")
    out += [
        "",
        "Evidence: " + ", ".join(f"[{k}]({v})" for k, v in links.items() if k not in ("run", "gpu job")),
    ]
    body = "\n".join(out) + "\n"
    if len(body) > LIMIT:  # the table is in the artifacts whole
        body = (
            body[: body.index("<details>")]
            + "The problem table is too long for a comment: see problems.md.\n"
        )
    return body
