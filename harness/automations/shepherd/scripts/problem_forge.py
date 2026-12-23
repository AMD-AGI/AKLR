"""From a set-problems run's hand-off to kernel campaigns of the same issue (playbooks/set-problems.md, "Forge"), where
the issue asks for them in so many words (asked) and never otherwise: a set-problems request sets problems, and no
problem, however ready, starts work on a kernel by itself.

The run's problems.json, lanes.json and handoff.json are read from its artifact. Each problem is one of

  executable   its hand-off needs no person: its target is a campaign of this issue
  draft        it waits on what its reasons say (a fact the capture did not show, no kernel to start from, a schema or a
               rule to write by hand): kept, never dispatched
  covered      measured when the problems were set, or on main since

and the executable ones make one request of optimize-and-deliver-kernels, which replaces the set-problems record as the
issue's accepted request: its dispatches, resumes, limits, results and cleanup are that playbook's. The request carries
every problem's state (problem_set), so each pass can tell the issue where each stands (table) without the artifact.
A target's slug is a digest of its work: a problem whose work is another problem's of the run, or a campaign's that is
open or done in any issue, is not dispatched again.
"""

import hashlib
import json
import re
from pathlib import Path

MODEL = "claude-opus-5-6"  # the model of a campaign no one wrote a request for; a dispatch may name another
ATTEMPTS = 2  # a target's pods lost before its loop began: once more, then it waits for a diagnosis
POD_MINUTES = 360  # run-on-safe's longest pod
EXECUTABLE, DRAFT, COVERED = "executable", "draft", "covered"
FILES = ("problems.json", "lanes.json", "handoff.json")
ARTIFACT_MAX_BYTES = 256 << 20
MARK = "<!-- problem-set -->"
OPEN = ("requested", "pending", "queued", "waiting", "in_progress")
WHY_CHARS = 300
ASK = "KernelForge: start"
DIRECTIVE = re.compile(r"[ ]{0,3}(?:[-*+] +)?kernelforge\s*[:：]\s*(.*?)\s*", re.I)
STARTS = ("start", "启动")
PROBLEMS_ONLY = re.compile(
    r"\bproblems? only\b|\bonly (?:set|the) problems\b|\b(?:without|no|do not|don't) optimi[sz]|只出题|不要?优化",
    re.I,
)
# what an issue shows without saying it: a comment, a fenced block (to its end, or the issue's), a quoted line
UNSAID = re.compile(r"<!--.*?(?:-->|\Z)|^ {0,3}(`{3,}|~{3,}).*?(?:^ {0,3}\1|\Z)|^ {0,3}>[^\n]*$", re.S | re.M)


def asked(title: str, body: str) -> dict:
    """Whether an issue asks for its executable problems to be worked on, and why not: only by the line ASK, on its own
    in the body. Anything else is no: no such line, one that says something else, two that differ, or one beside words
    that want the problems only. Wishes in prose are never read as one."""
    text = UNSAID.sub("", body.replace("\r\n", "\n"))
    said = {m[1].lower() for line in text.split("\n") if (m := DIRECTIVE.fullmatch(line))}
    if not said:
        why = f"the issue has no line `{ASK}`"
    elif not said <= set(STARTS):
        why = f"its KernelForge line does not say `{ASK}` alone"
    elif PROBLEMS_ONLY.search(f"{title}\n{text}"):
        why = f"it has the line `{ASK}` and words that want the problems only"
    else:
        return {"asked": True, "why": None}
    return {"asked": False, "why": why}


def read_run(files: dict[str, bytes]) -> dict:
    """The problem documents of a run's artifact by name, and the digest of the hand-off they were taken from."""
    found = {}
    for name in FILES:
        at = [path for path in files if Path(path).parts[-2:] == ("problems", name)]
        if len(at) != 1:
            raise ValueError(f"the run's artifact has {len(at)} problems/{name}")
        found[name] = files[at[0]]
    docs = {name: json.loads(data) for name, data in found.items()}
    problems, lanes = docs["problems.json"]["problems"], docs["lanes.json"]
    if len(problems) != len(lanes) or [x["problem"] for x in lanes] != list(range(1, len(problems) + 1)):
        raise ValueError("lanes.json is not of problems.json's problems")
    return {
        "problems": problems,
        "lanes": lanes,
        "handoff": {r["problem"]: r for r in docs["handoff.json"]["reachable_candidates"]},
        "sha256": hashlib.sha256(b"".join(found[name] for name in FILES)).hexdigest(),
    }


def reasons(problem: dict, lane: dict, handed: dict | None) -> list[str]:
    """Why a problem is a draft: what its hand-off, else its lane, else its verdict says."""
    if handed:
        facts = [
            f"{k} not shown (its schema has {v['schema_fixes']})" for k, v in handed["to_confirm"].items()
        ]
        blocks = [b for b in handed["blocks"] if not (facts and b.endswith("the capture did not show"))]
        return facts + list(dict.fromkeys(b.split(".json: ", 1)[-1] for b in blocks))
    return lane.get("why") or [problem.get("why") or f"{problem['status']}: by hand"]


def measured_since(problem: dict, schemas: list[dict]) -> bool:
    """Whether the schemas of a checkout measure every row the problem misses."""
    from op_census import coverage

    records = [
        r
        for r in schemas
        if r["contract"] == problem["contract"] and r["name"] in (problem.get("variant") or [])
    ]
    have = coverage.measured(records)
    rows = problem.get("missing_workloads") or []
    return bool(records and rows) and all(coverage.workload(records[0], w) in have for w in rows)


def select(run: dict, schemas: list[dict], campaigns: dict[str, str]) -> list[dict]:
    """Every problem's state, in the run's order; the executable ones with their target. `schemas`: main's, as
    op_census reads them; `campaigns`: the slugs campaigns took on already (taken_on)."""
    out, taken = [], {}
    order = sorted(
        zip(run["problems"], run["lanes"]),
        key=lambda x: (-(x[0].get("share") or 0) - (x[0].get("share_shared") or 0), x[1]["problem"]),
    )
    for problem, lane in order:  # of two problems of one work the larger names it
        number = lane["problem"]
        handed = run["handoff"].get(number)
        entry = {
            "problem": number,
            "contract": problem.get("contract"),
            "share": round((problem.get("share") or 0) + (problem.get("share_shared") or 0), 6),
        }
        if lane["lane"] == COVERED:
            entry |= {"state": COVERED, "why": []}
        elif not (handed and handed["submittable_without_manual"]):
            entry |= {"state": DRAFT, "why": reasons(problem, lane, handed)}
        elif measured_since(problem, schemas):
            entry |= {"state": COVERED, "why": ["measured on main since the problems were set"]}
        elif (slug := handed["target"]["slug"]) in taken:
            entry |= {"state": DRAFT, "why": [f"the same work as #{taken[slug]}"]}
        elif slug in campaigns:
            entry |= {"state": DRAFT, "why": [f"a campaign has the same work: {campaigns[slug]}"]}
        else:
            taken[slug] = number
            name = f"#{number} {problem['contract']}"
            entry |= {
                "state": EXECUTABLE,
                "why": [],
                "slug": slug,
                "target": handed["target"] | {"name": name},
            }
        entry["why"] = [w[:WHY_CHARS] for w in entry["why"]]
        out.append(entry)
    return sorted(out, key=lambda e: e["problem"])


def request(record: dict, source: dict, entries: list[dict], started: str) -> dict | None:
    """The campaigns' request of the executable problems, the largest share first, or None where there is none.
    `source`: the run ({id, attempt, head_sha, sha256}); its commit is the baseline, the one the hand-off's checks
    held on. No one gave this request limits, so it has its own: two full pods a target."""
    chosen = sorted(
        (e for e in entries if e["state"] == EXECUTABLE), key=lambda e: (-e["share"], e["problem"])
    )
    if not chosen:
        return None
    targets = [e["target"] for e in chosen]
    numbers = ", ".join(f"#{e['problem']}" for e in chosen)
    return {
        "issue": record["issue"],
        "started": started,
        "baseline_sha": source["head_sha"],
        **({"source_sha256": record["source_sha256"]} if "source_sha256" in record else {}),
        "goal": f"Maximize each kernel's speedup over the original at its scored Points, the rows problems {numbers} "
        f"of run {source['id']} miss",
        "model": MODEL,
        "attempts": ATTEMPTS,
        "gpu_minutes": 2 * POD_MINUTES * sum(t.get("gpus", 1) for t in targets),
        "targets": targets,
        "problem_set": {
            "run": source["id"],
            "attempt": source["attempt"],
            "sha256": source["sha256"],
            "problems": [{k: v for k, v in e.items() if k != "target"} for e in entries],
        },
    }


def evidence(slug: str, index: dict, snapshot: dict) -> dict:
    """How far a target's work got, by the runs the collector found: nothing, dispatched (a run of run-on-safe), ran
    on the GPUs (KernelForge's loop began there), or validated (AKLR's validation of the exact candidate, against the
    original, or the provider where there was none), with the last run and the best geometric mean. Never more: a
    campaign serves no model."""
    out = {"level": "not dispatched", "url": None, "speedup": None, "attempts": 0}
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        if slug not in (record.get("slugs") or ()):
            continue
        out["attempts"] += 1
        out["url"] = record.get("url")
        result = record.get("results", {}).get(slug, {})
        if out["level"] == "not dispatched":
            out["level"] = "dispatched"
        if result.get("loop_started") and out["level"] == "dispatched":
            out["level"] = "ran on GPUs"
        scores = (result.get("validation") or {}).get("scored") or {}
        scored = scores.get("original") or scores.get("provider") or {}
        if slug in snapshot.get("validated", {}) and scored.get("geomean"):
            out |= {"level": "validated", "speedup": max(out["speedup"] or 0, scored["geomean"])}
    return out


def standing(slug: str, request: dict, snapshot: dict) -> str:
    """What the campaign's scheduling says of the target now."""
    for state, slugs in (
        ("running", snapshot.get("active_slugs")),
        ("closed", request.get("retired")),
        ("finished", snapshot.get("finished_slugs")),
        ("needs a diagnosis", snapshot.get("blocked_slugs")),
        ("out of budget", snapshot.get("insufficient_slugs")),
        ("to resume", snapshot.get("resume")),
    ):
        if slug in (slugs or ()):
            return state
    return "waiting for a pod"


def table(entries: list[dict], request: dict | None = None, index=None, snapshot=None) -> str:
    """Every problem of the issue and where it stands, for the issue's one dashboard."""
    count = {s: sum(e["state"] == s for e in entries) for s in (EXECUTABLE, DRAFT, COVERED)}
    drafted = f"{count[DRAFT]} draft{'' if count[DRAFT] == 1 else 's'}"
    out = [
        MARK,
        "",
        f"#### Problems: {count[EXECUTABLE]} on KernelForge, {drafted}, {count[COVERED]} covered",
        "",
    ]
    if count[EXECUTABLE]:
        out += ["| problem | GPU time | campaign | evidence | validated speedup |", "|---|---:|---|---|---:|"]
        for e in sorted(entries, key=lambda e: (-e["share"], e["problem"])):
            if e["state"] != EXECUTABLE:
                continue
            got = evidence(e["slug"], index or {"campaigns": {}}, snapshot or {})
            now = standing(e["slug"], request or {}, snapshot or {})
            link = f"[{got['level']}]({got['url']})" if got["url"] else got["level"]
            speedup = f"{got['speedup']:.3f}×" if got["speedup"] else "—"
            tries = f" ({got['attempts']} runs)" if got["attempts"] > 1 else ""
            out.append(
                f"| #{e['problem']} `{e['contract']}` | {e['share']:.1%} | {now} | {link}{tries} | {speedup} |"
            )
        out += ["", "End to end: not measured. A campaign times kernels, not serving."]
    drafts = {}
    for e in entries:
        if e["state"] == DRAFT:
            drafts.setdefault("; ".join(e["why"]), []).append(e)
    if drafts:
        out += [
            "",
            f"<details><summary>{drafted}, not dispatched, and what each waits for</summary>",
            "",
        ]
        for why, es in sorted(
            drafts.items(), key=lambda x: (-sum(e["share"] for e in x[1]), x[1][0]["problem"])
        ):
            names = ", ".join(f"#{e['problem']}" for e in es)
            out.append(f"- {names} ({sum(e['share'] for e in es):.1%} of GPU time at most): {why}")
        out += ["", "</details>"]
    return "\n".join([*out, "", MARK])


def with_table(body: str, problems: str) -> str:
    """A dashboard's body with the issue's problem table at its end, in place of any it brought."""
    head, *rest = body.split(MARK)
    return (
        "\n\n".join(x for x in (head.rstrip(), problems, rest[-1].strip() if len(rest) > 1 else "") if x)
        + "\n"
    )


def write_table(output: Path, issue: int, problems: str) -> None:
    """The problem table into each comment the agent writes on the issue (`output`: its safe outputs)."""
    document = json.loads(output.read_text())
    for item in document["items"]:
        if item.get("type") == "add_comment" and str(item.get("item_number")).lstrip("#") == str(issue):
            item["body"] = with_table(item.get("body") or "", problems)
    output.write_text(json.dumps(document))


def taken_on(runs: list[dict], titles) -> dict[str, str]:
    """The slugs of the campaigns, any issue's, that are open or succeeded, each with its newest run. `runs`: newest
    first; `titles`: the pattern of run-on-safe's titles."""
    out = {}
    for run in runs:
        title = titles.fullmatch(run.get("display_title") or "")
        if title and (run.get("status") in OPEN or run.get("conclusion") == "success"):
            out.setdefault(title.group(2), run.get("html_url"))
    return out


def derive(
    record: dict, source: dict, files: dict[str, bytes], root: Path, runs: list[dict], titles, started: str
):
    """What a succeeded run's problems make of the issue: every problem's state, the campaigns' request (None where no
    problem is executable) and the table the issue is told."""
    from op_census import coverage

    run = read_run(files)
    entries = select(run, coverage.schemas(root), taken_on(runs, titles))
    asked = request(record, source | {"sha256": run["sha256"]}, entries, started)
    states = [{k: v for k, v in e.items() if k != "target"} for e in entries]
    return {"problems": states, "request": asked, "table": table(states, asked)}
