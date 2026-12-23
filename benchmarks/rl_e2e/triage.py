#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Which commit turned the daily RL run red: the failed run's fingerprint against what each commit since the last
green run changed.

No RL GPU job runs on a pull request, so a red daily run stands for every commit merged since the last green
one. This reads the failed run's summary (rl_e2e/run_track_b.py's track_b_summary.json: its `fingerprint` and
`legs`; a summary whose legs carry their steps' results is read from those), lists the commits of
`<last green>..<failed>` on the tested branch with the paths each changed (git log), and ranks them by how those
paths meet the failure:

    +100  a path of what failed. What the failure names depends on its kind:
            a lifecycle failure (AKLR's hooks or aiter provider not confirmed, the weight update not arriving, G1,
            a run that crashed) names the hooked functions its errors mention and those whose routes fell back:
            the file that declares the route (`@sglang_route("<function>")`) is the path;
            an operator failure (G2, a red line, a gradient that vanished, a metric that is not finite, an
            expected operator not served, a probe target not hit) names the kernels the failed legs' AKLR-on arms
            served, the contracts they are of and the probe's targets. The paths are a named kernel's schema
            directory (`impls/<language>/<schema name>/`) and the code of a named contract's package (its
            contract.py, api, selector: everything of the package outside impls/). A commit that only touches
            kernels no failed leg served is set aside: they did not run.
          Where a contract or a route lives is read from its own declaration at the failed commit (the schema
          files' and contract.py's `contract_id`, the `@sglang_route` string), never from a file that merely
          mentions it: a README naming a contract places nothing.
    +60   a lifecycle file, whatever failed: hook.py, weight_epoch.py, aiter's provider, stack.json, the sglang
          plugin's __init__.py, the dispatch runtime; and the run's own code, recipe and workflow
          (benchmarks/rl_e2e/, .github/workflows/rl-*.yaml, the GPU job scripts), which the tested commit carries
    +10   anything else of the sglang plugin or of AKLR's core
      0   set aside, before anything else is looked at: documentation, tests, the other benchmarks and workflows,
          other plugins (vllm)

Two things a failed run shows are not a commit's doing, and are told apart before anything is ranked: a red line
the AKLR-off control arm crossed too (the recipe's line or the pruned model, not AKLR), and a probe target whose
call could not be built or made before any kernel ran (`PROBE_ERROR` without `kernel_served`: the probe's own
fault). A run that failed of nothing else names no operator, and its ticket says so. A probe target whose kernel
did serve the call and whose call then raised is not among them: a kernel's fault can show exactly so, and the
target's kernel is named, with what was raised in the ticket.

A commit's score is the sum of the classes it touches, each once. One commit well ahead of the rest (at least 60,
and 40 above the next) is the single suspect; otherwise the candidates are listed for a re-test each. The ticket
(--out-md) says what failed, ranks the commits, and gives the commands that re-run the failed legs on one commit:
the daily workflow's manual dispatch (`ref`, never published) and rl_e2e/run_track_b.py itself. A fix that is not on the tested branch yet has no measurement committed for its kernels: its own
validation run's schemas go to the re-test as AKLR's native AKLR_MEASURED_DIR (`--measured-dir
validation-report/schemas`).

    triage.py --summary track_b_summary.json --last-green SHA --failed SHA --repo AKLR_CHECKOUT \\
        [--last-green-summary F] [--out-md ticket.md] [--out-json triage.json]

Exit 0 when a ranking was made (also an empty one), 2 when the inputs do not read. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LIFECYCLE = (
    (re.compile(r"(^|/)hook\.py$"), "hook.py"),
    (re.compile(r"(^|/)weight_epoch\.py$"), "weight_epoch.py"),
    # the provider itself: the files of aiter/provider/, not the op packages under it
    (re.compile(r"(^|/)aiter/provider/[^/]+\.py$"), "aiter provider"),
    (re.compile(r"(^|/)stack\.json$"), "stack.json"),
    (re.compile(r"^aklr/plugins/sglang/__init__\.py$"), "sglang plugin start"),
    (re.compile(r"^aklr/core/runtime/"), "dispatch runtime"),
    # the run's own code, recipe and workflow live in the tested repository: a commit to them changes what is run
    # and what it is held to
    (re.compile(r"^benchmarks/rl_e2e/"), "the RL run's own code or recipe"),
    (
        re.compile(r"^\.github/(workflows/rl-[^/]+\.yaml|scripts/(safe_gpu_job\.py|gpu_job\.sh))$"),
        "the RL run's workflow",
    ),
)
RELATED = re.compile(r"^aklr/(plugins/sglang|plugins/aiter|plugins/compat|core)/")
SET_ASIDE = re.compile(
    r"^(aklr/plugins/vllm/|docs/|tests/|benchmarks/(?!rl_e2e/)|"
    r"\.github/(?!workflows/rl-[^/]+\.yaml$|scripts/(safe_gpu_job\.py|gpu_job\.sh)$))|(^|/)README[^/]*$|\.(md|rst|txt)$"
)
SCORES = {"failed": 100, "lifecycle": 60, "related": 10}
LIFECYCLE_STAGES = {"g1"}
PR_NUMBER = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)")
HOOKED = re.compile(r"\b(sglang(?:\.\w+)+)")


class Git:
    def __init__(self, repo: str) -> None:
        self.repo = repo

    def run(self, *args: str) -> str:
        done = subprocess.run(["git", "-C", self.repo, *args], capture_output=True, text=True)
        if done.returncode:
            raise ValueError(f"git {' '.join(args[:3])}...: {done.stderr.strip()[:300]}")
        return done.stdout

    def commits(self, last_green: str, failed: str) -> list[dict]:
        """The commits of last_green..failed on the first-parent line, newest first, each with the paths it
        changed (a merge's against its first parent)."""
        out = self.run("log", "--first-parent", "-m", "--name-only", "--format=%x1e%H%x1f%an%x1f%ae%x1f%cI%x1f%s",
                       f"{last_green}..{failed}")  # fmt: skip
        commits = []
        for block in out.split("\x1e")[1:]:
            head, _, body = block.partition("\n")
            sha, author, email, date, subject = head.split("\x1f")
            number = PR_NUMBER.search(subject)
            commits.append({
                "sha": sha, "author": author, "email": email, "date": date, "subject": subject,
                "pr": int(number.group(1) or number.group(2)) if number else None,
                "paths": sorted({line for line in body.splitlines() if line.strip()}),
            })  # fmt: skip
        return commits

    def day_before(self, failed: str, hours: int = 24) -> str | None:
        """The last first-parent commit made at least `hours` before the failed one: where the range starts when
        no run was green yet. None where the history does not go back that far."""
        made = int(self.run("show", "-s", "--format=%ct", failed).strip())
        found = self.run(
            "rev-list", "-1", "--first-parent", f"--before={made - hours * 3600}", failed
        ).strip()
        return found or None

    def grep(self, sha: str, pattern: str, *pathspecs: str) -> list[str]:
        """The files of AKLR at a commit a regular expression matches, among the pathspecs."""
        done = subprocess.run(["git", "-C", self.repo, "grep", "-l", "-E", pattern, sha, "--", *pathspecs],
                              capture_output=True, text=True)  # fmt: skip
        return [line.split(":", 1)[1] for line in done.stdout.splitlines() if ":" in line]

    def contract_packages(self, sha: str, contract: str) -> list[str]:
        """The op packages that declare a contract: where a contract.py or a schema file says `contract_id` is it."""
        declared = self.grep(sha, r"""contract_id["']?[[:space:]]*[:=][[:space:]]*["']""" + re.escape(contract) + r"""["']""",
                             "aklr/*contract.py", "aklr/*.json")  # fmt: skip
        return sorted({package_of(path) + "/" for path in declared})

    def route_files(self, sha: str, function: str) -> list[str]:
        """The files that declare a route of a hooked function: its dotted name as a string in AKLR's plugin code."""
        return self.grep(sha, r"""["']""" + re.escape(function) + r"""["']""", "aklr/plugins/*.py")


def package_of(path: str) -> str:
    """The op package a file is of: the directory above impls/, else the file's own."""
    head, found, _ = path.partition("/impls/")
    return head if found else path.rsplit("/", 1)[0]


def leg_served(leg: dict) -> dict[str, set]:
    """{contract: kernels} of what a leg's AKLR-on arm served: a smoke's scheduler, a gate's AKLR-on server."""
    served: dict[str, set] = {}
    for step in leg.get("steps", ()):
        result = step.get("result") or {}
        for line in (result.get("aklr_trace") or {}).get("served") or ():
            served.setdefault(line["contract"], set()).update(line.get("kernel_refs") or ())
        on = result.get("aklr_on") or {}
        for contract in on.get("ops_served") or ():
            served.setdefault(contract, set()).update((on.get("kernels_served") or {}).get(contract) or ())
    return served


def legs_fingerprint(legs: dict[str, dict]) -> dict:
    """What failed, read from the legs of a summary that carries each leg's steps with their results: the stages,
    AKLR's hooks and provider, what the AKLR-on arms served (with their kernels, and which leg served what) and
    fell back from, the metrics out of line, the probe targets that were not hit and what was said of each."""
    failed = {name: leg for name, leg in legs.items() if leg["state"] != "PASS" and leg.get("gating", True)}
    checks, hooks, provider, weight, metrics, not_hit, expected = [], [], [], [], [], [], []
    fallback: dict[str, set] = {}
    routes: dict[str, set] = {}
    by_leg = {name: leg_served(leg) for name, leg in legs.items()}
    for name, leg in legs.items():
        for step in leg.get("steps", ()):
            result = step.get("result") or {}
            for check, passed in (result.get("checks") or {}).items():
                if passed is False and name in failed:
                    checks.append(f"{name}:{check}")
            trace = result.get("aklr_trace") or {}
            for line in trace.get("fallback") or ():
                fallback.setdefault(line["contract"], set()).update(line["reasons"])
            for target, outcomes in (trace.get("routes") or {}).items():
                routes.setdefault(target, set()).update(
                    f"{r}:{why}" for r, whys in outcomes.items() for why in whys
                )
            on = result.get("aklr_on") or {}
            for contract, outcomes in (on.get("op_trace") or {}).items():
                fallback.setdefault(contract, set()).update(outcomes.get("fallback") or ())
            for target, outcomes in (on.get("plugin_trace") or {}).items():
                routes.setdefault(target, set()).update(
                    f"{r}:{why}" for r, whys in outcomes.items() for why in whys
                )
            if name not in failed:
                continue
            if step["kind"] in ("g1", "g2") and on.get("hooks") == 0:
                hooks.append(f"{name}: AKLR hooked no function in the AKLR-on arm")
            for error in result.get("guard_errors") or result.get("served_errors") or ():
                (provider if "AITER PROVIDER" in error else hooks if "applied" in error or "hooks" in error
                 else checks).append(f"{name}: {error}"[:400])  # fmt: skip
            ops = result.get("expected_ops") or {}
            expected += [f"{name}: {problem}"[:400] for problem in [*(ops.get("problems") or ()),
                                                                     *filter(None, [ops.get("problem")])]]  # fmt: skip
            # a run that did not get through its steps shows nothing of the weights or the metrics: it crashed,
            # and `ran` among the failed checks says so
            got_through = (result.get("checks") or {}).get("ran") is not False
            if got_through and (result.get("checks") or {}).get("weight_update_equal") is False:
                weight.append(f"{name}: the trainer's weights did not arrive in the engine tensor for tensor")
            if step["kind"] == "g1" and any(c is False for c in (result.get("checks") or {}).values()):
                weight.append(
                    f"{name}: "
                    + ", ".join(c for c, ok in (result.get("checks") or {}).items() if ok is False)
                )
            for metric, line in (result.get("red_lines") or {}).items():
                if isinstance(line, dict) and line.get("pass") is False and line.get("by_step"):
                    metrics.append(
                        {
                            "leg": name,
                            "metric": metric,
                            "limit": line.get("limit"),
                            "by_step": line.get("by_step"),
                        }
                    )
            if got_through and (result.get("checks") or {}).get("grad_norm") is False:
                metrics.append({"leg": name, "metric": "train/grad_norm", "limit": "finite and above 0",
                                "by_step": result.get("grad_norm")})  # fmt: skip
            for odd in (result.get("not_finite") or ())[:8]:
                metrics.append({"leg": name, "metric": odd.get("metric"), "limit": "finite",
                                "by_step": {str(odd.get("index")): odd.get("value")}, "record": odd.get("record")})  # fmt: skip
            for target in result.get("not_hit") or ():
                if target.get("kind") in ("mandatory", "committed"):
                    not_hit.append({"leg": name, **{k: target.get(k) for k in ("contract_id", "scenario", "outcome", "reason",
                                                                              "kernel_served", "served_kernel")},
                                    "error": (target.get("error") or target.get("explanation") or "")[:600] or None})  # fmt: skip
            if result.get("sglang_entry_unavailable"):
                hooks.append(f"{name}: {result['sglang_entry_unavailable']}"[:400])

    def merged(names) -> list[dict]:
        contracts: dict[str, set] = {}
        for name in names:
            for contract, kernels in by_leg[name].items():
                contracts.setdefault(contract, set()).update(kernels)
        return [{"contract": c, "kernel_refs": sorted(k)} for c, k in sorted(contracts.items())]

    return {
        "failed_legs": sorted(failed),
        "failed_stages": sorted({leg["kind"] for leg in failed.values()}),
        "failed_checks": sorted(set(checks)),
        "hook_errors": hooks,
        "provider_errors": provider,
        "expected_ops_errors": expected,
        "weight_update_errors": weight,
        "metrics_out_of_line": metrics,
        "probe_not_hit": not_hit,
        "served": merged(legs),
        # what the legs that failed ran themselves: a number that moved in one leg is not another leg's operator's
        "served_by_failed_legs": merged(failed),
        "served_by_leg": {
            name: [{"contract": c, "kernel_refs": sorted(k)} for c, k in sorted(served.items())]
            for name, served in by_leg.items()
            if served
        },  # fmt: skip
        "fallback": [{"contract": c, "reasons": sorted(r)} for c, r in sorted(fallback.items())],
        "routes": {t: sorted(o) for t, o in sorted(routes.items())},
    }


def failure_of(summary: dict) -> dict:
    """The failed run's fingerprint as triage reads it: its kind, and what it names."""
    legs = summary.get("legs") or {}
    print_ = summary.get("fingerprint") or {}
    if legs and all("steps" in leg and "state" in leg for leg in legs.values()):
        # the legs' own results, read as this version reads them: a summary written by an earlier one carries
        # less in its fingerprint than its legs say
        print_ = legs_fingerprint(legs)
    stages = set(print_.get("failed_stages") or ())
    lifecycle_errors = [*(print_.get("hook_errors") or ()), *(print_.get("provider_errors") or ()),
                        *(print_.get("weight_update_errors") or ())]  # fmt: skip
    crashed = [name for name in print_.get("failed_legs") or ()
               if (legs.get(name) or {}).get("state") in ("ERROR", "TIMEOUT", "SKIPPED")
               or any(check.endswith(":ran") for check in print_.get("failed_checks") or () if check.startswith(name + ":"))]  # fmt: skip
    is_lifecycle = bool(lifecycle_errors or crashed or stages & LIFECYCLE_STAGES)
    # a line the AKLR-off control crossed too is the recipe's or the model's to answer for, not a commit's
    metrics, with_control = [], []
    for metric in print_.get("metrics_out_of_line") or ():
        against = (((legs.get(metric.get("leg")) or {}).get("vs_control") or {}).get("metrics") or {}).get(
            metric.get("metric")
        ) or {}
        (with_control if against.get("crossed_by_control_too") else metrics).append(metric)
    g2_failed = any((legs.get(name) or {}).get("kind") in ("g2", "g2_probe") and any(
        step.get("kind") == "g2" and step.get("state") != "PASS" for step in (legs.get(name) or {}).get("steps") or ())
        for name in print_.get("failed_legs") or ())  # fmt: skip
    expected = print_.get("expected_ops_errors") or []
    numeric = bool(metrics) or bool(expected) or g2_failed or ("g2" in stages and not legs)

    def kernel_ran(target: dict) -> bool:
        # the probe says so itself; a summary from before it did says it in the error's first words
        return bool(target.get("kernel_served")) or str(target.get("error") or "").startswith(
            "the target's kernel served"
        )

    # a target the probe could not call before any kernel ran says nothing of the target; one whose kernel
    # served the call and whose call then raised may be the kernel's fault
    probe_errors = [
        t
        for t in print_.get("probe_not_hit") or ()
        if t.get("outcome") == "PROBE_ERROR" and not kernel_ran(t)
    ]
    not_hit = [
        t for t in print_.get("probe_not_hit") or () if t.get("outcome") != "PROBE_ERROR" or kernel_ran(t)
    ]
    # what the failed legs ran themselves, where the summary tells the legs apart
    served = (
        print_["served_by_failed_legs"] if "served_by_failed_legs" in print_ else print_.get("served") or []
    )
    everything_served = print_.get("served") or served
    routes = print_.get("routes") or {}
    named_routes = sorted({m for text in lifecycle_errors for m in HOOKED.findall(text)}
                          | {target for target, outcomes in routes.items()
                             if is_lifecycle and any(o.startswith("fallback") for o in outcomes)})  # fmt: skip
    contracts = {target["contract_id"] for target in not_hit if target.get("contract_id")}
    # a probe target's schema is named by its scenario; the kernel it was served by, where the probe says it
    scenarios = sorted({target["scenario"] for target in not_hit if target.get("scenario")})
    kernels: set[str] = {target["served_kernel"] for target in not_hit if target.get("served_kernel")}
    if numeric:
        # any operator the AKLR-on arms ran may have moved the numbers; one they did not run cannot have
        contracts |= {line["contract"] for line in served}
        kernels |= {ref for line in served for ref in line.get("kernel_refs") or ()}
    kinds = [kind for kind, on in (("lifecycle", is_lifecycle), ("operator", numeric or bool(not_hit))) if on]
    if not kinds and (with_control or probe_errors):
        kinds = ["not_a_commit"]
    return {
        "kinds": kinds or ["unclassified"],
        "crossed_by_control_too": with_control,
        "probe_errors": probe_errors,
        "failed_legs": print_.get("failed_legs") or summary.get("failed_legs") or [],
        "failed_stages": sorted(stages),
        "failed_checks": print_.get("failed_checks") or [],
        "lifecycle_errors": lifecycle_errors,
        "crashed_legs": crashed,
        "metrics_out_of_line": metrics,
        "probe_not_hit": not_hit,
        "expected_ops_errors": expected,
        "named_scenarios": scenarios,
        "served": served,
        "served_by_all_legs": everything_served,
        "fallback": print_.get("fallback") or [],
        "named_routes": named_routes,
        "named_contracts": sorted(contracts),
        "named_kernels": sorted(kernels),
        "served_contracts": sorted({line["contract"] for line in served}),
    }


def failed_paths(failure: dict, git: Git | None, failed_sha: str) -> list[dict]:
    """Where what the failure names lives in AKLR at the failed commit: [{kind, at, why}].

    kind `kernel`: `at` is a fragment of a schema directory's path (impls/<language>/<schema name>/);
    kind `scenario`: `at` is the end of one (/<schema name>/), under any language: a probe target's schema;
    kind `code`: `at` is an op package, and stands for its files outside impls/;
    kind `file`: `at` is a file."""
    places: list[dict] = []
    for ref in failure["named_kernels"]:
        language, name = (ref.split(":") + ["", ""])[:2]
        if language and name:
            places.append(
                {
                    "kind": "kernel",
                    "at": f"/impls/{language}/{name}/",
                    "why": f"kernel {ref}, served by a failed leg's AKLR-on arm",
                }
            )
    for scenario in failure.get("named_scenarios") or ():
        places.append(
            {
                "kind": "scenario",
                "at": f"/{scenario}/",
                "why": f"the schema of a probe target that was not hit ({scenario})",
            }
        )
    if git is None:
        return places
    for contract in failure["named_contracts"]:
        for package in git.contract_packages(failed_sha, contract):
            places.append({"kind": "code", "at": package, "why": f"code of contract {contract}"})
    for route in failure["named_routes"]:
        for file in git.route_files(failed_sha, route):
            places.append({"kind": "file", "at": file, "why": f"route of {route}"})
    return places


def place_of(path: str, places: list[dict]) -> str | None:
    """Why a changed path is one of the failure's, or None."""
    for place in places:
        kind, at = place["kind"], place["at"]
        if ((kind == "kernel" and at in path)
                or (kind == "scenario" and "/impls/" in path and at in path)
                or (kind == "code" and path.startswith(at) and "/impls/" not in path)
                or (kind == "file" and path == at)):  # fmt: skip
            return place["why"]
    return None


def score_commit(commit: dict, places: list[dict], is_operator_only: bool) -> dict:
    """A commit's score and why, from the paths it changed."""
    reasons: dict[str, list[str]] = {}
    unserved_ops = []
    for path in commit["paths"]:
        # a document, a test or another plugin's file is not what an engine runs, whatever it mentions
        if SET_ASIDE.search(path):
            continue
        hit = place_of(path, places)
        if hit:
            reasons.setdefault("failed", []).append(f"{path}: {hit}")
            continue
        lifecycle = next((label for pattern, label in LIFECYCLE if pattern.search(path)), None)
        if lifecycle:
            reasons.setdefault("lifecycle", []).append(f"{path}: {lifecycle}")
            continue
        if not RELATED.search(path):
            continue
        if is_operator_only and "/impls/" in path:
            # a kernel's schema that is none of the failure's: no failed leg served it
            unserved_ops.append(path)
            continue
        reasons.setdefault("related", []).append(path)
    score = sum(SCORES[kind] for kind in reasons)
    note = None
    if not score:
        note = ("only kernels no failed leg's AKLR-on arm served: they did not run" if unserved_ops else
                "only paths outside the RL path (other plugins, docs, tests)" if commit["paths"] else "no path changed")  # fmt: skip
    return {**{k: commit[k] for k in ("sha", "pr", "author", "email", "date", "subject")}, "score": score,
            "classes": sorted(reasons, key=lambda kind: -SCORES[kind]),
            "why": [line for kind in sorted(reasons, key=lambda kind: -SCORES[kind]) for line in reasons[kind][:4]],
            "paths_changed": len(commit["paths"]), **({"set_aside": note} if note else {})}  # fmt: skip


def rank(failure: dict, commits: list[dict], git: Git | None, failed_sha: str) -> dict:
    places = failed_paths(failure, git, failed_sha)
    is_operator_only = failure["kinds"] == ["operator"]
    scored = [score_commit(commit, places, is_operator_only) for commit in commits]
    # git log is newest first: of two commits with one score, the later one is the nearer cause
    suspects = sorted((c for c in scored if c["score"] > 0), key=lambda c: -c["score"])
    for place, suspect in enumerate(suspects, 1):
        suspect["rank"] = place
    top, runner_up = (suspects + [None, None])[:2]
    if failure["kinds"] == ["not_a_commit"]:
        # nothing the run shows is a commit's doing: the range is listed, and nobody is named
        for suspect in suspects:
            suspect["note"] = "not ranked as a cause: the failure is the recipe's line or the probe's own"
        verdict = "not_a_commit"
    elif top is None:
        verdict = "no_suspect_in_range"
    elif top["score"] >= SCORES["lifecycle"] and (
        runner_up is None or top["score"] - runner_up["score"] >= 40
    ):
        verdict = "single_suspect"
    else:
        verdict = "multiple_candidates"
    return {"verdict": verdict, "suspects": suspects, "set_aside": [c for c in scored if c["score"] == 0],
            "paths_of_the_failure": places}  # fmt: skip


def environment_changes(green: dict | None, red: dict) -> list[str]:
    """What differs between the last green run and the failed one beside AKLR's commit."""
    if not green:
        return []
    return [f"{key}: {green.get(key)!r} -> {red.get(key)!r}" for key in ("image", "bench_sha", "aiter_mode", "config",
                                                                         "measured_dir", "node", "gpu_layout")
            if green.get(key) != red.get(key)]  # fmt: skip


def retest_commands(
    summary: dict, failure: dict, sha: str, pr: int | None, *, slug: str, workflow: str
) -> list[str]:
    name = str(summary.get("track", "A")).upper()
    # what the engines served is judged on the timed arm's own trace; a failed pair is re-run with the traced
    # evidence run beside it, for the full trace and the profiler window
    stages = "sweep,e2e,evidence" if "e2e" in failure["failed_legs"] else "sweep,e2e"
    commands = [
        "# 1. the daily workflow, by hand, on this commit (a re-test of one commit is never published to the site)",
        f"gh workflow run {workflow} --repo {slug} --ref main -f ref={sha} -f stages={stages}",
    ]
    if pr is not None:
        commands.append(f"#    (the commit of pull request #{pr})")
    mode = summary.get("aiter_mode") or "image"
    if name == "B":
        return [
            *commands,
            "# 2. or the failed stages by hand, in the Miles image on one 8-GPU node with the AKLR checkout at the",
            "# commit (never published: --no-publish)",
            f"python3 benchmarks/rl_e2e/run_track_b.py run --model-id {summary.get('model_id') or '<model id>'} --stages {stages} --no-publish \\",
            f'    --aklr-root "$AKLR" --aklr-sha {sha} --aiter-mode {mode} --out <results dir> --local <node-local dir>',
            "# a fix whose kernels are not measured on the tested branch yet: validate it first and hand the run that",
            "# validation's schemas as AKLR's own AKLR_MEASURED_DIR",
            f'#   (cd "$AKLR" && git checkout {sha} && python -m aklr validate ...)   # -> validation-report/',
            '#   python3 benchmarks/rl_e2e/run_track_b.py run ... (as above) --measured-dir "$AKLR"/validation-report/schemas',
        ]
    return [*commands, f"# 2. Track {name} has no command-line entry of its own: re-run it through 1"]


def ticket(summary: dict, failure: dict, ranking: dict, *, last_green: str, failed: str, slug: str, workflow: str,
           environment: list[str]) -> str:  # fmt: skip
    lines = [
        f"# Daily RL CI Track {summary.get('track', 'A')} failed at `{failed[:12]}`",
        "",
        f"- Range: `{last_green[:12]}..{failed[:12]}` ({len(ranking['suspects']) + len(ranking['set_aside'])} commits)"
        f"; layout `{summary.get('gpu_layout')}`, aiter mode `{summary.get('aiter_mode')}`, node `{summary.get('node')}`",
        f"- Failed legs: {', '.join(f'`{leg}`' for leg in failure['failed_legs']) or 'none named'}"
        f" (kind of failure: {', '.join(failure['kinds'])})",
    ]
    if failure["failed_checks"]:
        lines.append(f"- Failed checks: {', '.join(f'`{check}`' for check in failure['failed_checks'][:12])}")
    for error in failure["lifecycle_errors"][:6]:
        lines.append(f"- Lifecycle: {error}")
    for metric in failure["metrics_out_of_line"][:6]:
        lines.append(
            f"- Out of line: `{metric['metric']}` in `{metric['leg']}`: {metric['by_step']} (limit {metric['limit']})"
        )
    for metric in failure["crossed_by_control_too"][:6]:
        lines.append(f"- Out of line with AKLR off too: `{metric['metric']}` in `{metric['leg']}`: {metric['by_step']} "
                     f"(limit {metric['limit']}). The control arm crossed the same line: the recipe's line or the "
                     "model, not AKLR")  # fmt: skip
    for target in failure["probe_errors"][:6]:
        lines.append(f"- Probe could not make the call: `{target.get('contract_id')}` {target.get('scenario')} "
                     "(`PROBE_ERROR`: the probe's fault, not the target's)")  # fmt: skip
    for target in failure["probe_not_hit"][:6]:
        said = target.get("reason") or (target.get("error") or "")[:300]
        lines.append(f"- Probe: `{target.get('contract_id')}` {target.get('scenario')}: {target.get('outcome')} "
                     f"({said})")  # fmt: skip
    for error in failure["expected_ops_errors"][:6]:
        lines.append(f"- Expected operator: {error}")
    served = ", ".join(f"`{line['contract']}`" for line in failure["served"]) or "nothing"
    fallback = (
        ", ".join(f"`{line['contract']}` ({'/'.join(line['reasons'])})" for line in failure["fallback"])
        or "nothing"
    )
    lines += [f"- The AKLR-on arms served: {served}", f"- The AKLR-on arms fell back from: {fallback}"]
    for change in environment:
        lines.append(f"- Changed beside AKLR since the last green run: {change}")
    lines += ["", "## Suspects", ""]
    if ranking["verdict"] == "single_suspect":
        top = ranking["suspects"][0]
        who = f"PR #{top['pr']}" if top["pr"] else f"commit `{top['sha'][:12]}`"
        lines.append(f"**One suspect: {who} by {top['author']}** (score {top['score']}). Notify the author; "
                     "the commands below re-run the failed legs on it.")  # fmt: skip
    elif ranking["verdict"] == "multiple_candidates":
        lines.append("**Several candidates, none clearly ahead.** Re-run the failed legs on each from the top, or "
                     "bisect the range with the first command.")  # fmt: skip
    elif ranking["verdict"] == "not_a_commit":
        lines.append("**No commit is named.** What failed is a red line the AKLR-off control arm crossed as well, or "
                     "a probe call that could not be made: the recipe's line and the probe are this repository's to "
                     "fix. The commits of the range that touch the RL path are listed for the record.")  # fmt: skip
    else:
        lines.append("**No commit of the range touches the RL path.** Look at what changed beside AKLR (image, "
                     "recipe, node), listed above where the last green run's summary was given.")  # fmt: skip
    if ranking["suspects"]:
        lines += [
            "",
            "| # | score | PR / commit | author | subject | why |",
            "| ---: | ---: | :--- | :--- | :--- | :--- |",
        ]
        for suspect in ranking["suspects"]:
            what = (
                f"#{suspect['pr']} `{suspect['sha'][:10]}`" if suspect["pr"] else f"`{suspect['sha'][:10]}`"
            )
            why = "<br>".join(suspect["why"][:4]).replace("|", "\\|")
            lines.append(f"| {suspect['rank']} | {suspect['score']} | {what} | {suspect['author']} | "
                         f"{suspect['subject'][:80].replace('|', '/')} | {why} |")  # fmt: skip
    if ranking["set_aside"]:
        lines += ["", "Set aside:", ""]
        for commit in ranking["set_aside"]:
            number = f" (#{commit['pr']})" if commit["pr"] else ""
            lines.append(f"- `{commit['sha'][:10]}`{number} {commit['subject'][:80]}: {commit['set_aside']}")
    first = ranking["suspects"][0] if ranking["suspects"] else {"sha": failed, "pr": None}
    lines += ["", "## Re-test one commit", "",
              f"`{first['sha'][:12]}`" + (f" (PR #{first['pr']})" if first.get("pr") else "") + ":", "",
              "```bash", *retest_commands(summary, failure, first["sha"], first.get("pr"), slug=slug, workflow=workflow),
              "```", ""]  # fmt: skip
    others = ranking["suspects"][1:4] if ranking["verdict"] == "multiple_candidates" else []
    if others:
        lines += ["The next candidates, the same way:", "", "```bash"]
        lines += [retest_commands(summary, failure, other["sha"], other.get("pr"), slug=slug, workflow=workflow)[1]
                  for other in others]  # fmt: skip
        lines += ["```", ""]
    return "\n".join(lines).rstrip() + "\n"


def triage(summary: dict, commits: list[dict], *, git: Git | None, last_green: str, failed: str,
           green_summary: dict | None = None, slug: str = "AMD-AGI/AKLR", workflow: str = "rl-daily-ci.yaml") -> dict:  # fmt: skip
    failure = failure_of(summary)
    ranking = rank(failure, commits, git, failed)
    environment = environment_changes(green_summary, summary)
    return {
        "track": summary.get("track"),
        "last_green_sha": last_green,
        "failed_sha": failed,
        "failure": failure,
        **ranking,
        "environment_changes": environment,
        "ticket_md": ticket(
            summary,
            failure,
            ranking,
            last_green=last_green,
            failed=failed,
            slug=slug,
            workflow=workflow,
            environment=environment,
        ),  # fmt: skip
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--summary", required=True, help="the failed run's summary (track_b_summary.json)")
    parser.add_argument("--last-green", required=True, help="the commit of the last green run")
    parser.add_argument("--failed", required=True, help="the commit of the failed run")
    parser.add_argument("--repo", required=True, help="an AKLR checkout that holds both commits")
    parser.add_argument("--last-green-summary", help="the last green run's summary: what changed beside AKLR")
    parser.add_argument("--repo-slug", default="AMD-AGI/AKLR")
    parser.add_argument("--workflow", default="rl-daily-ci.yaml")
    parser.add_argument("--out-md")
    parser.add_argument("--out-json")
    args = parser.parse_args(argv)
    try:
        summary = json.loads(Path(args.summary).read_text())
        green = json.loads(Path(args.last_green_summary).read_text()) if args.last_green_summary else None
        git = Git(args.repo)
        last_green, failed = (
            git.run("rev-parse", f"{sha}^{{commit}}").strip() for sha in (args.last_green, args.failed)
        )
        commits = git.commits(last_green, failed)
    except (OSError, ValueError) as e:
        print(f"triage: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    result = triage(summary, commits, git=git, last_green=last_green, failed=failed, green_summary=green,
                    slug=args.repo_slug, workflow=args.workflow)  # fmt: skip
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(result["ticket_md"])
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"triage": result["verdict"], "kinds": result["failure"]["kinds"],
                      "suspects": [{k: s[k] for k in ("rank", "score", "pr", "sha", "subject")} for s in result["suspects"][:5]],
                      "set_aside": len(result["set_aside"])}))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
