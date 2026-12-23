# SPDX-License-Identifier: MIT
"""Rank the commits since the last green daily run against what a red one shows, and write its ticket.

run_track_b.py calls it for every run that is not PASS. A commit scores each class of path it touches once:

    100  a path of what failed. An operator failure (a red line, a metric, an expected operator not served) names
         the kernels and contracts the AKLR-on arm served; a lifecycle failure (hooks, aiter provider, weight
         update) names the hooked functions of its errors and of the routes that fell back.
     60  a file every run goes through: hooks, weight epoch, aiter provider, dispatch runtime, this bench itself.
     10  anything else of the sglang and aiter plugins or of AKLR's core.
      0  documentation, tests, other benchmarks, other plugins, a kernel the failed run did not serve.

Where a contract or a route lives is read from its own declaration at the failed commit: a file that only mentions
one places nothing. One commit far enough ahead is the single suspect; otherwise the candidates are listed.
"""

from __future__ import annotations

import re
import subprocess

LIFECYCLE = (
    (re.compile(r"(^|/)hook\.py$"), "hook.py"),
    (re.compile(r"(^|/)weight_epoch\.py$"), "weight_epoch.py"),
    # The provider's own files, not the op packages under it.
    (re.compile(r"(^|/)aiter/provider/[^/]+\.py$"), "aiter provider"),
    (re.compile(r"(^|/)stack\.json$"), "stack.json"),
    (re.compile(r"^aklr/plugins/sglang/__init__\.py$"), "sglang plugin start"),
    (re.compile(r"^aklr/core/runtime/"), "dispatch runtime"),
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
SINGLE_SUSPECT_LEAD = 40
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

    def day_before(self, failed: str) -> str | None:
        """The last first-parent commit made at least 24 hours before the failed one: where the range starts when
        no run was green yet. None where the history does not go back that far."""
        made = int(self.run("show", "-s", "--format=%ct", failed).strip())
        before = f"--before={made - 24 * 3600}"
        return self.run("rev-list", "-1", "--first-parent", before, failed).strip() or None

    def grep(self, sha: str, pattern: str, *pathspecs: str) -> list[str]:
        """The files at a commit a regular expression matches, among the pathspecs."""
        done = subprocess.run(["git", "-C", self.repo, "grep", "-l", "-E", pattern, sha, "--", *pathspecs],
                              capture_output=True, text=True)  # fmt: skip
        if done.returncode > 1:  # 1: no match
            raise ValueError(f"git grep at {sha[:12]}: {done.stderr.strip()[:300]}")
        return [line.split(":", 1)[1] for line in done.stdout.splitlines()]

    def contract_packages(self, sha: str, contract: str) -> list[str]:
        """The op packages that declare a contract, in contract.py or in a schema file."""
        declared = self.grep(sha, r"""contract_id["']?[[:space:]]*[:=][[:space:]]*["']""" + re.escape(contract) + r"""["']""",
                             "aklr/*contract.py", "aklr/*.json")  # fmt: skip
        return sorted({package_of(path) + "/" for path in declared})

    def route_files(self, sha: str, function: str) -> list[str]:
        """The plugin files that hold a hooked function's dotted name as a string."""
        return self.grep(sha, r"""["']""" + re.escape(function) + r"""["']""", "aklr/plugins/*.py")


def package_of(path: str) -> str:
    """The op package a file is of: the directory above impls/, else the file's own."""
    head, found, _ = path.partition("/impls/")
    return head if found else path.rsplit("/", 1)[0]


def failure_of(summary: dict) -> dict:
    """What a run's fingerprint (run_track_b.fingerprint) says failed: its kinds, and what each names."""
    prints = summary["fingerprint"]
    lifecycle = [*prints["hook_errors"], *prints["provider_errors"], *prints["weight_update_errors"]]
    operator = bool(prints["metrics_out_of_line"] or prints["expected_ops_errors"])
    routes = {m for text in lifecycle for m in HOOKED.findall(text)}
    if lifecycle:
        routes |= {
            target
            for target, outcomes in prints["routes"].items()
            if any(o.startswith("fallback") for o in outcomes)
        }
    # Any operator the AKLR-on arm ran may have moved the numbers; one it did not run cannot have.
    named = prints["served"] if operator else []
    kinds = [kind for kind, found in (("lifecycle", lifecycle), ("operator", operator)) if found]
    return {
        "kinds": kinds or ["unclassified"],
        "lifecycle_errors": lifecycle,
        "named_routes": sorted(routes),
        "named_contracts": sorted({line["contract"] for line in named}),
        "named_kernels": sorted({ref for line in named for ref in line["kernel_refs"]}),
        **{k: prints[k] for k in ("failed_legs", "failed_checks", "metrics_out_of_line", "expected_ops_errors",
                                  "served", "fallback")},
    }  # fmt: skip


def failed_paths(failure: dict, git: Git | None, failed_sha: str) -> list[dict]:
    """Where what the failure names lives at the failed commit: [{kind, at, why}].

    kind `kernel`: `at` is a fragment of a schema directory's path (/impls/<language>/<schema name>/);
    kind `code`: `at` is an op package, and stands for its files outside impls/;
    kind `file`: `at` is a file."""
    places = []
    for ref in failure["named_kernels"]:
        language, name = ref.split(":")[:2]
        places.append(
            {"kind": "kernel", "at": f"/impls/{language}/{name}/", "why": f"kernel {ref}, served by the AKLR-on arm"}
        )  # fmt: skip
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
        if (
            (kind == "kernel" and at in path)
            or (kind == "code" and path.startswith(at) and "/impls/" not in path)
            or (kind == "file" and path == at)
        ):
            return place["why"]
    return None


def score_commit(commit: dict, places: list[dict], is_operator_only: bool) -> dict:
    """A commit's score and why, from the paths it changed."""
    reasons: dict[str, list[str]] = {}
    unserved = False
    for path in commit["paths"]:
        if SET_ASIDE.search(path):
            continue
        if hit := place_of(path, places):
            reasons.setdefault("failed", []).append(f"{path}: {hit}")
        elif lifecycle := next((label for pattern, label in LIFECYCLE if pattern.search(path)), None):
            reasons.setdefault("lifecycle", []).append(f"{path}: {lifecycle}")
        elif RELATED.search(path):
            if is_operator_only and "/impls/" in path:
                unserved = True
            else:
                reasons.setdefault("related", []).append(path)
    classes = sorted(reasons, key=lambda kind: -SCORES[kind])
    scored = {
        **{k: commit[k] for k in ("sha", "pr", "author", "email", "date", "subject")},
        "score": sum(SCORES[kind] for kind in reasons),
        "classes": classes,
        "why": [line for kind in classes for line in reasons[kind][:4]],
        "paths_changed": len(commit["paths"]),
    }
    if not reasons:
        scored["set_aside"] = (
            "only kernels the AKLR-on arm did not serve: they did not run"
            if unserved
            else "only paths outside the RL path (other plugins, docs, tests)"
        )
    return scored


def rank(failure: dict, commits: list[dict], git: Git | None, failed_sha: str) -> dict:
    places = failed_paths(failure, git, failed_sha)
    scored = [score_commit(commit, places, failure["kinds"] == ["operator"]) for commit in commits]
    # The commits come newest first, and the sort is stable: of two with one score, the later is the nearer cause.
    suspects = sorted((c for c in scored if c["score"]), key=lambda c: -c["score"])
    for place, suspect in enumerate(suspects, 1):
        suspect["rank"] = place
    if not suspects:
        verdict = "no_suspect_in_range"
    else:
        lead = suspects[0]["score"] - (suspects[1]["score"] if len(suspects) > 1 else 0)
        ahead = suspects[0]["score"] >= SCORES["lifecycle"] and lead >= SINGLE_SUSPECT_LEAD
        verdict = "single_suspect" if ahead else "multiple_candidates"
    return {
        "verdict": verdict,
        "suspects": suspects,
        "set_aside": [c for c in scored if not c["score"]],
        "paths_of_the_failure": places,
    }


def dispatch_command(failed_legs: list[str], sha: str) -> str:
    """The daily workflow by hand on one commit; a failed pair with the traced evidence run beside it."""
    stages = "sweep,e2e,evidence" if "e2e" in failed_legs else "sweep,e2e"
    return f"gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main -f ref={sha} -f stages={stages}"


def ticket(summary: dict, failure: dict, ranking: dict, *, last_green: str, failed: str) -> str:
    """The job summary's text: what failed, the ranked commits, and the command that re-tests one."""
    suspects, set_aside = ranking["suspects"], ranking["set_aside"]
    legs = ", ".join(f"`{leg}`" for leg in failure["failed_legs"]) or "none named"
    served = ", ".join(f"`{line['contract']}`" for line in failure["served"]) or "nothing"
    fallback = ", ".join(
        f"`{line['contract']}` ({'/'.join(line['reasons'])})" for line in failure["fallback"]
    )
    lines = [
        f"# Daily RL run failed at `{failed[:12]}`",
        "",
        f"- Range: `{last_green[:12]}..{failed[:12]}` ({len(suspects) + len(set_aside)} commits); aiter mode "
        f"`{summary.get('aiter_mode')}`, node `{summary.get('node')}`",
        f"- Failed legs: {legs} (kind of failure: {', '.join(failure['kinds'])})",
    ]
    if failure["failed_checks"]:
        lines.append(f"- Failed checks: {', '.join(f'`{check}`' for check in failure['failed_checks'][:12])}")
    lines += [f"- Lifecycle: {error}" for error in failure["lifecycle_errors"][:6]]
    lines += [
        f"- Out of line: `{metric['metric']}` in `{metric['leg']}`: {metric['by_step']} (limit {metric['limit']})"
        for metric in failure["metrics_out_of_line"][:6]
    ]
    lines += [f"- Expected operator: {error}" for error in failure["expected_ops_errors"][:6]]
    lines += [
        f"- The AKLR-on arm served: {served}",
        f"- The AKLR-on arm fell back from: {fallback or 'nothing'}",
        "",
        "## Suspects",
        "",
    ]
    if ranking["verdict"] == "single_suspect":
        top = suspects[0]
        who = f"PR #{top['pr']}" if top["pr"] else f"commit `{top['sha'][:12]}`"
        lines.append(f"**One suspect: {who} by {top['author']}** (score {top['score']}). Notify the author.")
    elif ranking["verdict"] == "multiple_candidates":
        lines.append(
            "**Several candidates, none clearly ahead.** Re-test each from the top, or bisect the range."
        )
    else:
        lines.append(
            "**No commit of the range touches the RL path.** Look at what changed beside AKLR: image, recipe, node."
        )
    if suspects:
        lines += [
            "",
            "| # | score | PR / commit | author | subject | why |",
            "| ---: | ---: | :--- | :--- | :--- | :--- |",
        ]
    for suspect in suspects:
        number = f"#{suspect['pr']} " if suspect["pr"] else ""
        why = "<br>".join(suspect["why"][:4]).replace("|", "\\|")
        subject = suspect["subject"][:80].replace("|", "/")
        lines.append(f"| {suspect['rank']} | {suspect['score']} | {number}`{suspect['sha'][:10]}` | {suspect['author']} | "
                     f"{subject} | {why} |")  # fmt: skip
    if set_aside:
        lines += ["", "Set aside:", ""]
    for commit in set_aside:
        number = f" (#{commit['pr']})" if commit["pr"] else ""
        lines.append(f"- `{commit['sha'][:10]}`{number} {commit['subject'][:80]}: {commit['set_aside']}")
    retest = [suspect["sha"] for suspect in suspects] or [failed]
    if ranking["verdict"] == "single_suspect":
        retest = retest[:1]
    lines += [
        "",
        "## Re-test one commit",
        "",
        "By hand, by an allowlisted reviewer; a re-test is never published. A fix whose kernels are not measured on "
        "the tested branch yet is served from its own validation run (`-f measured_dir=...`).",
        "",
        "```bash",
        *(dispatch_command(failure["failed_legs"], sha) for sha in retest[:4]),
        "```",
    ]
    return "\n".join(lines) + "\n"


def triage(summary: dict, commits: list[dict], *, git: Git | None, last_green: str, failed: str) -> dict:
    """The failure, the ranked commits and the ticket of a run that is not PASS."""
    failure = failure_of(summary)
    ranking = rank(failure, commits, git, failed)
    return {
        "last_green_sha": last_green,
        "failed_sha": failed,
        "failure": failure,
        **ranking,
        "ticket_md": ticket(summary, failure, ranking, last_green=last_green, failed=failed),
    }
