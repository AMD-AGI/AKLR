# SPDX-License-Identifier: MIT
"""The ticket of a daily run that is not PASS: what failed, and the commits since the last green run ranked against it.

A commit scores each class of path it touches once:

    100  a path of what failed. An operator failure (a red line, a metric, an expected operator not served) names
         the kernels and contracts the AKLR-on arm served; a lifecycle failure (hooks, aiter provider, weight
         update) names the hooked functions its errors name.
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
    (re.compile(r"aklr/plugins/sglang/(__init__|hook|weight_epoch)\.py"), "the sglang plugin's start"),
    # the provider's own files, not the op packages under it
    (re.compile(r"aklr/plugins/aiter/provider/[^/]+\.py"), "the aiter provider"),
    (re.compile(r"stack\.json"), "the stack's versions"),
    (re.compile(r"aklr/core/runtime/.*"), "the dispatch runtime"),
    (re.compile(r"benchmarks/rl_e2e/.*"), "the RL run's own code or recipe"),
    (
        re.compile(r"\.github/(workflows/rl-[^/]+\.yaml|scripts/(safe_gpu_job\.py|gpu_job\.sh))"),
        "the RL run's workflow",
    ),
)
RELATED = re.compile(r"aklr/(plugins/(sglang|aiter|compat)|core)/.*")
DOCUMENT = re.compile(r"(^|/)README[^/]*$|\.(md|rst|txt)$")
SCORES = {"failed": 100, "lifecycle": 60, "related": 10}
SINGLE_SUSPECT_LEAD = 40
PR_NUMBER = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)")
HOOKED = re.compile(r"\b(sglang(?:\.\w+)+)")
# the checks of gates/pair_verdict.py on how AKLR lives in the engines; the others are on what its operators did
LIFECYCLE_CHECKS = ("aklr_hooked_and_traced", "weight_epochs", "weight_update_equal", "routing_replay_guard")


class Git:
    def __init__(self, repo: str) -> None:
        self.repo = repo

    def run(self, *args: str, no_match: int = 0) -> str:
        """A git command's output. `no_match` is a second exit code that is no error (git grep's 1)."""
        done = subprocess.run(["git", "-C", self.repo, *args], capture_output=True, text=True)
        if done.returncode not in (0, no_match):
            raise ValueError(f"git {' '.join(args[:3])}...: {done.stderr.strip()[:300]}")
        return done.stdout

    def commits(self, last_green: str, failed: str) -> list[dict]:
        """The commits of last_green..failed on the first-parent line, newest first, each with the paths it
        changed (a merge's against its first parent)."""
        shown = "--format=%x1e%H%x1f%an%x1f%s"
        out = self.run("log", "--first-parent", "-m", "--name-only", shown, f"{last_green}..{failed}")
        commits = []
        for block in out.split("\x1e")[1:]:
            head, _, body = block.partition("\n")
            sha, author, subject = head.split("\x1f")
            number = PR_NUMBER.search(subject)
            commits.append(
                {
                    "sha": sha,
                    "author": author,
                    "subject": subject,
                    "pr": (number[1] or number[2]) if number else None,
                    "paths": sorted({line for line in body.splitlines() if line.strip()}),
                }
            )
        return commits

    def day_before(self, failed: str) -> str:
        """The last first-parent commit made at least 24 hours before the failed one: where the range starts when
        no run was green yet. Empty where the history does not go back that far."""
        made = int(self.run("show", "-s", "--format=%ct", failed))
        return self.run("rev-list", "-1", "--first-parent", f"--before={made - 24 * 3600}", failed).strip()

    def grep(self, sha: str, pattern: str, *pathspecs: str) -> list[str]:
        """The files at a commit a regular expression matches, among the pathspecs."""
        found = self.run("grep", "-l", "-E", pattern, sha, "--", *pathspecs, no_match=1)
        return [line.split(":", 1)[1] for line in found.splitlines()]


def failure_of(stages: dict, served: dict, contracts: list[dict]) -> dict:
    """What a run shows of its failure, from its two stages, what the engines served against the recipe (`served`,
    engine_log.judge_served) and every contract they dispatched."""
    checks, lifecycle, metrics = [], [], []
    sweep, pair = stages["sweep"]["verdict"], stages["e2e"]["verdict"]
    checks += [f"sweep: {problem}" for problem in sweep["problems"][:6]]
    for point, found in sweep["points"].items():
        if found["state"] == "REGRESSION":
            metrics.append(f"rollout tok/s at `{point}`: {found['delta_pct']}% (limit -{found['mde_pct']}%)")
    for name in pair["failed_checks"] if pair else ():
        checks.append(f"e2e: {name}")
        check = pair["checks"][name]
        if name in LIFECYCLE_CHECKS:
            lifecycle += check["problems"]
            continue
        for metric, found in check.get("metrics", {name: check}).items():
            if found.get("status", "FAIL") in ("FAIL", "INCOMPLETE") and "off" in found:
                limit = found.get("limits") or found.get("why")
                metrics.append(f"`{metric}` of {name}: off {found['off']}, on {found['on']} (limit {limit})")
    not_served = served["problems"] if served["state"] != "SERVED" else []
    kinds = [kind for kind, found in (("lifecycle", lifecycle), ("operator", metrics or not_served)) if found]
    return {
        "stages": [name for name, stage in stages.items() if stage["state"] != "PASS"],
        "kinds": kinds or ["unclassified"],
        "checks": checks,
        "lifecycle": lifecycle,
        "metrics": metrics,
        "not_served": not_served,
        "contracts": contracts,
    }


def paths_of(failure: dict, git: Git, failed: str) -> list[tuple[re.Pattern, str]]:
    """Where what the failure names lives at the failed commit: (what matches its paths, why)."""
    places = []
    # any operator the AKLR-on arm ran may have moved the numbers; one it did not run cannot have
    for contract in failure["contracts"] if "operator" in failure["kinds"] else ():
        if not contract["served_points"]:
            continue
        for kernel in contract["kernels"]:
            language, schema = kernel.split(":")[:2]
            places.append(
                (re.compile(f".*/impls/{language}/{re.escape(schema)}/.*"), f"kernel {kernel}, served")
            )
        name = re.escape(contract["contract"])
        declared = rf"""contract_id["']?[[:space:]]*[:=][[:space:]]*["']{name}["']"""
        for path in git.grep(failed, declared, "aklr/*contract.py", "aklr/*.json"):
            package = re.escape(path.partition("/impls/")[0].removesuffix("/contract.py"))
            why = f"code of contract {contract['contract']}"
            places.append((re.compile(f"{package}/(?!impls/).*"), why))
    for route in sorted({name for text in failure["lifecycle"] for name in HOOKED.findall(text)}):
        for path in git.grep(failed, rf"""["']{re.escape(route)}["']""", "aklr/plugins/*.py"):
            places.append((re.compile(re.escape(path)), f"route of {route}"))
    return places


def score(commit: dict, places: list[tuple[re.Pattern, str]], failure: dict) -> dict:
    """A commit's score and why, from the paths it changed."""
    reasons: dict[str, list[str]] = {}
    not_run = False
    for path in commit["paths"]:
        lifecycle = next((label for pattern, label in LIFECYCLE if pattern.fullmatch(path)), None)
        if DOCUMENT.search(path) or not (lifecycle or RELATED.fullmatch(path)):
            continue
        if hit := next((why for pattern, why in places if pattern.fullmatch(path)), None):
            reasons.setdefault("failed", []).append(f"{path}: {hit}")
        elif lifecycle:
            reasons.setdefault("lifecycle", []).append(f"{path}: {lifecycle}")
        elif failure["kinds"] == ["operator"] and "/impls/" in path:
            not_run = True
        else:
            reasons.setdefault("related", []).append(path)
    if not reasons:
        why = "only kernels the AKLR-on arm did not serve" if not_run else "only paths outside the RL path"
        return {**commit, "score": 0, "why": [why]}
    classes = [kind for kind in SCORES if kind in reasons]
    return {
        **commit,
        "score": sum(SCORES[kind] for kind in classes),
        "why": [line for kind in classes for line in reasons[kind][:4]][:4],
    }


def dispatch_command(sha: str) -> str:
    """The daily workflow by hand on one commit."""
    return f"gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main -f ref={sha}"


def ticket(failure: dict, scored: list[dict], span: str, failed: str) -> str:
    """The job summary's text: what failed, the ranked commits, and the command that re-tests one."""
    # newest first and the sort is stable: of two commits with one score, the later is the nearer cause
    suspects = sorted((commit for commit in scored if commit["score"]), key=lambda commit: -commit["score"])
    set_aside = [commit for commit in scored if not commit["score"]]
    served = ", ".join(f"`{c['contract']}`" for c in failure["contracts"] if c["served_points"])
    fallback = ", ".join(
        f"`{c['contract']}` ({'/'.join(c['reasons'])})" for c in failure["contracts"] if c["fallback_points"]
    )
    lines = [
        f"# Daily RL run failed at `{failed[:12]}`",
        "",
        f"- Range: {span}",
        f"- Failed stages: {', '.join(failure['stages']) or 'none'} (kind of failure: {', '.join(failure['kinds'])})",
        *(f"- Failed check: {check}" for check in failure["checks"]),
        *(f"- Lifecycle: {error}" for error in failure["lifecycle"][:6]),
        *(f"- Out of line: {metric}" for metric in failure["metrics"][:6]),
        *(f"- Expected operator: {error}" for error in failure["not_served"][:6]),
        f"- The AKLR-on arm served: {served or 'nothing'}",
        f"- The AKLR-on arm fell back from: {fallback or 'nothing'}",
        "",
        "## Suspects",
        "",
    ]
    lead = suspects[0]["score"] - (suspects[1]["score"] if len(suspects) > 1 else 0) if suspects else 0
    is_single = lead >= SINGLE_SUSPECT_LEAD and suspects[0]["score"] >= SCORES["lifecycle"]
    if is_single:
        top = suspects[0]
        who = f"PR #{top['pr']}" if top["pr"] else f"commit `{top['sha'][:12]}`"
        lines.append(f"**One suspect: {who} by {top['author']}** (score {top['score']}). Notify the author.")
    elif suspects:
        lines.append(
            "**Several candidates, none clearly ahead.** Re-test each from the top, or bisect the range."
        )
    else:
        lines.append(
            "**No commit of the range touches the RL path.** Look at what changed beside AKLR: image, recipe, node."
        )

    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    if suspects:
        lines += [
            "",
            "| score | PR / commit | author | subject | why |",
            "| ---: | :--- | :--- | :--- | :--- |",
        ]
    for commit in suspects:
        number = f"#{commit['pr']} " if commit["pr"] else ""
        why = cell("<br>".join(commit["why"]))
        lines.append(
            f"| {commit['score']} | {number}`{commit['sha'][:10]}` | {commit['author']} | "
            f"{cell(commit['subject'][:80])} | {why} |"
        )
    if set_aside:
        lines += ["", "Set aside:", ""]
    lines += [
        f"- `{commit['sha'][:10]}` {commit['subject'][:80]}: {commit['why'][0]}" for commit in set_aside
    ]
    retest = [commit["sha"] for commit in suspects[: 1 if is_single else 4]] or [failed]
    return "\n".join(
        [
            *lines,
            "",
            "## Re-test one commit",
            "",
            "By hand, by an allowlisted reviewer; a re-test is never published. A fix whose kernels are not measured on "
            "the tested branch yet is served from its own validation run (`-f measured_dir=...`).",
            "",
            "```bash",
            *map(dispatch_command, retest),
            "```",
            "",
        ]
    )


def triage(failure: dict, aklr_root: str, *, last_green: str, failed: str) -> str:
    """The ticket. Without a last green commit the range is the 24 hours before the failed one."""
    git = Git(aklr_root)
    try:
        start = last_green or git.day_before(failed)
        if not start:
            raise ValueError("no green run is on record, and the history does not go back a day")
        commits = git.commits(start, failed)
        places = paths_of(failure, git, failed)
    except ValueError as error:  # the ticket still says what failed
        return ticket(failure, [], f"no commit was ranked: {error}", failed)
    span = f"`{start[:12]}..{failed[:12]}` ({len(commits)} commits)"
    if not last_green:
        span += ", the 24 hours before the failed commit: no green run is on record"
    return ticket(failure, [score(commit, places, failure) for commit in commits], span, failed)
