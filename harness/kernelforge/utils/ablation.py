# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-ablate: what each kept round is worth, timed in pairs beside the kept version before it.

The best kernel is first timed beside itself; the spread that gives, and no less than the loop's own margin, is the
noise floor. A round pays when it beats the version before it by more than the floor, hurts when it loses by more,
and is within noise otherwise.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from kernelforge.utils.campaign import Campaign, write_atomic
from kernelforge.utils.gpu import GpuChoice
from kernelforge.utils.timing import (
    TimingError,
    checkout_tree,
    git,
    load_anchor,
    mean_case_speedup,
    time_pairs,
)

ABLATION_JSON, ABLATION_MD = "ablation.json", "ablation.md"
MIN_FLOOR = 0.02


class AblationError(RuntimeError):
    """The campaign cannot be ablated as it stands."""


def verdict(step: dict) -> str:
    return step.get("verdict") or "skipped"


def _changed_lines(workspace: Path, before: str, after: str) -> int:
    total = 0
    for line in git(workspace, "diff", "--numstat", before, after).splitlines():
        added, removed, *_ = line.split("\t")
        total += int(added) + int(removed) if added.isdigit() and removed.isdigit() else 0
    return total


def ablate(
    workspace: str | Path,
    *,
    pairs: int,
    null_pairs: int,
    max_hours: float,
    gpus: tuple[str, ...],
    timeout_sec: int,
) -> dict:
    campaign = Campaign(workspace)
    with campaign.lock():
        record = campaign.load()
        if not record:
            raise AblationError(f"{campaign.workspace} holds no forge-loop campaign")
        kept = [entry for entry in campaign.rounds() if entry.get("kept") and entry.get("commit")]
        if not kept:
            raise AblationError("the campaign kept no change to ablate")
        GpuChoice(gpu=gpus[0] if gpus else "").pin()
        anchor = load_anchor(campaign.anchor_file)[1]
        trees = campaign.state / "trees"
        root = campaign.workspace

        def driver_at(commit: str) -> Path:
            return checkout_tree(root, commit, trees) / record["driver"]

        def timed(first: str, second: str, count: int) -> tuple[float, float]:
            deadline = time.monotonic() + timeout_sec * 2 * count
            a, b = time_pairs(
                driver_at(first),
                driver_at(second),
                pairs=count,
                warmup=10,
                iters=30,
                deadline=deadline,
                timeout=timeout_sec,
            )
            return mean_case_speedup(anchor, a), mean_case_speedup(anchor, b)

        best = kept[-1]["commit"]
        budget_end = time.monotonic() + max_hours * 3600
        try:
            first, second = timed(best, best, null_pairs)
        except (TimingError, ValueError) as error:
            raise AblationError(f"the best kernel could not be timed: {error}") from error
        floor = max(MIN_FLOOR, abs(first / second - 1.0))
        ladder: dict[str, dict] = {}
        before = record["base_commit"]
        for entry in kept:
            commit = entry["commit"]
            step = {
                "iteration": entry["iter"],
                "title": entry.get("account", ""),
                "lines": _changed_lines(root, before, commit),
                "before": before,
            }
            if time.monotonic() >= budget_end:
                step["verdict"] = "skipped_budget"
            else:
                try:
                    after_score, before_score = timed(commit, before, pairs)
                except (TimingError, ValueError) as error:
                    step |= {"verdict": "failed", "failure": str(error)[-500:]}
                else:
                    gain = after_score / before_score - 1.0
                    step |= {
                        "gain": gain,
                        "speedup_before": before_score,
                        "speedup_after": after_score,
                        "verdict": "pays" if gain > floor else "hurts" if gain < -floor else "within noise",
                    }
            ladder[commit] = step
            before = commit
        report = {
            "best_commit": best,
            "noise_floor": floor,
            "pairs": pairs,
            "null_pairs": null_pairs,
            "ladder": ladder,
        }
        write_atomic(campaign.root / ABLATION_JSON, json.dumps(report, indent=2) + "\n")
        write_atomic(campaign.root / ABLATION_MD, render_ablation_md(report))
        campaign.publish_dashboard()
        return report


def pricing_text(ablation: dict) -> str:
    """The ladder as the review reads it: each round's verdict, gain and size."""
    ladder = ablation.get("ladder") or {}
    if not ladder:
        return "   No ablation priced the rounds: judge each part by reading it, and remove nothing for speed alone."
    lines = [
        "   forge-ablate timed each kept version beside the one before it (noise floor "
        f"{float(ablation.get('noise_floor') or 0):.2%}; full table in forge_experiments/ablation.md):"
    ]
    for commit, step in ladder.items():
        gain = f" {step['gain']:+.2%}" if "gain" in step else ""
        lines.append(
            f"   - {commit[:12]} (iteration {step.get('iteration')}, {step.get('lines')} lines): "
            f"{verdict(step)}{gain} -- {step.get('title', '')}"
        )
    return "\n".join(lines)


def render_ablation_md(report: dict) -> str:
    lines = [
        f"# Ablation of {report['best_commit'][:12]}",
        "",
        f"Each kept round timed in {report['pairs']} pairs beside the kept version before it; noise floor "
        f"{report['noise_floor']:.2%} (the best beside itself in {report['null_pairs']} pairs, at least "
        f"{MIN_FLOOR:.0%}).",
        "",
        "| round | commit | lines | gain | verdict | account |",
        "|---|---|---|---|---|---|",
    ]
    for commit, step in report["ladder"].items():
        gain = f"{step['gain']:+.2%}" if "gain" in step else "-"
        title = str(step.get("title", "")).replace("|", "/")
        lines.append(
            f"| {step['iteration']} | `{commit[:12]}` | {step['lines']} | {gain} | {verdict(step)} | {title} |"
        )
    return "\n".join(lines) + "\n"


def load_ablation(root: Path, best: str) -> dict:
    path = root / ABLATION_JSON
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return report if report.get("best_commit") == best else {}
