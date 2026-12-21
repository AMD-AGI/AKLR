# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-ablate: what each kept round is worth beside the kept version before it.

The noise floor is the campaign's own A-vs-A noise when its candidates were timed in pairs, else the best kernel timed
beside itself, and at least MIN_MARGIN. A round kept on a paired timing is priced from it, unless its lower bound gains
less than --verify-below: that round, and one kept without a paired timing, is timed again in pairs. A round pays when
the one-sided 95% lower bound clears 1 + floor, hurts when the upper bound sits below 1 - floor, and is within noise
otherwise.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from kernelforge.utils.campaign import Campaign, read_json, write_report
from kernelforge.utils.gpu import GpuChoice
from kernelforge.utils.timing import (
    MIN_MARGIN,
    PAIR_METHOD,
    TimingError,
    bounds,
    checkout_tree,
    git,
    load_anchor,
    measure_pairs,
)

ABLATION_JSON, ABLATION_MD = "ablation.json", "ablation.md"
# The floor a delivery falls back to for a campaign that never measured its noise.
MIN_FLOOR = 0.02
# A round whose recorded paired lower bound gains less than this is timed again before it is believed.
VERIFY_BELOW = 0.02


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


def _recorded(campaign: Campaign, commit: str) -> dict | None:
    """The paired timing ``commit`` was kept on, as a gain over the version before it, or None."""
    for record in reversed(campaign.benches()):
        if record.get("method") != PAIR_METHOD:
            continue
        if record.get("head") == commit and record.get("kept") and record.get("scores"):
            mean = statistics.fmean(record["scores"])
            lower = float(record["lower"])
            return {"gain": mean - 1.0, "lower": lower - 1.0, "upper": 2 * mean - lower - 1.0}
    return None


def _priced(scores: list[float], floor: float) -> dict:
    lower, upper = bounds(scores)
    verdict = "pays" if lower >= 1.0 + floor else "hurts" if upper <= 1.0 - floor else "within noise"
    return {
        "gain": statistics.fmean(scores) - 1.0,
        "lower": lower - 1.0,
        "upper": upper - 1.0,
        "verdict": verdict,
    }


def ablate(
    workspace: str | Path,
    *,
    pairs: int,
    null_pairs: int,
    max_hours: float,
    gpus: tuple[str, ...],
    timeout_sec: int,
    verify_below: float = VERIFY_BELOW,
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
        trees = campaign.state / "trees"
        root = campaign.workspace
        anchor = load_anchor(campaign.anchor_file)[1]

        def driver_at(commit: str) -> Path:
            return checkout_tree(root, commit, trees) / record["driver"]

        def scores(first: str, second: str, count: int) -> list[float]:
            return measure_pairs(
                driver_at(first),
                driver_at(second),
                pairs=count,
                anchor=anchor,
                rng=random.Random(f"{first}:{second}"),
                names=(first[:12], second[:12]),
                warmup=10,
                iters=30,
                deadline=time.monotonic() + timeout_sec * 2 * max(count, 5),
                timeout=timeout_sec,
            )[2]

        best = kept[-1]["commit"]
        budget_end = time.monotonic() + max_hours * 3600
        noise = read_json(campaign.state / "noise_floor.json")
        measured = noise.get("floor") if noise.get("method") == PAIR_METHOD else None
        if measured is None:
            try:
                measured = max(0.0, bounds(scores(best, best, null_pairs))[1] - 1.0)
            except (TimingError, ValueError) as error:
                raise AblationError(f"the best kernel could not be timed: {error}") from error
        floor = max(float(measured), MIN_MARGIN)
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
            recorded = _recorded(campaign, commit)
            if recorded and recorded["lower"] >= verify_below:
                step |= recorded | {"verdict": "pays", "source": "the paired timing it was kept on"}
            elif time.monotonic() >= budget_end:
                step["verdict"] = "skipped_budget"
            else:
                try:
                    timed = scores(commit, before, pairs)
                except (TimingError, ValueError) as error:
                    step |= {"verdict": "failed", "failure": str(error)[-500:]}
                else:
                    step |= _priced(timed, floor) | {"source": "timed again"}
            ladder[commit] = step
            before = commit
        report = {
            "best_commit": best,
            "method": PAIR_METHOD,
            "noise_floor": floor,
            "pairs": pairs,
            "null_pairs": null_pairs,
            "verify_below": verify_below,
            "ladder": ladder,
        }
        write_report(campaign.root / ABLATION_JSON, json.dumps(report, indent=2) + "\n")
        write_report(campaign.root / ABLATION_MD, render_ablation_md(report))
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
        f"Each kept round priced beside the kept version before it, from the paired timing it was kept on or, below "
        f"{report.get('verify_below', VERIFY_BELOW):.0%} at its lower bound, timed again in {report['pairs']} "
        f"pairs; noise floor {report['noise_floor']:.2%}.",
        "",
        "| round | commit | lines | gain [95% bounds] | verdict | from | account |",
        "|---|---|---|---|---|---|---|",
    ]
    for commit, step in report["ladder"].items():
        gain = f"{step['gain']:+.2%} [{step['lower']:+.2%}, {step['upper']:+.2%}]" if "lower" in step else "-"
        title = str(step.get("title", "")).replace("|", "/")
        lines.append(
            f"| {step['iteration']} | `{commit[:12]}` | {step['lines']} | {gain} | {verdict(step)} | "
            f"{step.get('source', '-')} | {title} |"
        )
    return "\n".join(lines) + "\n"


def load_ablation(root: Path, best: str) -> dict:
    path = root / ABLATION_JSON
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return report if report.get("best_commit") == best and report.get("method") == PAIR_METHOD else {}
