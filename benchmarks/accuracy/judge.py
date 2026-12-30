# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Turn a run's results into a reference (AKLR off, repeated) and a verdict on the daily scores (AKLR on).

threshold = mean − max(sigmas × σ, min_tolerance), with mean and σ (sample standard deviation) over the
reference repeats. A daily score passes when it is at least its threshold.
"""

from __future__ import annotations

import math

from accuracy.model_config import niah_fits

# Worst first: a group's status is its worst metric's.
STATUSES = ("error", "fail", "pending", "pass", "n/a")


def worst(statuses) -> str:
    present = set(statuses)
    return next((status for status in STATUSES if status in present), "n/a")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stdev(values: list[float]) -> float:
    centre = mean(values)
    return math.sqrt(sum((value - centre) ** 2 for value in values) / (len(values) - 1))


def lengths(results: dict) -> list[int]:
    return results["run"]["suites"]["niah"]["lengths"]


def too_long(results: dict, length: int) -> bool:
    return not niah_fits(length, results["run"]["max_model_len"])


def series(phase: dict, suite: str, length: int | None = None) -> list[dict | None]:
    """One metric's items over the phase's planned repeats; a repeat that never ran is None."""
    runs = {run["repeat"]: run for run in phase.get("runs", [])}
    out = []
    for repeat in range(1, phase["repeats"] + 1):
        run = runs.get(repeat)
        if run is None:
            out.append(None)
        elif suite == "gsm8k":
            out.append(run.get("gsm8k"))
        else:
            out.append((run.get("niah") or {}).get(str(length)))
    return out


def reference_metric(items: list[dict | None], min_tolerance: float, sigmas: float) -> dict:
    scores = [item["score"] for item in items if item and item.get("status") == "ok"]
    if len(scores) < len(items) or len(scores) < 2:
        return {"status": "failed", "runs": scores}
    centre, spread = mean(scores), stdev(scores)
    tolerance = max(sigmas * spread, min_tolerance)
    return {
        "status": "ok",
        "runs": scores,
        "mean": round(centre, 4),
        "sd": round(spread, 4),
        "tolerance": round(tolerance, 4),
        "threshold": round(centre - tolerance, 4),
    }


def build_reference(results: dict, run_url: str | None = None) -> dict | None:
    """This run's reference phase as a reference; complete only when every metric has every repeat."""
    phase = results.get("phases", {}).get("reference")
    if not phase:
        return None
    run, suites, sigmas = (
        results["run"],
        results["run"]["suites"],
        results["run"]["reference_config"]["sigmas"],
    )
    gsm8k = reference_metric(series(phase, "gsm8k"), suites["gsm8k"]["min_tolerance"], sigmas)
    niah = {
        str(length): {"status": "n/a"}
        if too_long(results, length)
        else reference_metric(series(phase, "niah", length), suites["niah"]["min_tolerance"], sigmas)
        for length in lengths(results)
    }
    complete = run.get("completed") is True and all(
        metric["status"] in ("ok", "n/a") for metric in [gsm8k, *niah.values()]
    )
    return {
        "key": run.get("reference_key"),
        "weights": run.get("weights"),
        "complete": complete,
        "run_id": run.get("id"),
        "run_url": run_url,
        "date": (phase.get("finished_at") or run.get("finished_at") or "")[:10] or None,
        "image": (run.get("image") or {}).get("run"),
        "image_id": (run.get("execution") or {}).get("image_id"),
        "repeats": phase["repeats"],
        "concurrency": {"gsm8k": run.get("concurrency"), "niah": phase.get("niah_concurrency") or {}},
        "gsm8k": gsm8k,
        "niah": niah,
    }


def judge_metric(item: dict | None, reference: dict | None, fallback_error: str | None) -> dict:
    if item is not None and item.get("status") == "n/a":
        return {"status": "n/a"}
    if item is None or item.get("status") != "ok":
        error = (item or {}).get("error") or fallback_error or "not evaluated"
        return {"status": "error", "error": error}
    out = {key: item[key] for key in ("score", "conc", "other", "tasks") if key in item}
    if not reference or reference.get("status") != "ok":
        return {**out, "status": "pending"}
    passed = item["score"] >= reference["threshold"]
    return {
        **out,
        "status": "pass" if passed else "fail",
        "threshold": reference["threshold"],
        "mean": reference["mean"],
        "sd": reference["sd"],
    }


def verdict(results: dict, reference: dict | None) -> dict:
    """The daily phase's scores judged against the reference; pending where no complete reference holds."""
    phase = results.get("phases", {}).get("daily") or {"repeats": 1, "runs": []}
    error = phase.get("error") or results["run"].get("error")
    usable = reference if reference and reference.get("complete") else None
    gsm8k = judge_metric(series(phase, "gsm8k")[0], (usable or {}).get("gsm8k"), error)
    niah = {}
    for length in lengths(results):
        if too_long(results, length):
            niah[str(length)] = {"status": "n/a"}
            continue
        niah[str(length)] = judge_metric(
            series(phase, "niah", length)[0], ((usable or {}).get("niah") or {}).get(str(length)), error
        )
    niah_status = worst(metric["status"] for metric in niah.values())
    return {
        "status": worst([gsm8k["status"], niah_status]),
        "gsm8k": gsm8k,
        "niah": niah,
        "niah_status": niah_status,
    }
