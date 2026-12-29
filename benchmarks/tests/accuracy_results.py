# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Build accuracy plans and results as plan and runtime write them, without GPUs."""

from __future__ import annotations

import argparse
from pathlib import Path

from accuracy import plan
from accuracy.model_config import group_path
from accuracy.runtime import pending_results
from utils.files import read_json, write_json

COMMIT = "c" * 40
GROUP = ("glm53-fp8", "mi355x", "sglang")
# The reference run's three repeats: (GSM8K, [NIAH at each length]).
REFERENCE = [(96.0, [99.0, 97.0, 93.0]), (96.2, [99.3, 97.0, 93.4]), (96.4, [99.0, 97.3, 92.6])]


def make_plan(
    out: Path,
    *,
    models: str = "glm53-fp8",
    mode: str = "auto",
    latest: Path | None = None,
    run_id: str = "7",
    commit: str = COMMIT,
    force: bool = False,
) -> dict:
    args = argparse.Namespace(
        config=plan.DEFAULT_CONFIG,
        models=models,
        frameworks="all",
        targets="all",
        commit=commit,
        mode=mode,
        latest=latest,
        force=force,
        out=out,
        run_id=run_id,
    )
    return plan.build(args)


def item(score: float | None, conc: int = 48, **extra) -> dict:
    if score is None:
        return {"status": "failed", "error": "RuntimeError: lm-eval exited with code 1", "conc": conc}
    return {"status": "ok", "error": None, "conc": conc, "score": score, **extra}


def make_results(
    plan_dir: Path,
    out: Path,
    *,
    ids: tuple[str, str, str] = GROUP,
    reference: list[tuple[float | None, list[float | None]]] | None = None,
    daily: tuple[float | None, list[float | None]] | None = (95.0, [99.0, 97.0, 92.0]),
    finished_at: str = "2026-12-02T08:00:00Z",
    completed: bool = True,
    revision: str | None = None,
) -> dict:
    """Results for one planned group: each run is (GSM8K score, NIAH scores by length); None fails it.
    revision: the weights' revision the run loaded."""
    relative = group_path(*ids)
    planned = read_json(plan_dir / relative / "plan.json")
    run_id = read_json(plan_dir / "manifest.json")["run_id"]
    results = pending_results(
        planned,
        {
            "id": run_id,
            "attempt_id": "a",
            "aklr_sha": planned["aklr_sha"],
            "source_dirty": False,
            "host": "node-1",
        },
    )
    results["run"].update(
        completed=completed,
        finished_at=finished_at,
        execution={"image_reference": planned["image"]["run"], "image_id": "sha256:" + "1" * 64},
        hardware={"devices": [{"name": "AMD Instinct MI355X", "arch": "gfx950", "total_memory": 1}]},
        server_packages={"sglang": "0.5.23", "torch": "2.9"},
        client_versions={"lm_eval": "0.4.9.2", "datasets": "3.6.0", "transformers": "5.0.0"},
    )
    if revision is not None:
        results["run"]["weights"] = {**planned["weights"], "revision": revision}
    lengths = planned["suites"]["niah"]["lengths"]
    runs = {"reference": reference or [], "daily": [daily] if daily else []}
    for name, phase in results["phases"].items():
        phase.update(
            kv_tokens=4_000_000, niah_concurrency={str(n): 8 for n in lengths}, finished_at=finished_at
        )
        for repeat, (gsm8k, niah) in enumerate(runs[name], 1):
            phase["runs"].append(
                {
                    "repeat": repeat,
                    "gsm8k": item(gsm8k, other={"flexible-extract": gsm8k}),
                    "niah": {
                        str(n): item(score, 8, tasks={"niah_single_2": score})
                        for n, score in zip(lengths, niah)
                    },
                }
            )
    write_json(out / relative / "results.json", results)
    return results


def results_with(root: Path, **kwargs) -> Path:
    """make_results for the plan under root/plan, into root/results."""
    return make_results(root / "plan", root / "results", **kwargs)
