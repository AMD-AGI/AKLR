# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Multi-round regression for KernelForge's candidate-economy controller."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace

from kernel_agents.loop.runner import IterationConfig, IterationLoop
from kernel_agents.loop.validation import ValidationReport, ValidationResult
from kernel_agents.tracker import ExperimentTracker, UsageAccumulator


def _init_campaign_repo(root: Path) -> tuple[Path, Path]:
    root.mkdir()
    kernel = root / "kernel.py"
    driver = root / "driver.py"
    kernel.write_text("".join(f"value_{index:02d} = 0\n" for index in range(50)))
    driver.write_text("# deterministic host oracle fixture\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "KernelForge Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "baseline"], cwd=root, check=True)
    return kernel, driver


def test_multi_round_campaign_rejects_replay_then_escalates_and_keeps(
    monkeypatch,
    tmp_path,
):
    """Exercise proposal -> admission -> bench -> KEEP over four agent rounds.

    Round 1 is a losing local edit, round 2 replays it exactly, round 3 is a
    different losing local edit, and round 4 performs the required structural
    rewrite and wins. The model seam is deterministic; Git, loop state,
    persistence, host decisions, and final best restoration are real.
    """
    repo = tmp_path / "campaign"
    kernel, driver = _init_campaign_repo(repo)
    histories: list[str] = []
    usage = UsageAccumulator()

    async def agent(kernel_path: str, history: str) -> str:
        histories.append(history)
        usage.add_usage({"input_tokens": 100, "output_tokens": 20})
        path = Path(kernel_path)
        source = path.read_text()
        turn = len(histories)
        if turn in {1, 2}:
            path.write_text(source.replace("value_00 = 0", "value_00 = 1"))
            return "reduce one local address term"
        if turn == 3:
            path.write_text(source.replace("value_01 = 0", "value_01 = 1"))
            return "reduce a second local address term"
        path.write_text(source.replace(" = 0", " = 1"))
        return "replace the producer dataflow to remove partial traffic"

    async def validation(**_kwargs):
        report = ValidationReport()
        report.results.append(
            ValidationResult(
                stage=1,
                stage_name="Production-shape correctness",
                passed=True,
                details="host oracle passed",
                snr_db=45.0,
            )
        )
        return report

    async def bench(**_kwargs):
        structural = kernel.read_text().count(" = 1") == 50
        return {
            "success": True,
            "median_ms": 8.0 if structural else 10.0,
            "message": "deterministic candidate oracle",
        }

    async def profile(**_kwargs):
        return {"success": False, "kernels": []}

    async def registers(**_kwargs):
        return {"success": False}

    async def cu_probe(self):
        self._cu_count = 256

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", validation)
    monkeypatch.setattr(runner, "bench_wallclock", bench)
    monkeypatch.setattr(runner, "profile_pmc", profile)
    monkeypatch.setattr(runner, "check_registers", registers)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", cu_probe)

    tracker = ExperimentTracker(tmp_path / "experiments")
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            shapes={"primary": {"seq": 24}},
            baseline_wall_ms=10.0,
            target_wall_ms=8.5,
            max_iterations=4,
            max_time_hours=1.0,
            time_per_iteration_sec=60,
            git_branch="cost-per-keep-e2e",
            workspace_dir=str(repo),
            backend="flydsl",
            fellow="flydsl-fellow",
            warm_start=False,
            small_change_escalate_after=2,
            small_change_max_diff_lines=40,
        ),
        tracker=tracker,
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(
            on_benchmark=lambda **_kwargs: None,
            record_skill_outcome=lambda *_args, **_kwargs: None,
            on_kept_iteration=lambda *_args, **_kwargs: ([], None),
            on_experiment_complete=lambda _experiment: {},
        ),
    )

    results = asyncio.run(loop.run(agent_fn=agent, usage=usage))

    assert [result.admission_status for result in results] == [
        "admitted",
        "duplicate",
        "admitted",
        "admitted",
    ]
    assert [result.kept for result in results] == [False, False, False, True]
    assert "SEARCH POLICY" in histories[3]
    assert "structural rewrite" in histories[3]
    assert kernel.read_text().count(" = 1") == 50
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo, text=True
    ).strip()

    experiment = tracker.get(loop.experiment.experiment_id)
    assert experiment.backend == "flydsl"
    assert experiment.fellow == "flydsl-fellow"
    assert experiment.effort["n_proposals"] == 4
    assert experiment.effort["n_candidates"] == 4
    assert experiment.effort["n_admitted"] == 3
    assert experiment.effort["n_bench"] == 3
    assert experiment.effort["n_kept"] == 1
    assert experiment.effort["tokens_per_kept"] == 480
