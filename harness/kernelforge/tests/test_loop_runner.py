# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the iteration-loop helpers: noise-floor keep decision and the
profiler bottleneck directive that steers the agent toward the right axis."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from kernel_agents.loop.runner import (
    IterationConfig,
    IterationLoop,
    IterationResult,
    _beats_best,
    _bottleneck_directive,
    _candidate_reverify_decision,
    _changed_diff_lines,
    _is_small_change_diff,
    _pmc_prompt_evidence,
    _pmc_prompt_evidence_set,
)
from kernel_agents.loop.validation import ValidationReport, ValidationResult
from kernel_agents.pipeline.driver_contract import CorrectnessSpec
from kernel_agents.tracker import ExperimentTracker


def test_no_candidate_is_not_recorded_as_reverted(tmp_path):
    recorded = {}

    class Tracker:
        def log_iteration(self, _experiment_id, **kwargs):
            recorded.update(kwargs)
            return SimpleNamespace(iteration_id=1)

    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            workspace_dir=str(tmp_path),
        ),
        tracker=Tracker(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop.experiment = SimpleNamespace(experiment_id="exp")
    result = IterationResult(
        iteration=1,
        duration_sec=1.0,
        validation_passed=False,
        validation_summary="agent proposed no code change",
        candidate_created=False,
        admission_passed=False,
        admission_status="no_change",
    )

    loop._ensure_tracked(result)

    assert recorded["decision"] == ""
    assert recorded["admission_status"] == "no_change"


def test_prior_no_change_proof_is_seeded_into_search_memory(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments")
    prior = tracker.create(task_id="kernel", backend="flydsl")
    tracker.log_iteration(
        prior.experiment_id,
        agent_rationale="NO_PATCH: device-wide publication is unavailable",
        admission_status="no_change",
    )
    current = tracker.create(task_id="kernel", backend="flydsl")
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            workspace_dir=str(tmp_path),
        ),
        tracker=tracker,
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop.experiment = current

    loop._seed_tried_from_experiments()

    memory = loop._tried.as_prompt_block()
    assert "no_patch" in memory
    assert "proved no implementable candidate" in memory


def test_beats_best_first_measurement_accepted():
    assert _beats_best(10.0, None, 2.0) is True


def test_beats_best_rejects_noise_level_improvement():
    # 0.3% faster on a 2% noise floor is noise -> not a real improvement.
    assert _beats_best(9.97, 10.0, 2.0) is False


def test_beats_best_accepts_real_improvement():
    # 5% faster clears the 2% noise floor.
    assert _beats_best(9.5, 10.0, 2.0) is True


def test_beats_best_none_walls():
    assert _beats_best(None, 10.0, 2.0) is False


def test_candidate_reverify_uses_median_not_lucky_sample():
    confirmed_ms, improved = _candidate_reverify_decision(
        [51.5, 55.2, 55.1],
        best_ms=55.3,
        noise_pct=0.5,
        required_repeats=3,
    )
    assert confirmed_ms == 55.1
    assert improved is False


def test_candidate_reverify_requires_all_samples_when_strict():
    confirmed_ms, improved = _candidate_reverify_decision(
        [51.5, None],
        best_ms=55.3,
        noise_pct=0.5,
        required_repeats=3,
    )
    assert confirmed_ms == 51.5
    assert improved is False


def test_bottleneck_directive_memory_bound():
    d = _bottleneck_directive("MEMORY-BOUND (optimize data movement)")
    assert "MEMORY-BOUND" in d
    assert "num_stages" in d or "vectorize" in d
    assert "MFMA" in d  # explicitly warns against compute-only edits


def test_bottleneck_directive_compute_bound():
    d = _bottleneck_directive("COMPUTE-BOUND")
    assert "COMPUTE-BOUND" in d and "MFMA" in d


def test_bottleneck_directive_spills():
    d = _bottleneck_directive("Register spills detected")
    assert "register" in d.lower()


def test_bottleneck_directive_unknown_is_empty():
    assert _bottleneck_directive("") == ""
    assert _bottleneck_directive("something else") == ""


def test_pmc_prompt_evidence_keeps_all_merged_counters():
    counters = {f"COUNTER_{index}": index for index in range(34)}
    encoded = _pmc_prompt_evidence(
        {
            "name": "kernel",
            "diagnosis": "MEMORY-BOUND",
            "wait_mfma_ratio": 22.21,
            "counters": counters,
            "internal_debug": "do not prompt",
        }
    )

    evidence = json.loads(encoded)
    assert evidence["counters"] == counters
    assert evidence["wait_mfma_ratio"] == 22.21
    assert "internal_debug" not in evidence


def test_pmc_prompt_evidence_set_keeps_all_pipeline_stages():
    encoded = _pmc_prompt_evidence_set([
        {"name": "decode_split", "duration_ns": 6100, "counters": {"VMEM": 9}},
        {"name": "decode_reduce", "duration_ns": 2900, "counters": {"LDS": 7}},
    ])

    evidence = json.loads(encoded)
    assert [kernel["name"] for kernel in evidence["kernels"]] == [
        "decode_split",
        "decode_reduce",
    ]


def test_cheap_gate_rejects_before_full_validation_or_pmc(monkeypatch, tmp_path):
    calls = {"validation": 0, "bench": 0, "pmc": 0}

    async def fake_validation_pipeline(**kwargs):
        calls["validation"] += 1
        report = ValidationReport()
        report.results.append(ValidationResult(
            stage=1,
            stage_name="Smoke test",
            passed=True,
            details="ok",
            snr_db=40.0,
        ))
        return report

    async def fake_bench_wallclock(**kwargs):
        calls["bench"] += 1
        return {"success": True, "median_ms": 10.0, "message": "same as best"}

    async def fake_profile_pmc(**kwargs):
        calls["pmc"] += 1
        return {"success": True}

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", fake_profile_pmc)

    ic = IterationConfig(
        kernel_file=str(tmp_path / "kernel.py"),
        driver_script=str(tmp_path / "driver.py"),
        shapes={"primary": {"seq": 24}},
        cheap_shapes={
            "minimal": {"seq": 1},
            "primary": {"seq": 24},
            "validation": [{"seq": 1}, {"seq": 6}, {"seq": 24}],
        },
        cheap_gate_min_improvement_pct=2.0,
        workspace_dir=str(tmp_path),
    )
    loop = IterationLoop(
        ic,
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop.best_wall_ms = 10.0
    loop._cheap_best_ms = 10.0

    result = asyncio.run(loop.run_one_iteration(1))

    assert result.validation_passed is True
    assert result.kept is False
    assert result.wall_ms is None
    assert result.cheap_wall_ms == 10.0
    assert "EARLY REJECT" in result.validation_summary
    assert calls == {"validation": 1, "bench": 1, "pmc": 0}


def test_required_candidate_pmc_rejects_missing_target(monkeypatch, tmp_path):
    seen = {}

    async def fake_validation_pipeline(**kwargs):
        report = ValidationReport()
        report.results.append(ValidationResult(
            stage=1,
            stage_name="Correctness",
            passed=True,
            details="ok",
            snr_db=40.0,
        ))
        return report

    async def fake_bench_wallclock(**kwargs):
        return {"success": True, "median_ms": 8.0}

    async def fake_profile_pmc(**kwargs):
        seen.update(kwargs)
        return {"success": True, "kernels": [], "message": "filter matched no kernels"}

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", fake_profile_pmc)

    ic = IterationConfig(
        kernel_file=str(tmp_path / "kernel.py"),
        driver_script=str(tmp_path / "driver.py"),
        shapes={"primary": {"seq": 6}},
        workspace_dir=str(tmp_path),
        pmc_kernel_filter="decode_target",
        pmc_required=True,
        pmc_environment={"WORKLOAD_CHECKOUT": "/repo/under/test"},
    )
    loop = IterationLoop(
        ic,
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop.best_wall_ms = 8.4

    result = asyncio.run(loop.run_one_iteration(1))

    assert result.validation_passed is False
    assert result.kept is False
    assert result.wall_ms == 8.0
    assert "required candidate PMC" in result.validation_summary
    assert seen["kernel_filter"] == "decode_target"
    assert seen["environment"] == {"WORKLOAD_CHECKOUT": "/repo/under/test"}


def test_correctness_policy_and_bitexact_anchor_reach_candidate_validation(
    monkeypatch, tmp_path
):
    calls = []

    async def fake_validation_pipeline(**kwargs):
        calls.append(kwargs)
        report = ValidationReport()
        report.results.append(ValidationResult(1, "correctness", True, "ok", 50.0))
        report.digests = {"output": "same"}
        report.passed_checks = {"output"}
        return report

    async def fake_bench_wallclock(**kwargs):
        return {"success": True, "median_ms": 8.0}

    async def fake_profile_pmc(**kwargs):
        return {"success": False, "kernels": []}

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", fake_profile_pmc)
    spec = CorrectnessSpec.from_task({
        "correctness": {"checks": ["output"], "regression": "bitexact"}
    })
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            shapes={"primary": {"rows": 2}},
            cheap_shapes={"primary": {"rows": 2}},
            cheap_gate_max_correctness_stage=5,
            correctness=spec,
            workspace_dir=str(tmp_path),
        ),
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_benchmark=lambda **kwargs: None),
    )
    loop.best_wall_ms = 10.0
    loop._cheap_best_ms = 10.0
    loop._baseline_digests = {"output": "same"}

    result = asyncio.run(loop.run_one_iteration(1))

    assert result.kept
    assert calls[0]["correctness"] is spec
    assert calls[0]["max_correctness_stage"] == 4
    assert calls[1]["baseline_digests"] == {"output": "same"}
    assert result.checks_passed == ["output"]


def test_primary_win_is_rejected_when_perf_sweep_regresses(monkeypatch, tmp_path):
    async def fake_validation_pipeline(**kwargs):
        report = ValidationReport()
        report.results.append(ValidationResult(1, "correctness", True, "ok", 50.0))
        return report

    async def fake_bench_wallclock(**kwargs):
        shape = kwargs["driver_args"][1]
        return {"success": True, "median_ms": 12.0 if shape == "rows=8" else 8.0}

    async def fake_profile_pmc(**kwargs):
        return {"success": False, "kernels": []}

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", fake_profile_pmc)
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            shapes={"primary": {"rows": 1}, "perf_sweep": [{"rows": 8}]},
            workspace_dir=str(tmp_path),
            sweep_max_regression_pct=2.0,
        ),
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_benchmark=lambda **kwargs: None),
    )
    loop.best_wall_ms = 10.0
    loop._baseline_sweep_ms = {"rows=8": 10.0}

    result = asyncio.run(loop.run_one_iteration(1))

    assert not result.kept
    assert result.wall_ms == 8.0
    assert result.sweep_ms == {"rows=8": 12.0}
    assert "shape sweep regression" in result.validation_summary


def test_reverted_candidate_retains_compact_pmc(monkeypatch, tmp_path):
    async def fake_validation_pipeline(**kwargs):
        report = ValidationReport()
        report.results.append(ValidationResult(
            stage=1,
            stage_name="Correctness",
            passed=True,
            details="ok",
            snr_db=40.0,
        ))
        return report

    async def fake_bench_wallclock(**kwargs):
        return {"success": True, "median_ms": 8.0}

    pmc = {
        "success": True,
        "compact": True,
        "kernels": [{
            "name": "decode_target",
            "counters": {"SQ_INSTS_VMEM": 123},
            "diagnosis": "MEMORY-BOUND",
        }],
    }

    async def fake_profile_pmc(**kwargs):
        return pmc

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", fake_profile_pmc)

    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            shapes={"primary": {"seq": 6}},
            workspace_dir=str(tmp_path),
            pmc_required=True,
        ),
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_benchmark=lambda **kwargs: None),
    )
    loop.best_wall_ms = 7.0

    result = asyncio.run(loop.run_one_iteration(1))

    assert result.kept is False
    assert result.wall_ms == 8.0
    assert result.pmc == pmc
    assert result.pmc_diagnosis == "MEMORY-BOUND"


def test_a_failed_baseline_profile_turns_the_profiler_off_for_the_campaign(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    driver.write_text("print('driver')\n")
    for args in (["init"], ["config", "user.email", "t@example.com"], ["config", "user.name", "T"], ["add", "."]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    profiles = []

    async def hung_profile(**kwargs):
        profiles.append(kwargs)
        return {"success": False, "message": "TIMEOUT after 300s"}

    async def no_cu_probe(self):
        self._cu_count = 256

    async def no_change(kernel_path, history):
        return "no change"

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "profile_pmc", hung_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            baseline_wall_ms=10.0,
            max_iterations=1,
            git_branch="test-pmc-off",
            workspace_dir=str(repo),
            warm_start=False,
        ),
        tracker=ExperimentTracker(tmp_path / "experiments"),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_experiment_complete=lambda experiment: {}),
    )

    asyncio.run(loop.run(agent_fn=no_change))

    assert len(profiles) == 1
    assert loop._pmc_off == "TIMEOUT after 300s"


def test_a_candidate_is_not_profiled_once_the_profiler_is_off(monkeypatch, tmp_path):
    async def fake_validation_pipeline(**kwargs):
        report = ValidationReport()
        report.results.append(
            ValidationResult(stage=1, stage_name="Correctness", passed=True, details="ok", snr_db=40.0)
        )
        return report

    async def fake_bench_wallclock(**kwargs):
        return {"success": True, "median_ms": 8.0}

    profiles = []

    async def forbidden_profile(**kwargs):
        profiles.append(kwargs)
        return {"success": False, "message": "TIMEOUT after 300s"}

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", forbidden_profile)
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            shapes={"primary": {"seq": 6}},
            workspace_dir=str(tmp_path),
        ),
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop.best_wall_ms = 9.0
    loop._pmc_off = "TIMEOUT after 300s"

    result = asyncio.run(loop.run_one_iteration(1))

    assert profiles == []
    assert result.validation_passed is True
    assert result.kept is True and result.wall_ms == 8.0


def test_required_baseline_pmc_stops_before_agent_and_persists_effort(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(
        ["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True
    )
    calls = {"agent": 0}

    async def missing_profile(**kwargs):
        return {"success": True, "kernels": [], "message": "no target match"}

    async def no_cu_probe(self):
        self._cu_count = 256

    async def forbidden_agent(kernel_path, history):
        calls["agent"] += 1
        raise AssertionError("agent must not run after a failed required PMC preflight")

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "profile_pmc", missing_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)
    tracker = ExperimentTracker(tmp_path / "experiments")
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            baseline_wall_ms=10.0,
            max_iterations=1,
            git_branch="test-required-pmc-preflight",
            workspace_dir=str(repo),
            warm_start=False,
            pmc_kernel_filter="decode_target",
            pmc_required=True,
        ),
        tracker=tracker,
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_experiment_complete=lambda experiment: {}),
    )

    results = asyncio.run(loop.run(agent_fn=forbidden_agent))

    assert results == []
    assert calls["agent"] == 0
    assert loop.termination_reason == "pmc_preflight_failed"
    recorded = tracker.get(loop.experiment.experiment_id)
    assert recorded.effort["wall_s"] >= 0
    assert recorded.effort["n_accepted"] == 0


def test_failed_correctness_preflight_stops_before_agent(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(
        ["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True
    )
    seen = {}

    async def failed_contract(**kwargs):
        seen.update(kwargs)
        report = ValidationReport()
        report.results.append(
            ValidationResult(1, "Smoke test", False, "driver missing KF_RESULT")
        )
        return report

    async def no_profile(**kwargs):
        return {"success": False, "kernels": []}

    async def no_cu_probe(self):
        self._cu_count = 256

    async def forbidden_agent(kernel_path, history):
        raise AssertionError("agent must not run after correctness preflight failure")

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", failed_contract)
    monkeypatch.setattr(runner, "profile_pmc", no_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)
    spec = CorrectnessSpec.from_task({"correctness": {"checks": ["output"]}})
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            correctness=spec,
            baseline_wall_ms=10.0,
            max_iterations=1,
            git_branch="test-correctness-preflight",
            workspace_dir=str(repo),
            warm_start=False,
        ),
        tracker=ExperimentTracker(tmp_path / "experiments"),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_experiment_complete=lambda experiment: {}),
    )

    results = asyncio.run(loop.run(agent_fn=forbidden_agent))

    assert results == []
    assert loop.termination_reason == "correctness_preflight_failed"
    assert seen["correctness"] is spec
    assert seen["baseline_capture"] is True


def test_changed_file_must_have_a_passing_covering_check(monkeypatch, tmp_path):
    calls = {"validation": 0}

    async def validation_without_check(**kwargs):
        calls["validation"] += 1
        report = ValidationReport()
        report.results.append(ValidationResult(1, "correctness", True, "ok"))
        return report

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", validation_without_check)
    spec = CorrectnessSpec.from_task({
        "correctness": {
            "checks": ["output"],
            "coverage": {"kernel.py": ["output"]},
        }
    })
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(tmp_path / "kernel.py"),
            driver_script=str(tmp_path / "driver.py"),
            correctness=spec,
            workspace_dir=str(tmp_path),
        ),
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    loop._candidate_changed_files = {"helper.py"}
    uncovered = asyncio.run(loop.run_one_iteration(1))
    assert not uncovered.validation_passed
    assert "coverage missing" in uncovered.validation_summary
    assert calls["validation"] == 0

    loop._candidate_changed_files = {"kernel.py"}
    missing_check = asyncio.run(loop.run_one_iteration(2))
    assert not missing_check.validation_passed
    assert "lack passing covering checks" in missing_check.validation_summary
    assert calls["validation"] == 1


def test_small_change_diff_classification_ignores_diff_metadata():
    diff = """\
diff --git a/k.py b/k.py
index 111..222 100644
--- a/k.py
+++ b/k.py
@@
-old
+new
 context
"""

    assert _changed_diff_lines(diff) == 2
    assert _is_small_change_diff(diff, 2) is True
    assert _is_small_change_diff(diff, 1) is False


def test_small_change_plateau_escalates_to_structural_rewrite(tmp_path):
    ic = IterationConfig(
        kernel_file=str(tmp_path / "kernel.py"),
        driver_script=str(tmp_path / "driver.py"),
        workspace_dir=str(tmp_path),
        small_change_escalate_after=2,
        small_change_max_diff_lines=4,
    )
    loop = IterationLoop(
        ic,
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )
    small_diff = "diff --git a/k b/k\n--- a/k\n+++ b/k\n@@\n-old\n+new\n"

    loop._update_small_change_plateau(small_diff)
    assert loop._small_no_gain_streak == 1
    assert loop._require_structural_rewrite is False

    loop._update_small_change_plateau(small_diff)
    assert loop._small_no_gain_streak == 2
    assert loop._require_structural_rewrite is True
    assert "structural rewrite" in loop._gate_feedback


def test_can_start_with_structural_rewrite_required(tmp_path):
    ic = IterationConfig(
        kernel_file=str(tmp_path / "kernel.py"),
        driver_script=str(tmp_path / "driver.py"),
        workspace_dir=str(tmp_path),
        require_structural_rewrite=True,
    )
    loop = IterationLoop(
        ic,
        tracker=SimpleNamespace(),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(),
    )

    assert loop._require_structural_rewrite is True


def test_small_change_escalation_rejects_next_small_edit_before_validation(
    monkeypatch,
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    kernel.write_text("value = 0\n")
    driver = repo / "driver.py"
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    calls = {"validation": 0, "bench": 0}
    histories: list[str] = []

    async def fake_agent(kernel_path, history):
        histories.append(history)
        index = len(histories)
        Path(kernel_path).write_text(f"value = {index}\n")
        return f"small local tweak {index}"

    async def fake_validation_pipeline(**kwargs):
        calls["validation"] += 1
        report = ValidationReport()
        report.results.append(ValidationResult(
            stage=1,
            stage_name="Smoke test",
            passed=True,
            details="ok",
            snr_db=40.0,
        ))
        return report

    async def fake_bench_wallclock(**kwargs):
        calls["bench"] += 1
        return {"success": True, "median_ms": 10.0, "message": "same as best"}

    async def no_profile(**kwargs):
        return {"success": False, "kernels": []}

    async def no_cu_probe(self):
        self._cu_count = 256

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fake_validation_pipeline)
    monkeypatch.setattr(runner, "bench_wallclock", fake_bench_wallclock)
    monkeypatch.setattr(runner, "profile_pmc", no_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)

    ic = IterationConfig(
        kernel_file=str(kernel),
        driver_script=str(driver),
        shapes={"primary": {"seq": 24}},
        baseline_wall_ms=10.0,
        max_iterations=4,
        max_time_hours=1.0,
        time_per_iteration_sec=60,
        git_branch="test-small-change-escalation",
        workspace_dir=str(repo),
        warm_start=False,
        small_change_escalate_after=3,
        small_change_max_diff_lines=4,
    )
    loop = IterationLoop(
        ic,
        tracker=ExperimentTracker(tmp_path / "experiments"),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(
            on_benchmark=lambda **kwargs: None,
            record_skill_outcome=lambda *args, **kwargs: None,
            on_experiment_complete=lambda experiment: {},
        ),
    )

    results = asyncio.run(loop.run(agent_fn=fake_agent))

    assert len(histories) == 4
    assert "Automatic escalation" in histories[3]
    assert calls == {"validation": 3, "bench": 3}
    assert len(results) == 4
    assert results[3].validation_passed is False
    assert "structural rewrite required" in results[3].validation_summary
    assert kernel.read_text() == "value = 0\n"


def test_structural_gate_counts_related_file_diffs(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    related = repo / "launcher.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    related.write_text("threshold = 512\n")
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    async def fake_agent(kernel_path, history):
        related.write_text("threshold = 384\n")
        return "small launcher threshold tweak"

    async def fail_validation(**kwargs):
        raise AssertionError("small related-file edit must be rejected before validation")

    async def no_cu_probe(self):
        self._cu_count = 256

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "run_validation_pipeline", fail_validation)
    monkeypatch.setattr(runner, "profile_pmc", lambda **kwargs: {"success": False})
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)

    ic = IterationConfig(
        kernel_file=str(kernel),
        driver_script=str(driver),
        shapes={"primary": {"seq": 24}},
        baseline_wall_ms=10.0,
        max_iterations=1,
        max_time_hours=1.0,
        time_per_iteration_sec=60,
        git_branch="test-related-file-structural-gate",
        workspace_dir=str(repo),
        warm_start=False,
        require_structural_rewrite=True,
        small_change_max_diff_lines=4,
    )
    loop = IterationLoop(
        ic,
        tracker=ExperimentTracker(tmp_path / "experiments"),
        config=SimpleNamespace(gpu_target="gfx950"),
        evolver=SimpleNamespace(on_experiment_complete=lambda experiment: {}),
    )

    results = asyncio.run(loop.run(agent_fn=fake_agent))

    assert len(results) == 1
    assert results[0].validation_passed is False
    assert "structural rewrite required" in results[0].validation_summary
    assert related.read_text() == "threshold = 512\n"


def test_agent_failure_restores_workspace_and_is_tracked(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    async def failing_agent(kernel_path, history):
        Path(kernel_path).write_text("value = 99\n")
        (repo / "new_helper.py").write_text("partial = True\n")
        raise RuntimeError("agent transport failed")

    async def no_profile(**kwargs):
        return {"success": False, "kernels": []}

    async def no_cu_probe(self):
        self._cu_count = 256

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "profile_pmc", no_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)
    tracker = ExperimentTracker(tmp_path / "experiments")
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            baseline_wall_ms=10.0,
            max_iterations=1,
            max_time_hours=1.0,
            git_branch="test-agent-failure",
            workspace_dir=str(repo),
            warm_start=False,
        ),
        tracker=tracker,
        config=SimpleNamespace(provider="codex", gpu_target="gfx950"),
        evolver=SimpleNamespace(on_experiment_complete=lambda experiment: {}),
    )

    results = asyncio.run(loop.run(agent_fn=failing_agent))

    assert len(results) == 1
    assert results[0].admission_status == "agent_error"
    assert kernel.read_text() == "value = 0\n"
    assert not (repo / "new_helper.py").exists()
    assert subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, check=True,
        capture_output=True, text=True,
    ).stdout == ""
    recorded = tracker.get(loop.experiment.experiment_id)
    assert len(recorded.iterations) == 1
    assert recorded.iterations[0].admission_status == "agent_error"
    assert recorded.iterations[0].decision == ""


def test_postmortem_receives_reloaded_iterations(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    kernel = repo / "kernel.py"
    driver = repo / "driver.py"
    kernel.write_text("value = 0\n")
    driver.write_text("print('driver')\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "KernelForge Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    async def no_change_agent(kernel_path, history):
        return "NO_PATCH: closed by measured dependency proof"

    async def no_profile(**kwargs):
        return {"success": False, "kernels": []}

    async def no_cu_probe(self):
        self._cu_count = 256

    from kernel_agents.loop import runner

    monkeypatch.setattr(runner, "profile_pmc", no_profile)
    monkeypatch.setattr(runner.IterationLoop, "_resolve_cu_count", no_cu_probe)
    completed = []
    evolver = SimpleNamespace(
        on_experiment_complete=lambda experiment: completed.append(experiment) or {},
    )
    loop = IterationLoop(
        IterationConfig(
            kernel_file=str(kernel),
            driver_script=str(driver),
            baseline_wall_ms=10.0,
            max_iterations=1,
            max_time_hours=1.0,
            git_branch="test-postmortem-reload",
            workspace_dir=str(repo),
            warm_start=False,
        ),
        tracker=ExperimentTracker(tmp_path / "experiments"),
        config=SimpleNamespace(provider="codex", gpu_target="gfx950"),
        evolver=evolver,
    )

    results = asyncio.run(loop.run(agent_fn=no_change_agent))

    assert results[0].admission_status == "no_change"
    assert len(completed) == 1
    assert len(completed[0].iterations) == 1
    assert completed[0].iterations[0].agent_rationale.startswith("NO_PATCH")
