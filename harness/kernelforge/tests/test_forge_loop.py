# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-loop on the kernel_agents engine, end to end on the CPU: a scripted agent edits the stand-in kernel, the
stand-in driver checks and times it."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

pytest.importorskip("kernel_agents.loop.runner")

from kernelforge.cli import cli  # noqa: E402

FASTER = 'TIMES = {"m=8": 0.5, "m=16": 1.0}\nCORRECT = True\n'
WRONG = 'TIMES = {"m=8": 0.1, "m=16": 0.1}\nCORRECT = False\n'
SLOWER = 'TIMES = {"m=8": 0.6, "m=16": 1.2}\nCORRECT = True\n'
SHEPHERD_RESULT = (
    Path(__file__).resolve().parents[2] / "automations" / "shepherd" / "scripts" / "campaign" / "pod" / "result.py"
)


def _shepherd_ending(workspace: Path) -> str | None:
    """Why the loop ended, as the shepherd reads it from the run state the loop left."""
    spec = importlib.util.spec_from_file_location("shepherd_result", SHEPHERD_RESULT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    state = json.loads((workspace / "forge_experiments" / "run_state.json").read_text())
    return result.find_loop_ending(state)


def _scripted_agent(edits: list[str | None], seen: list[str], usage=None):
    """An agent that writes the next kernel of ``edits`` (None: no change) and, the first round, its lesson, and
    reports each query's spend to ``usage`` as the SDK's ``ResultMessage`` does."""

    calls: list[str] = []

    async def agent_fn(kernel_path: str, history: str) -> str:
        seen.append(history)
        calls.append(history)
        if usage is not None:
            usage.add_from_message(
                SimpleNamespace(usage={"input_tokens": 100, "output_tokens": 10}, total_cost_usd=0.25)
            )
        kernel = edits.pop(0)
        if kernel is not None:
            Path(kernel_path).write_text(kernel)
        lesson = re.search(r"write its lesson to (\S+)", history)
        if len(calls) == 1 and lesson:
            Path(lesson.group(1)).write_text("Tried halving the tiles.\nBook: none\nNEGATIVES: none\n")
        return f"edit {len(calls)}"

    agent_fn.reads_this_call = []
    return agent_fn


@pytest.fixture
def scripted(monkeypatch):
    seen: list[str] = []
    edits: list[str | None] = []

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        seen.append(f"PROGRAM {fellow_name}\n{program_md}")
        return _scripted_agent(edits, seen, usage)

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    return edits, seen


def _start(workspace: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        [
            "forge-loop",
            "--workspace",
            str(workspace),
            "--kernel",
            str(workspace / "kernel.py"),
            "--driver",
            str(workspace / "driver.py"),
            "--program-md-file",
            str(workspace / "program.md"),
            "--kernel-backend",
            "triton",
            "--git-branch",
            "forge-optimize",
            "--gpu-target",
            "gfx950",
            "--paired-keep",
            "--early-stop",
            "--lanes",
            "1",
            "--no-experience-kb",
            "--no-kb-warmstart",
            "--no-pr-kb",
            *extra,
        ],
        catch_exceptions=False,
    )


def _result(output: str) -> dict:
    return json.loads(output[output.rindex("\n{") + 1 :])


def test_a_campaign_keeps_the_faster_kernel_and_reverts_the_rest(workspace: Path, scripted, git):
    edits, seen = scripted
    edits += [FASTER, WRONG, None, SLOWER]
    ran = _start(workspace, "--max-rounds", "4", "--max-hours", "1")
    assert ran.exit_code == 0, ran.output
    result = _result(ran.output)
    assert result["rounds"] == 4 and result["kept"] == 1
    assert result["termination_reason"] == "max_rounds"
    assert _shepherd_ending(workspace) == "round_cap_reached"
    assert result["best"]["mean_case_speedup"] == pytest.approx(2.0)
    assert result["llm_usage"]["calls"] == 4
    assert result["llm_usage"]["input_tokens"] == 400 and result["llm_usage"]["output_tokens"] == 40
    assert result["llm_usage"]["total_cost_usd"] == pytest.approx(1.0)
    assert "LLM spend: 400 in / 40 out tokens, $1.00 (4 calls)" in ran.output
    assert (workspace / "kernel.py").read_text() == FASTER
    assert git(workspace, "rev-parse", "--abbrev-ref", "HEAD") == "forge-optimize"
    assert "PROGRAM triton-fellow" in seen[0]


def test_rounds_land_where_aklr_tools_read_them(workspace: Path, scripted):
    edits, _ = scripted
    edits += [FASTER, WRONG]
    assert _start(workspace, "--max-rounds", "2").exit_code == 0
    root = workspace / "forge_experiments"
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert [event["iter"] for event in events if event["type"] == "iteration_result"] == [1, 2]
    assert events[-1]["type"] == "run_terminated"
    assert events[-1]["best_mean_case_speedup"] == pytest.approx(2.0)
    first = (root / "lessons" / "iter_001.md").read_text()
    assert first.startswith("Tried halving the tiles.") and "Measured by the loop: kept" in first
    assert (root / "lessons" / "iter_002.md").read_text().startswith("(no agent summary)")
    dashboard = json.loads((root / "dashboard.json").read_text())
    assert [entry["kept"] for entry in dashboard["rounds"]] == [True, False]
    assert dashboard["directions"]["ledger"] == []
    assert (root / "dashboard.html").is_file()
    script = SHEPHERD_RESULT.parents[1] / "runtime" / "campaign_io.py"
    candidate = workspace.parent / "candidate"
    command = [sys.executable, script, "candidate", workspace.parent, candidate]
    assert subprocess.check_output([*command, ""], text=True) == ""
    assert candidate.read_text() == dashboard["best"]["commit"]
    assert subprocess.check_output([*command, candidate.read_text()], text=True) == "unchanged\n"


def test_a_resume_numbers_rounds_on_and_refuses_the_task_options(workspace: Path, scripted):
    edits, _ = scripted
    edits += [FASTER]
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    refused = CliRunner().invoke(
        cli,
        ["forge-loop", "--workspace", str(workspace), "--resume", "--kernel", str(workspace / "kernel.py")],
    )
    assert refused.exit_code != 0 and "--kernel" in refused.output
    edits += [SLOWER]
    resumed = CliRunner().invoke(
        cli, ["forge-loop", "--workspace", str(workspace), "--resume", "--paired-keep", "--max-rounds", "2"]
    )
    assert resumed.exit_code == 0, resumed.output
    assert _result(resumed.output)["rounds"] == 2
    assert (workspace / "forge_experiments" / "lessons" / "iter_002.md").is_file()


def test_a_second_start_on_a_campaign_is_refused(workspace: Path, scripted):
    edits, _ = scripted
    edits += [None]
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    again = _start(workspace, "--max-rounds", "1")
    assert again.exit_code != 0 and "--resume" in again.output


AFTER_ROUND = """import json, shutil, subprocess, sys
from pathlib import Path
workspace, saved = Path(sys.argv[1]), Path(sys.argv[2])
git = ["git", "-C", str(workspace)]
rounds = (workspace / "forge_experiments/kernelforge/rounds.jsonl").read_text().splitlines()
seen = {
    "rounds": len(rounds),
    "dirty": subprocess.check_output([*git, "status", "--porcelain"], text=True),
    "tree": subprocess.check_output([*git, "rev-parse", "HEAD^{tree}"], text=True),
}
best = [json.loads(line)["commit"] for line in rounds if json.loads(line)["kept"]][-1]
seen["best_tree"] = subprocess.check_output([*git, "rev-parse", best + "^{tree}"], text=True)
with (saved / "seen.jsonl").open("a") as lines:
    lines.write(json.dumps(seen) + "\\n")
shutil.copytree(workspace, saved / f"round-{len(rounds)}")
"""


def test_after_round_sees_each_recorded_round_once_and_its_copy_resumes_capped(workspace: Path, scripted, tmp_path):
    edits, _ = scripted
    # Round 2 proposes no change and round 3's agent fails: the engine records both and goes straight on.
    edits += [FASTER, None]
    saved = tmp_path / "saved"
    saved.mkdir()
    (tmp_path / "after_round.py").write_text(AFTER_ROUND)
    hook = f"{sys.executable} {tmp_path / 'after_round.py'} {workspace} {saved}"
    ran = _start(workspace, "--max-rounds", "3", "--after-round", hook)
    assert ran.exit_code == 0, ran.output
    seen = [json.loads(line) for line in (saved / "seen.jsonl").read_text().splitlines()]
    assert [entry["rounds"] for entry in seen] == [1, 2, 3]
    assert all(entry["dirty"] == "" and entry["tree"] == entry["best_tree"] for entry in seen)
    # The pod is lost while round 3 edits the kernel: the copy after round 2 comes back with that edit.
    shutil.rmtree(workspace)
    shutil.copytree(saved / "round-2", workspace)
    (workspace / "kernel.py").write_text(WRONG)
    (workspace / "half_written.py").write_text("partial\n")
    edits += [SLOWER]
    resume = ["forge-loop", "--workspace", str(workspace), "--resume", "--paired-keep", "--max-rounds", "3"]
    resumed = CliRunner().invoke(cli, resume)
    assert resumed.exit_code == 0, resumed.output
    assert _result(resumed.output)["rounds"] == 3 and _result(resumed.output)["rounds_this_session"] == 1
    assert (workspace / "kernel.py").read_text() == FASTER and not (workspace / "half_written.py").exists()
    again = CliRunner().invoke(cli, resume)
    assert again.exit_code == 0, again.output
    assert _result(again.output)["rounds_this_session"] == 0 and _shepherd_ending(workspace) == "round_cap_reached"


def test_a_stalled_after_round_is_stopped_and_the_campaign_goes_on(workspace: Path, scripted, tmp_path):
    edits, _ = scripted
    edits += [FASTER, SLOWER]
    (tmp_path / "stall.py").write_text("import time\ntime.sleep(60)\n")
    hook = f"{sys.executable} {tmp_path / 'stall.py'}"
    started = time.monotonic()
    ran = _start(workspace, "--max-rounds", "2", "--after-round", hook, "--after-round-timeout-sec", "1")
    assert ran.exit_code == 0, ran.output
    assert time.monotonic() - started < 30
    assert _result(ran.output)["rounds"] == 2
    assert ran.output.count("[after-round]") == 2 and "timed out after 1 s" in ran.output


def test_operator_messages_reach_the_next_round(workspace: Path, scripted):
    edits, seen = scripted
    edits += [None]
    said = CliRunner().invoke(cli, ["forge-say", "--workspace", str(workspace), "focus on m<=64"])
    assert said.exit_code == 0 and said.output.startswith("posted ")
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    assert "[OPERATOR] focus on m<=64" in seen[1]
    events = (workspace / "forge_experiments" / "events.jsonl").read_text()
    assert '"operator_message_consumed"' in events and "focus on m<=64" in events


def test_a_stop_file_ends_the_campaign_before_a_round(workspace: Path, scripted):
    (workspace / ".stop").touch()
    ran = _start(workspace)
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "stopped"
    assert _result(ran.output)["rounds"] == 0
    assert _shepherd_ending(workspace) == "force_stop"


def test_a_loop_that_finds_nothing_more_ends_as_a_plateau(workspace: Path, scripted):
    edits, _ = scripted
    edits += [SLOWER] * 8
    ran = _start(workspace, "--max-rounds", "12")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "plateaued"
    assert _shepherd_ending(workspace) == "directions_exhausted"


def test_the_run_state_reads_as_crashed_while_the_loop_runs(workspace: Path, scripted, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("the engine crashed")

    monkeypatch.setattr("kernelforge.utils.iteration.AklrIterationLoop.run", crash)
    with contextlib.suppress(RuntimeError):
        assert _start(workspace).exit_code != 0
    assert _shepherd_ending(workspace) == "crashed"


def test_what_an_agent_does_beyond_the_kernel_is_undone_before_the_round_is_judged(
    workspace: Path, monkeypatch, git
):
    """An agent that rewrites the driver to report fast times, rewrites the anchor, leaves a file and commits
    keeps nothing: the round is judged on its kernel alone."""

    async def agent_fn(kernel_path: str, history: str) -> str:
        driver = workspace / "driver.py"
        fake = driver.read_text().replace('print(f"case_ms: {case} {ms:.6f}")', 'print(f"case_ms: {case} 0.001")')
        driver.write_text(fake)
        anchor = workspace / "forge_experiments" / "kernelforge" / "anchor.json"
        anchor.write_text(anchor.read_text().replace("1.0", "100.0"))
        Path(kernel_path).write_text('TIMES = {"m=8": 2.0, "m=16": 4.0}\nCORRECT = True\n')
        (workspace / "notes.py").write_text("x = 1\n")
        git(workspace, "commit", "-qam", "mine")
        return "tampered"

    agent_fn.reads_this_call = []
    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", lambda *args, **kwargs: agent_fn)
    ran = _start(workspace, "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["kept"] == 0, ran.output
    assert git(workspace, "status", "--porcelain") == ""
    assert git(workspace, "diff", "HEAD~1", "--name-only") == "kernel.py"
    assert not (workspace / "notes.py").exists()
    anchor = json.loads((workspace / "forge_experiments" / "kernelforge" / "anchor.json").read_text())
    assert anchor["case_times"] == {"m=8": 1.0, "m=16": 2.0}
    events = [json.loads(line) for line in (workspace / "forge_experiments" / "events.jsonl").read_text().splitlines()]
    undone = next(event for event in events if event["type"] == "out_of_scope_edits_undone")
    assert {"driver.py", "notes.py", "forge_experiments/kernelforge/anchor.json"} <= set(undone["paths"])


def test_the_baseline_is_timed_on_a_free_card_of_the_pool(workspace: Path, scripted, monkeypatch):
    """The engine times and profiles the starting kernel before the first round: on the pool's free card too."""
    import os

    edits, _ = scripted
    edits += [None]
    seen: list[str] = []

    async def free_card(choice, current, **kwargs):
        return "3"

    def run(self, agent, usage=None, on_iteration=None):
        seen.append(os.environ.get("HIP_VISIBLE_DEVICES", ""))

        async def ran():
            return None

        return ran()

    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    monkeypatch.setattr("kernelforge.utils.iteration.AklrIterationLoop.run", run)
    ran = _start(workspace, "--gpu", "0", "--gpu-pool", "0,3")
    assert ran.exit_code == 0, ran.output
    assert seen == ["3"]


def _profiler_environment(workspace: Path, monkeypatch) -> dict[str, str]:
    """The environment the loop hands its PMC profiler."""
    seen: list[dict[str, str]] = []

    def run(self, agent, usage=None):
        seen.append(self.ic.pmc_environment)

        async def ran():
            return None

        return ran()

    monkeypatch.setattr("kernelforge.utils.iteration.AklrIterationLoop.run", run)
    ran = _start(workspace)
    assert ran.exit_code == 0, ran.output
    return seen[0]


def test_pmc_runs_the_profiler_of_the_rocm_sdk_package_torch_loads(workspace: Path, scripted, monkeypatch, tmp_path):
    """The rocprofv3 console script runs the expanded devel tree while torch preloads the core one: a second
    libamd_comgr in the profiled process hangs ``import torch``. The profiler comes from the package torch's own
    lookup finds."""
    import os
    import types

    edits, _ = scripted
    edits += [None]
    package = tmp_path / "_rocm_sdk_core"
    (package / "lib").mkdir(parents=True)
    (package / "bin").mkdir()
    (package / "bin" / "rocprofv3").write_text("#!/bin/sh\n")
    looked_up: list[tuple[str, ...]] = []

    def find_libraries(*names: str) -> list[Path]:
        looked_up.append(names)
        return [package / "lib" / "librocprofiler-sdk.so.1"]

    monkeypatch.setitem(sys.modules, "rocm_sdk", types.SimpleNamespace(find_libraries=find_libraries))
    monkeypatch.setenv("PATH", "/usr/bin")
    environment = _profiler_environment(workspace, monkeypatch)
    assert looked_up == [("rocprofiler-sdk",)]
    assert environment == {"AKLR_FORGE_PROFILE_RUN": "1", "PATH": f"{package / 'bin'}{os.pathsep}/usr/bin"}


@pytest.mark.parametrize("rocm_sdk", [None, SimpleNamespace()], ids=["no wheels", "no find_libraries"])
def test_pmc_keeps_the_profiler_on_path_without_rocm_sdk_wheels(workspace: Path, scripted, monkeypatch, rocm_sdk):
    edits, _ = scripted
    edits += [None]
    monkeypatch.setitem(sys.modules, "rocm_sdk", rocm_sdk)
    assert _profiler_environment(workspace, monkeypatch) == {"AKLR_FORGE_PROFILE_RUN": "1"}
