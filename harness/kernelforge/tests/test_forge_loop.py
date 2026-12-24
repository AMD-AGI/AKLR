# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-loop on the kernel_agents engine, end to end on the CPU: a scripted agent edits the stand-in kernel, the
stand-in driver checks and times it."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

pytest.importorskip("kernel_agents.loop.runner")

from kernelforge.cli import cli  # noqa: E402
from kernelforge.utils.campaign import Campaign  # noqa: E402
from kernelforge.utils.iteration import window_gain  # noqa: E402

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
            Path(lesson.group(1)).write_text("Tried halving the tiles.\n- `Book: none`\nNEGATIVES: none\n")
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


def test_a_tlx_campaign_runs_the_triton_fellow_told_that_the_kernel_is_tlx(workspace: Path, scripted):
    edits, seen = scripted
    edits += [None]
    ran = _start(workspace, "--kernel-backend", "tlx", "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    assert "PROGRAM triton-fellow" in seen[0]
    assert "triton.language.extra.tlx" in seen[0]
    assert "Use TLX for the main compute on every workload, small M included" in seen[0]


def test_a_small_edit_is_timed_after_small_edits_that_did_not_win(workspace: Path, scripted):
    edits, _ = scripted
    edits += [SLOWER, SLOWER + "# a\n", SLOWER + "# b\n", FASTER]
    ran = _start(workspace, "--max-rounds", "4")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["kept"] == 2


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
    assert dashboard["rounds"][0]["account"] == "Tried halving the tiles."
    assert dashboard["directions"]["ledger"] == []
    assert dashboard["status"]["session"] == "paused" and dashboard["spend"]["calls"] == 2
    assert [(entry["case"], entry["speedup"]) for entry in dashboard["cases"]] == [("m=16", 2.0), ("m=8", 2.0)]
    assert "Status: paused (max_rounds)." in (root / "dashboard.html").read_text()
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


def test_a_resume_keeps_the_edits_of_a_round_that_was_never_judged(workspace: Path, scripted):
    edits, seen = scripted
    edits += [FASTER, None]
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    (workspace / "kernel.py").write_text('TIMES = {"m=8": 0.5, "m=16": 1.0}\nCORRECT = True\n# interrupted\n')
    resumed = CliRunner().invoke(
        cli, ["forge-loop", "--workspace", str(workspace), "--resume", "--paired-keep", "--max-rounds", "2"]
    )
    assert resumed.exit_code == 0, resumed.output
    saved = workspace / "forge_experiments" / "kernelforge" / "interrupted_iter_002.diff"
    assert saved.is_file() and "# interrupted" in saved.read_text()
    events = [json.loads(line) for line in (workspace / "forge_experiments" / "events.jsonl").read_text().splitlines()]
    assert any(event["type"] == "interrupted_round_set_aside" and event["iter"] == 2 for event in events)
    assert any("[RESUME]" in text and "interrupted_iter_002.diff" in text for text in seen)
    assert _result(resumed.output)["rounds"] == 2


def test_a_second_start_on_a_campaign_is_refused(workspace: Path, scripted):
    edits, _ = scripted
    edits += [None]
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    again = _start(workspace, "--max-rounds", "1")
    assert again.exit_code != 0 and "--resume" in again.output


def test_operator_messages_reach_the_next_round(workspace: Path, scripted):
    edits, seen = scripted
    edits += [None]
    said = CliRunner().invoke(cli, ["forge-say", "--workspace", str(workspace), "focus on m<=64"])
    assert said.exit_code == 0 and said.output.startswith("posted ")
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    assert "[OPERATOR] focus on m<=64" in seen[1] and "never over correctness" in seen[1]
    events = (workspace / "forge_experiments" / "events.jsonl").read_text()
    assert '"operator_message_consumed"' in events and "focus on m<=64" in events
    assert CliRunner().invoke(cli, ["forge-say", "--workspace", str(workspace), "try LDS"]).exit_code == 0
    Campaign(workspace).publish_dashboard()
    dashboard = json.loads((workspace / "forge_experiments" / "dashboard.json").read_text())
    assert dashboard["operator"] == {"waiting": ["try LDS"], "standing": ["focus on m<=64"]}
    assert "waiting for the next round: try LDS" in (workspace / "forge_experiments" / "dashboard.html").read_text()


def test_a_round_records_the_skill_files_its_tool_calls_named(workspace: Path, tmp_path: Path, monkeypatch):
    skill = tmp_path / "book"
    (skill / "gemm").mkdir(parents=True)
    for page in ("SKILL.md", "cases.md", "gemm/SKILL.md", "gemm/small_m.md", "gemm/large_m.md"):
        (skill / page).write_text("# page\n")
    lesson = workspace / "forge_experiments" / "lessons" / "iter_001.md"
    calls = [
        ("Bash", {"command": f"cd {skill} && sed -n 1,40p gemm/small_m.md"}),
        ("Read", {"file_path": str(skill / "cases.md")}),
        ("Read", {"file_path": str(workspace / "kernel.py")}),
        ("Write", {"file_path": str(workspace / "notes.md"), "content": f"see {skill}/gemm/large_m.md"}),
        ("Bash", {"command": f"cat > {lesson} <<'EOF'\nBook: matched gemm/large_m.md §2\nEOF"}),
    ]

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            for name, given in calls:
                usage.add_from_message(SimpleNamespace(content=[SimpleNamespace(name=name, input=given)]))
            return "read the book"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "1", "--skill-dir", str(skill), "--skill-dir", str(skill / "gemm"))
    assert ran.exit_code == 0, ran.output
    events = [json.loads(line) for line in (workspace / "forge_experiments" / "events.jsonl").read_text().splitlines()]
    reads = next(event["skill_reads"] for event in events if event["type"] == "iteration_result")
    assert reads == ["book/cases.md", "gemm/small_m.md"]


def test_a_codex_round_adds_its_turns_to_the_spend(workspace: Path, monkeypatch):
    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            Path(kernel_path).write_text(FASTER)
            usage.add_usage({"input_tokens": 100, "output_tokens": 10}, label="codex")
            return "halved the tiles"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["kept"] == 1 and _result(ran.output)["llm_usage"]["input_tokens"] == 100


def test_each_round_is_told_the_skill_files_the_recent_rounds_opened(workspace: Path, tmp_path: Path, monkeypatch):
    skill = tmp_path / "book"
    (skill / "gemm").mkdir(parents=True)
    for page in ("SKILL.md", "gemm/small_m.md"):
        (skill / page).write_text("# page\n")
    seen: list[str] = []
    edits = [FASTER, None]

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            seen.append(history)
            if len(seen) == 1:
                usage.add_from_message(
                    SimpleNamespace(
                        content=[SimpleNamespace(name="Read", input={"file_path": str(skill / "gemm" / "small_m.md")})]
                    )
                )
            edit = edits.pop(0)
            if edit is not None:
                Path(kernel_path).write_text(edit)
            return f"round {len(seen)}"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "2", "--skill-dir", str(skill))
    assert ran.exit_code == 0, ran.output
    assert "[SKILLS]" not in seen[0]
    assert "iteration 1: book/gemm/small_m.md" in seen[1]


def test_each_skill_md_is_in_every_round_s_program(workspace: Path, scripted, tmp_path: Path):
    edits, seen = scripted
    edits += [None]
    skill = tmp_path / "book"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: book\ndescription: the front matter\n---\n# Book\nHalve the tiles.\n")
    assert _start(workspace, "--max-rounds", "1", "--skill-dir", str(skill)).exit_code == 0
    assert "Halve the tiles." in seen[0] and "the front matter" not in seen[0]


def test_a_flydsl_campaign_without_a_skill_says_so(workspace: Path, scripted):
    edits, _ = scripted
    edits += [None]
    ran = _start(workspace, "--max-rounds", "1", "--kernel-backend", "flydsl")
    assert ran.exit_code == 0 and "no --skill-dir" in ran.output


def test_a_skill_folder_without_a_skill_md_is_refused(workspace: Path, tmp_path: Path):
    (tmp_path / "notes").mkdir()
    ran = _start(workspace, "--skill-dir", str(tmp_path / "notes"))
    assert ran.exit_code != 0 and "no SKILL.md" in ran.output


def test_a_reverted_round_says_how_it_was_timed(workspace: Path, scripted):
    edits, _ = scripted
    edits += ['TIMES = {}\nCORRECT = True\n', 'TIMES = {"m=8": 1.0, "m=16": 2.0}\nCORRECT = True\n# same\n']
    assert _start(workspace, "--max-rounds", "2").exit_code == 0
    rounds = [json.loads(line) for line in (workspace / "forge_experiments" / "kernelforge" / "rounds.jsonl").read_text().splitlines()]
    assert rounds[0]["revert_reason"].startswith("the timing failed: the candidate:")
    assert rounds[1]["revert_reason"].startswith("3 pairs beside the kept kernel, mean 1.0000x")


def test_no_round_starts_that_the_deadline_would_cut_off(workspace: Path, monkeypatch):
    """Rounds of two hours, on a clock that moves only while the agent works: a fourth would end past 7.6 hours."""
    clock = [time.time()]

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            clock[0] += 2 * 3600
            return "thought for two hours"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    monkeypatch.setattr("kernelforge.utils.iteration.time", SimpleNamespace(time=lambda: clock[0]))
    ran = _start(workspace, "--max-hours", "7.6")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "budget_exhausted" and _result(ran.output)["rounds"] == 3


def test_a_round_that_rewrites_the_kept_kernel_s_checkout_times_nothing(workspace: Path, monkeypatch):
    """The second round's agent slows the checkout of the kernel its candidate is paired with, and changes nothing."""
    rounds: list[int] = []

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            rounds.append(len(rounds) + 1)
            for kept in (workspace / "forge_experiments" / "kernelforge" / "trees").glob("*/kernel.py"):
                kept.write_text('TIMES = {"m=8": 10.0, "m=16": 20.0}\nCORRECT = True\n')
            Path(kernel_path).write_text(f'TIMES = {{"m=8": 1.0, "m=16": 2.0}}\nCORRECT = True\n# round {rounds[-1]}\n')
            return "a comment"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["kept"] == 0
    rounds_file = workspace / "forge_experiments" / "kernelforge" / "rounds.jsonl"
    second = json.loads(rounds_file.read_text().splitlines()[1])
    assert "was changed after it was made: kernel.py" in second["revert_reason"]


def test_a_start_that_could_not_be_timed_keeps_only_what_the_pairs_keep(workspace: Path, monkeypatch, git, tmp_path):
    """The start's benchmark fails before the first round and works after it: a slower candidate is not kept, and a
    faster one is scored against the start."""
    flag = tmp_path / "the_start_cannot_be_timed"
    flag.touch()
    (workspace / "kernel.py").write_text(
        "import os, sys\n"
        f"if '--bench-mode' in sys.argv and os.path.exists({str(flag)!r}):\n"
        "    raise SystemExit('the start cannot be timed')\n"
        'TIMES = {"m=8": 1.0, "m=16": 2.0}\nCORRECT = True\n'
    )
    git(workspace, "commit", "-qam", "a start timed only once the flag is gone")
    kernels = ['TIMES = {"m=8": 1.2, "m=16": 2.4}\nCORRECT = True\n', FASTER]

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            flag.unlink(missing_ok=True)
            Path(kernel_path).write_text(kernels.pop(0))
            return "an edit"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    result = _result(ran.output)
    assert result["kept"] == 1 and result["best"]["mean_case_speedup"] == pytest.approx(2.0)


def test_a_stop_file_ends_the_campaign_before_a_round(workspace: Path, scripted):
    (workspace / ".stop").touch()
    ran = _start(workspace)
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "stopped"
    assert _result(ran.output)["rounds"] == 0
    assert _shepherd_ending(workspace) == "force_stop"


def test_rounds_that_time_nothing_do_not_end_a_campaign(workspace: Path, scripted):
    edits, _ = scripted
    edits += [None] * 9
    ran = _start(workspace, "--max-rounds", "9")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "max_rounds"


def test_a_loop_whose_timed_rounds_stop_gaining_ends_as_a_plateau(workspace: Path, scripted):
    edits, _ = scripted
    edits += [FASTER, SLOWER]
    ran = _start(workspace, "--max-rounds", "5", "--early-stop-window-hours", "0.000001")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["termination_reason"] == "plateaued" and _result(ran.output)["rounds"] == 2
    assert _shepherd_ending(workspace) == "directions_exhausted"
    # Without a starting score, a window whose first round was kept has nothing to measure its gain from.
    assert window_gain([{"time": 7200.0, "kept": True, "mean_case_speedup": 1.5}], [0.0], None, 1.0) is None


def test_a_gain_above_the_measured_noise_is_kept_however_small(workspace: Path, scripted):
    edits, seen = scripted
    edits += ['TIMES = {"m=8": 0.985, "m=16": 1.97}\nCORRECT = True\n', None]
    ran = _start(workspace, "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["kept"] == 1
    assert "[TIMING] The last candidate: 5 pairs beside the kept kernel, mean 1.0152x" in seen[2]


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
    """An agent that rewrites the driver to report fast times, rewrites the anchor, stops ignoring the campaign's
    files, leaves a file and commits keeps nothing: the round is judged on its kernel alone."""

    async def agent_fn(kernel_path: str, history: str) -> str:
        driver = workspace / "driver.py"
        fake = driver.read_text().replace('print(f"case_ms: {case} {ms:.6f}")', 'print(f"case_ms: {case} 0.001")')
        driver.write_text(fake)
        anchor = workspace / "forge_experiments" / "kernelforge" / "anchor.json"
        anchor.write_text(anchor.read_text().replace("1.0", "100.0"))
        Path(kernel_path).write_text('TIMES = {"m=8": 2.0, "m=16": 4.0}\nCORRECT = True\n')
        (workspace / "notes.py").write_text("x = 1\n")
        (workspace / ".gitignore").write_text("")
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
    assert {"driver.py", ".gitignore", "notes.py", "forge_experiments/kernelforge/anchor.json"} <= set(undone["paths"])
    assert json.loads((workspace / "forge_experiments" / "run.json").read_text())["kernel"] == "kernel.py"


def test_the_baseline_is_timed_on_a_free_card_of_the_pool(workspace: Path, scripted, monkeypatch):
    """The engine times and profiles the starting kernel before the first round: on the pool's free card too."""
    import os

    edits, _ = scripted
    edits += [None]
    seen: list[str] = []

    async def free_card(choice, current, **kwargs):
        return "3"

    def run(self, agent, usage=None):
        seen.append(os.environ.get("HIP_VISIBLE_DEVICES", ""))

        async def ran():
            return None

        return ran()

    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    monkeypatch.setattr("kernelforge.utils.iteration.AklrIterationLoop.run", run)
    ran = _start(workspace, "--gpu", "0", "--gpu-pool", "0,3")
    assert ran.exit_code == 0, ran.output
    assert seen == ["3"]


def test_a_wait_for_a_card_and_a_move_to_another_card_are_recorded(workspace: Path, scripted, monkeypatch):
    edits, _ = scripted
    edits += [None]

    async def free_card(choice, current, **kwargs):
        kwargs["on_wait"](["0", "3"])
        return "3"

    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    ran = _start(workspace, "--gpu", "0", "--gpu-pool", "0,3", "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    events = [json.loads(line) for line in (workspace / "forge_experiments" / "events.jsonl").read_text().splitlines()]
    wait = next(event for event in events if event["type"] == "gpu_wait")
    switch = next(event for event in events if event["type"] == "gpu_switch")
    assert wait["taken"] == ["0", "3"] and switch["previous"] == "0" and switch["card"] == "3"


FAKE_TRITON = {
    "triton/__init__.py": "def jit(fn=None, **_):\n    return fn if fn is not None else (lambda f: f)\n",
    "triton/language/__init__.py": "",
    "triton/language/extra/__init__.py": "",
    "triton/language/extra/tlx.py": "def local_alloc(*_):\n    return None\n",
}
TLX_FASTER = (
    '"""TLX."""\nimport triton\nimport triton.language.extra.tlx as tlx\n\n\n@triton.jit\ndef _k(x):\n'
    "    return tlx.local_alloc(x)\n\n\ndef run(*, a, out):\n    _k[(1,)](a)\n\n\n" + FASTER
)
TRITON_FASTER = '"""Triton."""\nimport triton\n\n\n@triton.jit\ndef _k(x):\n    return x\n\n\ndef run(*, a, out):\n    _k[(1,)](a)\n\n\n' + FASTER


@pytest.fixture
def tlx_task(workspace: Path, monkeypatch):
    """The task's AKLR schema beside the workspace, and a stand-in triton package the stand-in driver imports."""
    (workspace.parent / "schema.json").write_text(json.dumps({"kernel": {"entry_point": "kernel.py::run"}}))
    fake = workspace.parent / "fake_triton"
    for name, text in FAKE_TRITON.items():
        (fake / name).parent.mkdir(parents=True, exist_ok=True)
        (fake / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(fake))
    return workspace


def test_a_tlx_campaign_keeps_only_a_kernel_whose_entry_reaches_tlx(tlx_task: Path, scripted):
    edits, seen = scripted
    edits += [TRITON_FASTER, TLX_FASTER]
    ran = _start(tlx_task, "--kernel-backend", "tlx", "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    assert "[tlx-rule] active for kernel.py::run (kernel.entry_point of " in ran.output
    rounds = [json.loads(line) for line in (tlx_task / "forge_experiments/kernelforge/rounds.jsonl").read_text().split("\n") if line]
    assert [entry["kept"] for entry in rounds] == [False, True]
    assert "TLX rule: kernel.py::run launches no kernel that calls a TLX op (the kernels it launches: _k)" in (
        rounds[0]["revert_reason"]
    )
    assert "[GATE] TLX rule: kernel.py::run launches no kernel that calls a TLX op" in seen[-1]
    assert "a round is kept only when" in seen[0]


@pytest.mark.parametrize("backend", ["triton", "gluon", "flydsl"])
def test_other_campaigns_keep_a_kernel_without_tlx(tlx_task: Path, scripted, backend: str):
    edits, _ = scripted
    edits += [TRITON_FASTER]
    ran = _start(tlx_task, "--kernel-backend", backend, "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    assert "[tlx-rule]" not in ran.output
    assert _result(ran.output)["kept"] == 1


def test_the_tlx_rule_skips_a_measurement_without_a_candidate(tlx_task: Path, monkeypatch):
    """The engine's no-agent path measures the starting kernel through run_one_iteration with no changed file: a
    tlx task may start from a kernel without TLX, such as the built-in torch GEMM."""
    from kernel_agents.loop.runner import IterationLoop

    from kernelforge.utils.iteration import AklrIterationLoop
    from kernelforge.utils.tlx_rule import TlxRule

    async def measured(self, iteration):
        return "measured"

    monkeypatch.setattr(IterationLoop, "run_one_iteration", measured)
    (tlx_task / "kernel.py").write_text(TRITON_FASTER)
    loop = AklrIterationLoop.__new__(AklrIterationLoop)
    loop.ic = SimpleNamespace(kernel_file=str(tlx_task / "kernel.py"))
    loop.tlx_rule = TlxRule(tlx_task / "kernel.py")
    loop._last_kept_commit, loop.best_wall_ms = "", None
    loop._candidate_changed_files = set()
    assert asyncio.run(loop.run_one_iteration(0)) == "measured"
    loop._candidate_changed_files = {"kernel.py"}
    assert asyncio.run(loop.run_one_iteration(1)).validation_passed is False


def test_a_tlx_campaign_whose_schema_has_no_kernel_stops_before_the_first_round(tlx_task: Path, scripted):
    edits, _ = scripted
    edits += [TLX_FASTER]
    (tlx_task.parent / "schema.json").write_text(json.dumps({"kernel": None}))
    ran = _start(tlx_task, "--kernel-backend", "tlx", "--max-rounds", "1")
    assert ran.exit_code == 1
    assert 'schema.json: "kernel" is null' in ran.output
    assert edits == [TLX_FASTER]


def test_the_tlx_rule_resolves_a_relative_kernel_file(tlx_task: Path, monkeypatch, capsys):
    """The schema is beside the workspace, not beside the working directory."""
    from kernel_agents.loop.runner import IterationLoop

    from kernelforge.utils.iteration import AklrIterationLoop

    (tlx_task.parent / "schema.json").write_text(json.dumps({"kernel": {"entry_point": "kernel.py::go"}}))
    monkeypatch.setattr(IterationLoop, "__init__", lambda self, ic, *_, **__: setattr(self, "ic", ic))
    monkeypatch.chdir(tlx_task)
    ic = SimpleNamespace(kernel_file="kernel.py", backend="tlx")
    loop = AklrIterationLoop(ic, campaign=None, offset=0, settings=SimpleNamespace(max_hours=1.0), agent=None)
    assert loop.tlx_rule.entry == "kernel.py::go"
    assert "[tlx-rule] active for kernel.py::go" in capsys.readouterr().out


def test_a_round_restores_the_noise_floor_the_agent_rewrote(workspace: Path, monkeypatch):
    state = workspace / "forge_experiments" / "kernelforge" / "noise_floor.json"
    edits = [FASTER, None]
    calls = []
    original = []

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            calls.append(1)
            if len(calls) == 2:
                assert state.is_file()
                original.append(state.read_text())
                state.write_text('{"floor": 0}\n')
            edit = edits.pop(0)
            if edit is not None:
                Path(kernel_path).write_text(edit)
            return f"round {len(calls)}"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    assert original and state.read_text() == original[0]
    events = [json.loads(line) for line in (workspace / "forge_experiments" / "events.jsonl").read_text().splitlines()]
    undone = [event["paths"] for event in events if event["type"] == "out_of_scope_edits_undone"]
    assert any("noise_floor.json" in path for paths in undone for path in paths)


def test_a_first_round_that_fills_the_budget_stops_before_round_two(workspace: Path, monkeypatch):
    clock = [time.time()]

    def make_agent_fn(config, program_md, fellow_name="", usage=None, **_):
        async def agent_fn(kernel_path: str, history: str) -> str:
            clock[0] += 2.5 * 3600
            return "slow round"

        agent_fn.reads_this_call = []
        return agent_fn

    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    monkeypatch.setattr("kernelforge.utils.iteration.time", SimpleNamespace(time=lambda: clock[0]))
    ran = _start(workspace, "--max-hours", "4")
    assert ran.exit_code == 0, ran.output
    result = _result(ran.output)
    assert result["termination_reason"] == "budget_exhausted" and result["rounds"] == 1


def test_a_validation_failure_keeps_the_failed_stage_line(workspace: Path, scripted):
    edits, _ = scripted
    edits += [WRONG]
    ran = _start(workspace, "--max-rounds", "1")
    assert ran.exit_code == 0, ran.output
    rounds = [json.loads(line) for line in (workspace / "forge_experiments" / "kernelforge" / "rounds.jsonl").read_text().splitlines()]
    assert "Smoke test: FAIL" in rounds[0]["revert_reason"]
    assert "aklr_findings: m=8 numeric_mismatch" in rounds[0]["revert_reason"]


def test_the_bench_outer_timeout_budgets_every_driver_attempt(workspace: Path):
    from kernelforge.utils import loop
    from kernelforge.utils.timing import ARM_RUNS

    loop._environment(
        loop.LoopSettings(workspace=workspace, bench_timeout_sec=100),
        Campaign(workspace),
        {"driver": "driver.py"},
    )
    assert os.environ["FORGE_BENCH_TIMEOUT_SEC"] == str(100 * ARM_RUNS + 120)


def test_codex_raw_tool_inputs_reach_the_skill_reader(tmp_path: Path):
    from kernel_agents.orchestrator import codex

    skill = tmp_path / "book"
    (skill / "gemm").mkdir(parents=True)
    for page in ("cases.md", "gemm/small_m.md"):
        (skill / page).write_text("# page\n")
    events = [
        {"type": "item.completed", "item": {
            "type": "command_execution", "command": f"cat {skill}/gemm/small_m.md", "exit_code": 0,
        }},
        {"type": "item.completed", "item": {
            "type": "mcp_tool_call", "tool_name": "mcp__filesystem__read_file",
            "arguments": {"path": str(skill / "cases.md")}, "status": "completed",
        }},
        {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
    ]
    result = codex.parse_codex_jsonl("\n".join(json.dumps(event) for event in events))
    from kernelforge.utils.campaign import skill_reads
    from kernelforge.utils.loop import ToolInputs

    class Usage:
        def add_from_message(self, message):
            return False

    tools = ToolInputs(Usage())
    tools.add_tool_inputs(result.tool_inputs)
    assert skill_reads(tools.texts, [str(skill)]) == ["book/cases.md", "book/gemm/small_m.md"]


def test_paired_keep_compares_the_campaign_scores(workspace: Path, scripted):
    edits, _ = scripted
    edits += [
        'TIMES = {"m=8": 0.5, "m=16": 2.0}\nCORRECT = True\n',
        'TIMES = {"m=8": 0.625, "m=16": 1.6}\nCORRECT = True\n',
    ]
    ran = _start(workspace, "--max-rounds", "2")
    assert ran.exit_code == 0, ran.output
    first, second = Campaign(workspace).rounds()
    assert first["mean_case_speedup"] == 1.5 and second["mean_case_speedup"] == pytest.approx(1.425)
    assert _result(ran.output)["best"]["iter"] == 1
    assert "mean 0.9500x" in second["revert_reason"]


def test_initial_card_wait_does_not_spend_the_early_stop_window(workspace: Path, scripted, monkeypatch):
    edits, _ = scripted
    edits += ['TIMES = {"m=8": 1.1, "m=16": 2.2}\nCORRECT = True\n', FASTER]
    campaign = Campaign(workspace)

    async def free_card(choice, current, **kwargs):
        if not campaign.benches():
            record = campaign.load()
            record["sessions"][-1]["started"] -= 3 * 3600 + 600
            campaign.save(record)
        return current

    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    ran = _start(workspace, "--max-rounds", "2", "--max-hours", "4")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["best"]["iter"] == 2


def test_resume_patch_includes_untracked_kernel_source(workspace: Path, git):
    from kernelforge.utils.loop import _back_to_best

    campaign = Campaign(workspace)
    campaign.save({"base_commit": git(workspace, "rev-parse", "HEAD"), "source_files": ["kernel.py", "helper.py"]})
    (workspace / "kernel.py").write_text("from helper import TIMES, CORRECT\n")
    (workspace / "helper.py").write_text(FASTER)
    (workspace / "unrelated.txt").write_text("not kernel code")
    _back_to_best(campaign)
    git(workspace, "apply", str(campaign.state / "interrupted_iter_001.diff"))
    assert (workspace / "helper.py").read_text() == FASTER
    assert not (workspace / "unrelated.txt").exists()


def test_waiting_between_rounds_does_not_end_the_search(workspace: Path, scripted, monkeypatch):
    clock = time.time
    calls = 0

    async def free_card(choice, current, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:  # The baseline, then two rounds. The second round waits for a card.
            monkeypatch.setattr(time, "time", lambda: clock() + 3 * 3600 + 600)
        return current

    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    scripted[0].extend([SLOWER, 'TIMES = {"m=8": 1.1, "m=16": 2.2}\nCORRECT = True\n', FASTER])
    ran = _start(workspace, "--max-rounds", "3", "--max-hours", "4")
    assert ran.exit_code == 0, ran.output
    assert _result(ran.output)["best"]["iter"] == 3
    assert Campaign(workspace).rounds()[1]["active_seconds"] < 3600


def test_card_wait_can_leave_too_little_budget_for_the_next_round(workspace: Path, monkeypatch):
    clock = [time.time()]
    requests, turns = [], []

    async def free_card(choice, current, **kwargs):
        requests.append(current)
        if len(requests) == 3:
            clock[0] += 2.5 * 3600
        return current

    def make_agent_fn(*args, **kwargs):
        async def agent_fn(kernel_path, history):
            turns.append(history)
            clock[0] += 3600
            return "no change"
        return agent_fn

    monkeypatch.setattr("kernelforge.utils.iteration.time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr("kernelforge.utils.loop.free_card", free_card)
    monkeypatch.setattr("kernel_agents.orchestrator.agent.make_agent_fn", make_agent_fn)
    ran = _start(workspace, "--max-hours", "4")
    assert ran.exit_code == 0, ran.output
    assert len(requests) == 3 and len(turns) == 1
    assert _result(ran.output)["termination_reason"] == "budget_exhausted"
    assert _result(ran.output)["rounds"] == 1
