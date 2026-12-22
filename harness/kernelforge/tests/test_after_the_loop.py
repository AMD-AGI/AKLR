# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""forge-ablate, forge-finalize and forge-distill on a finished campaign; the agent sessions are scripted."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from kernelforge.cli import cli
from click.testing import CliRunner

from .test_forge_loop import FASTER, SLOWER, _start, scripted  # noqa: F401

FASTER_DOCUMENTED = '"""Tiles halved."""\nTIMES = {"m=8": 0.5, "m=16": 1.0}\nCORRECT = True\n'
BROKEN = 'TIMES = {"m=8": 0.5, "m=16": 1.0}\nCORRECT = False\n'
SLOWER_THAN_START = 'TIMES = {"m=8": 2.0, "m=16": 4.0}\nCORRECT = True\n'


@pytest.fixture
def finished(workspace: Path, scripted) -> Path:  # noqa: F811
    edits, _ = scripted
    edits += [FASTER, SLOWER]
    assert _start(workspace, "--max-rounds", "2").exit_code == 0
    return workspace


@pytest.fixture
def review(monkeypatch):
    """A review session that writes the next of its kernels into kernel.py and a stray file beside it."""
    kernels: list[str] = []

    async def run_session(runtime, *, system, prompt, cwd, add_dirs=()):
        Path(cwd, "kernel.py").write_text(kernels.pop(0))
        Path(cwd, "probe.py").write_text("print('probe')\n")
        return "thinking\n## Review report\n- documented the tiles"

    monkeypatch.setattr("kernelforge.utils.finalize.run_session", run_session)
    return kernels


def test_ablate_prices_each_kept_round(finished: Path):
    ran = CliRunner().invoke(
        cli, ["forge-ablate", "--workspace", str(finished), "--pairs", "2", "--gpus", "0"]
    )
    assert ran.exit_code == 0, ran.output
    report = json.loads((finished / "forge_experiments" / "ablation.json").read_text())
    (step,) = report["ladder"].values()
    assert step["verdict"] == "pays" and step["gain"] == pytest.approx(1.0)
    assert "| 1 |" in (finished / "forge_experiments" / "ablation.md").read_text()


def test_ablate_prices_a_round_kept_for_one_percent_as_paying(workspace: Path, scripted):  # noqa: F811
    edits, _ = scripted
    edits += ['TIMES = {"m=8": 0.99, "m=16": 1.98}\nCORRECT = True\n']
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    ran = CliRunner().invoke(cli, ["forge-ablate", "--workspace", str(workspace), "--gpus", "0"])
    assert ran.exit_code == 0, ran.output
    (step,) = json.loads((workspace / "forge_experiments" / "ablation.json").read_text())["ladder"].values()
    assert step["verdict"] == "pays" and step["source"] == "timed again"


def test_finalize_keeps_a_review_that_changes_only_words_and_squashes(finished: Path, review, git):
    review.append(FASTER_DOCUMENTED)
    ran = CliRunner().invoke(
        cli,
        [
            "forge-finalize",
            "--workspace",
            str(finished),
            "--author",
            "Ada <ada@example.com>",
            "--model",
            "claude-x",
        ],
    )
    assert ran.exit_code == 0, ran.output
    assert "review kept" in ran.output and "finalize: " in ran.output
    assert (finished / "forge_experiments" / "finalize.json").stat().st_mode & 0o044 == 0o044
    assert git(finished, "log", "-1", "--format=%an <%ae>") == "Ada <ada@example.com>"
    assert git(finished, "rev-list", "--count", "HEAD") == "2"
    assert (finished / "kernel.py").read_text() == FASTER_DOCUMENTED
    assert not (finished / "probe.py").exists()
    assert git(finished, "rev-parse", "--verify", "forge-history")


def test_finalize_hands_what_breaks_the_style_rules_to_the_next_review(finished: Path, review, git):
    review += ["# Tiles halved:\n# m=8 went\n# from 1.0 ms\n# to 0.5 ms.\n" + FASTER, FASTER_DOCUMENTED]
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(finished)])
    assert ran.exit_code == 0, ran.output
    rounds = json.loads((finished / "forge_experiments" / "finalize.json").read_text())["review"]["rounds"]
    assert "[block] a comment block of 4 lines" in " ".join(rounds[0]["style"]) and rounds[1]["style"] == []
    assert "Style: clean." in git(finished, "log", "-1", "--format=%B")


def test_a_report_is_written_readable_by_every_user_whatever_the_umask(tmp_path: Path):
    from kernelforge.utils.campaign import write_report

    before = os.umask(0o077)
    try:
        write_report(tmp_path / "report.md", "# report\n")
    finally:
        os.umask(before)
    assert (tmp_path / "report.md").stat().st_mode & 0o777 == 0o644


def test_finalize_discards_a_review_that_breaks_the_kernel(finished: Path, review):
    review.append(BROKEN)
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(finished)])
    assert ran.exit_code == 0, ran.output
    assert "not kept: the reviewed kernel fails correctness" in ran.output
    assert (finished / "kernel.py").read_text() == FASTER


def test_finalize_discards_a_review_one_percent_slower_than_the_best(finished: Path, review):
    review.append('TIMES = {"m=8": 0.505, "m=16": 1.01}\nCORRECT = True\n')
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(finished)])
    assert ran.exit_code == 0, ran.output
    assert "not kept: the reviewed kernel is slower than the best" in ran.output
    assert (finished / "kernel.py").read_text() == FASTER


def test_finalize_refuses_a_campaign_that_kept_nothing(workspace: Path, scripted):  # noqa: F811
    edits, _ = scripted
    edits += [SLOWER_THAN_START]
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(workspace)])
    assert ran.exit_code != 0 and "kept no change" in ran.output


def test_distill_writes_the_patch_from_the_skills_repository_root(
    finished: Path, tmp_path: Path, monkeypatch
):
    repo = tmp_path / "repo"
    skill = repo / "skills" / "book"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Book\n")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)

    async def run_session(runtime, *, system, prompt, cwd, add_dirs=()):
        Path(cwd, "SKILL.md").write_text("# Book\n- halve the tiles of a small m\n")
        Path(cwd, "__pycache__").mkdir()
        Path(cwd, "__pycache__", "book_lint.cpython-312.pyc").write_bytes(b"\0")
        return "## Distillation report\n- addition; SKILL.md; halve tiles"

    monkeypatch.setattr("kernelforge.utils.distill.run_session", run_session)
    out = tmp_path / "patch"
    ran = CliRunner().invoke(
        cli,
        [
            "forge-distill",
            "--workspace",
            str(finished),
            "--skill-dir",
            str(skill),
            "--out",
            str(out),
            "--lint",
            "grep -q Book",
        ],
    )
    assert ran.exit_code == 0, ran.output
    patch = (out / "knowledge_patch.diff").read_text()
    assert "a/skills/book/SKILL.md" in patch and "+- halve the tiles of a small m" in patch
    assert "halve tiles" in (out / "distill.md").read_text()
    assert json.loads((out / "distill.json").read_text())["files"] == ["SKILL.md"]


@pytest.mark.parametrize("out", [".", "skill", "skill/inside"])
def test_distill_refuses_an_out_that_would_overwrite_the_skill(finished: Path, tmp_path: Path, out: str):
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# Book\n")
    ran = CliRunner().invoke(
        cli,
        ["forge-distill", "--workspace", str(finished), "--skill-dir", str(skill), "--out", str(tmp_path / out)],
    )
    assert ran.exit_code != 0 and "on or inside the skill" in ran.output
    assert (skill / "SKILL.md").read_text() == "# Book\n"


def test_finalize_delivers_nothing_when_the_review_session_fails(finished: Path, monkeypatch, git):
    async def run_session(runtime, *, system, prompt, cwd, add_dirs=()):
        Path(cwd, "kernel.py").write_text(FASTER_DOCUMENTED)
        return None

    monkeypatch.setattr("kernelforge.utils.finalize.run_session", run_session)
    head = git(finished, "rev-parse", "HEAD")
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(finished)])
    assert ran.exit_code != 0 and "the review session failed" in ran.output
    assert git(finished, "rev-parse", "HEAD") == head and git(finished, "status", "--porcelain") == ""
    assert (finished / "kernel.py").read_text() == FASTER


def test_finalize_delivers_nothing_while_a_new_lint_finding_remains(finished: Path, review, git):
    """``grep -q 2.0`` passes on the starting kernel and fails on the best one, and the review does not fix it."""
    review.append(FASTER_DOCUMENTED)
    head = git(finished, "rev-parse", "HEAD")
    ran = CliRunner().invoke(
        cli, ["forge-finalize", "--workspace", str(finished), "--lint", "grep -q 2.0", "--review-rounds", "1"]
    )
    assert ran.exit_code != 0 and "still fails `grep -q 2.0`" in ran.output
    assert git(finished, "rev-parse", "HEAD") == head and git(finished, "status", "--porcelain") == ""
    assert (finished / "kernel.py").read_text() == FASTER


def test_finalize_times_a_review_for_every_requested_pair(finished: Path, monkeypatch):
    from kernelforge.utils import finalize

    captured = {}

    def fake_measure_pairs(*args, **kwargs):
        captured["deadline"] = kwargs["deadline"]
        return [], [], [1.0, 1.0]

    monkeypatch.setattr(finalize, "measure_pairs", fake_measure_pairs)
    before = time.monotonic()
    delivery = finalize._Delivery(
        finalize.Campaign(finished), None, finalize.DeliveryOptions(pairs=10, timeout_sec=50)
    )
    assert delivery._time()["pairs"] == 2
    assert captured["deadline"] - before >= 2 * 50 * 10


def test_finalize_lints_the_base_in_a_disposable_checkout(finished: Path, review, git):
    review.append(FASTER_DOCUMENTED)
    lint = (
        "python3 -c \"import pathlib; p=pathlib.Path.cwd(); "
        "pathlib.Path('.ruff_cache').write_text('cache') "
        "if '/trees/' in str(p) or p.name == 'tree' else None\""
    )
    ran = CliRunner().invoke(
        cli,
        ["forge-finalize", "--workspace", str(finished), "--lint", lint, "--review-rounds", "1"],
    )
    assert ran.exit_code == 0, ran.output
    trees = finished / "forge_experiments" / "kernelforge" / "trees"
    assert not list(trees.rglob(".ruff_cache"))


def test_finalize_discards_a_review_that_lowers_the_campaign_score(workspace: Path, scripted, review):
    winner = 'TIMES = {"m=8": 0.5, "m=16": 2.0}\nCORRECT = True\n'
    scripted[0].append(winner)
    assert _start(workspace, "--max-rounds", "1").exit_code == 0
    review.append('TIMES = {"m=8": 0.625, "m=16": 1.6}\nCORRECT = True\n')
    ran = CliRunner().invoke(cli, ["forge-finalize", "--workspace", str(workspace)])
    assert ran.exit_code == 0, ran.output
    assert (workspace / "kernel.py").read_text() == winner
    report = json.loads((workspace / "forge_experiments" / "finalize.json").read_text())
    assert report["gates"]["timing"]["ratio"] == pytest.approx(0.95)


def test_ablation_reprices_legacy_pairs_against_the_fixed_anchor(workspace: Path, scripted):
    from kernelforge.utils.campaign import Campaign

    scripted[0].extend(['TIMES = {"m=8": 0.5, "m=16": 2.0}\nCORRECT = True\n',
                        'TIMES = {"m=8": 0.625, "m=16": 1.0}\nCORRECT = True\n'])
    assert _start(workspace, "--max-rounds", "2").exit_code == 0
    campaign = Campaign(workspace)
    with campaign.bench_file.open("w", encoding="utf-8") as out:
        for entry in campaign.rounds():
            out.write(json.dumps({"head": entry["commit"], "kept": True, "scores": [1.4]*3, "lower": 1.4}) + "\n")
    ran = CliRunner().invoke(cli, ["forge-ablate", "--workspace", str(workspace), "--pairs", "2"])
    assert ran.exit_code == 0, ran.output
    report = json.loads((campaign.root / "ablation.json").read_text())
    _, step = report["ladder"].values()
    assert step["source"] == "timed again"
    assert step["gain"] == pytest.approx(1.8 / 1.5 - 1.0)


def test_finalize_ignores_ablation_from_the_previous_scoring_rule(tmp_path: Path):
    from kernelforge.utils.ablation import load_ablation
    from kernelforge.utils.timing import PAIR_METHOD

    path = tmp_path / "ablation.json"
    report = {"best_commit": "current", "noise_floor": 0.05}
    path.write_text(json.dumps(report))
    assert not load_ablation(tmp_path, "current")
    report["method"] = PAIR_METHOD
    path.write_text(json.dumps(report))
    assert load_ablation(tmp_path, "current") == report
