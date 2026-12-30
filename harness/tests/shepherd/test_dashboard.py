"""What people see and what later runs read of a Worker's snapshots, on a repository kept in memory."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.github import BOT, GitHubError
from common.request import facts
from common.request.dashboard import MARKER, refresh_dashboard
from common.request.facts import read_run
from common.request.snapshots import download_results
from common.request.worker_run import worker_runs
from scenarios.kernel.workers.kernel import checkpoint
from scenarios.kernel.workers.kernel.checkpoint import download_checkpoints


class Repository:
    name = "o/r"

    def __init__(self):
        self.comments = [comment(1, MARKER)]
        self.runs = []
        # The files of each artifact, by run and artifact name.
        self.artifacts = {}
        self.downloads = []
        self.cache = Path(tempfile.mkdtemp())

    def add_run(self, id, issue=42, attempt=1, conclusion=None, artifacts=None, workflow="kernel-worker"):
        self.artifacts[id] = artifacts or {}
        self.runs.append(
            {
                "id": id,
                "run_attempt": attempt,
                "head_branch": "main",
                "head_sha": "a" * 40,
                "display_title": f"Example #{issue}",
                "path": f".github/workflows/{workflow}.yml",
                "status": "completed" if conclusion else "in_progress",
                "conclusion": conclusion,
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-01T01:00:00Z",
                "run_started_at": "2026-12-01T00:00:00Z",
            }
        )

    def list(self, path, key=None):
        if key == "workflow_runs":
            return [run for run in self.runs if f"/{Path(run['path']).name}/" in path]
        return self.comments

    def get(self, path):
        return {"permission": "write"} if path.startswith("collaborators/") else {"state": "open"}

    def send(self, method, path, body):
        if method == "POST":
            self.comments.append(comment(2, body["body"], BOT))
        else:
            assert path == "issues/comments/2"
            self.dashboard.update(body)

    def list_artifacts(self, run_id):
        """An artifact without files is expired."""
        return [
            {"name": name, "expired": files is None, "files": files}
            for name, files in self.artifacts[int(run_id)].items()
        ]

    def download_artifact(self, artifact, directory):
        self.downloads.append(artifact["name"])
        if artifact["files"] == "unreadable":
            raise GitHubError("gone")
        for file, text in artifact["files"].items():
            path = Path(directory, file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def draw(self):
        refresh_dashboard(self, 42, self.cache)
        return self.dashboard["body"]

    @property
    def dashboard(self):
        return next(comment for comment in self.comments if comment["id"] == 2)


TIME = "2026-12-01T00:59:00Z"


def comment(id, body, author="someone", type=None):
    user = {"login": author, "type": type or ("Bot" if author == BOT else "User")}
    url = f"https://github.com/o/r/issues/42#issuecomment-{id}"
    return {"id": id, "user": user, "body": body, "created_at": TIME, "updated_at": TIME, "html_url": url}


def progress(target, **facts):
    return {"progress.jsonl": json.dumps({"target": target, "at": "2026-12-22 01:02:03", **facts}) + "\n"}


def plan(*ids, why="the gate is slow", **fields):
    return {"plan.json": json.dumps({"targets": [{"id": id, **fields} for id in ids], "reason": why})}


def result(id, outcome="success", reason="done", **details):
    return {f"{id}.json": json.dumps({"outcome": outcome, "reason": reason, "details": details})}


def ask(repository, text, id=5, time="2026-12-01T01:30:00Z"):
    question = comment(id, f"## {text}\n\nmore", "aklr-shepherd[bot]", type="Bot")
    repository.comments.append({**question, "created_at": time})


def test_each_group_shows_its_newest_snapshot_of_any_attempt():
    repository = Repository()
    a, b = progress("a", stage="benchmarking"), progress("b", stage="tuning")
    b["progress.jsonl"] = f'{{"target": "b", "sta\n{b["progress.jsonl"]}'
    artifacts = {
        "plan": plan("a", "b"),
        "snapshot-0-1-final": progress("a", stage="old"),
        "snapshot-0-2-9": progress("a", stage="old"),
        "snapshot-0-2-10": a,
        # Its job was not rerun.
        "snapshot-1-1-3": progress("b", stage="old"),
        "snapshot-1-1-final": b,
        "snapshot-2-2-1": None,
        "snapshot-3-2-1": {},
    }
    repository.add_run(7, attempt=2, artifacts=artifacts)
    body = repository.draw()
    assert "0 of 2 tasks ended" in body and "| old |" not in body
    assert "| 🔄 [a](https://github.com/o/r/actions/runs/7) | the gate is slow | benchmarking |" in body
    assert "[b](https://github.com/o/r/actions/runs/7) | the gate is slow | tuning |" in body


def test_a_scenario_adds_columns_of_its_own():
    repository = Repository()
    lines = [
        {"target": "a", "stage": "measuring", "columns": {"Round": 3, "Total | gain": "6"}},
        {"target": "a", "stage": "profiling"},
        {"target": "b", "stage": "waiting"},
    ]
    log = {"progress.jsonl": "\n".join(map(json.dumps, lines))}
    repository.add_run(7, artifacts={"plan": plan("a", "b"), "snapshot-0-1-1": log})
    body = repository.draw()
    assert r"| Task | Why | Progress | Round | Total \| gain |" in body
    # They stay until the target reports others.
    assert "| profiling | 3 | 6 |" in body and "| waiting | - | - |" in body


def test_what_an_agent_wrote_cannot_mention_link_or_break_the_table():
    repository = Repository()
    why = "x` | [link](https://evil)\n@someone fixes #7 <b>"
    repository.add_run(7, artifacts={"plan": plan("b", why=why)})
    ask(repository, "Decision needed: @someone <img>")
    body = repository.draw()
    assert "@someone" not in body and "#7" not in body and "https://evil" not in body and "<img>" not in body
    assert r"x\` \| \[link\]\(https\:\/\/evil\)" in body


def test_every_refresh_draws_the_newest_run_of_each_target_in_one_comment():
    repository = Repository()
    repository.add_run(7, conclusion="failure", artifacts={"plan": plan("a")})
    repository.add_run(
        8, conclusion="success", artifacts={"plan": plan("a"), "snapshot-0-1-final": result("a")}
    )
    repository.add_run(9, conclusion="cancelled", artifacts={"plan": plan("b")})
    repository.add_run(
        10, conclusion="failure", artifacts={"refused": {"refused.txt": "run 8 is working on a"}}
    )
    repository.add_run(12, issue=43)
    repository.draw()
    body = repository.draw()
    assert len(repository.comments) == 2
    assert "3 of 3 tasks ended" in body and "runs/7" not in body and "runs/12" not in body
    assert "[a](https://github.com/o/r/actions/runs/8) | ✅ done | done |" in body
    assert "[b](https://github.com/o/r/actions/runs/9) | ⏹️ cancelled |" in body
    assert "| 🚫 not started | run 8 is working on a |" in body


@pytest.mark.parametrize(
    "conclusion, outcome, state",
    [
        (None, None, "running"),
        (None, "success", "success"),
        # The next attempt runs it again.
        (None, "interrupted", "running"),
        ("success", "unmet", "unmet"),
        ("failure", "failure", "failure"),
        ("failure", None, "failure"),
        # Its result could not be committed.
        ("failure", "success", "failure"),
    ],
)
def test_the_state_of_a_target_comes_from_its_result_and_its_run(conclusion, outcome, state):
    repository = Repository()
    snapshot = {"snapshot-0-1-final": result("a", outcome)} if outcome else {}
    repository.add_run(7, conclusion=conclusion, artifacts={"plan": plan("a"), **snapshot})
    [target], _ = read_run(worker_runs(repository, 42)[0])
    assert target.state == state


def test_a_thread_without_a_run_gets_no_dashboard():
    repository = Repository()
    refresh_dashboard(repository, 42, repository.cache)
    assert len(repository.comments) == 1


def test_a_finished_run_is_read_once_for_each_attempt():
    repository = Repository()
    done = {"plan": plan("a"), "snapshot-0-1-final": result("a", reason="first")}
    repository.add_run(7, conclusion="success", artifacts=done)
    repository.add_run(8, artifacts={"plan": plan("b")})
    repository.draw()
    repository.downloads.clear()
    assert "first" in repository.draw()
    assert repository.downloads == ["plan"]
    repository.runs[0]["run_attempt"] = 2
    repository.artifacts[7]["snapshot-0-2-final"] = result("a", reason="second")
    assert "second" in repository.draw()


def test_a_run_whose_snapshot_could_not_be_read_is_read_again():
    repository = Repository()
    artifacts = {"plan": plan("a"), "snapshot-0-1-final": "unreadable"}
    repository.add_run(7, conclusion="success", artifacts=artifacts)
    assert "❌ failed" in repository.draw()
    artifacts["snapshot-0-1-final"] = result("a")
    assert "✅ done" in repository.draw()


def test_a_long_thread_keeps_what_runs_and_drops_the_oldest_details():
    repository = Repository()
    for id in range(1, 400):
        target = f"target-{id}"
        artifacts = {"plan": plan(target), "snapshot-0-1-final": result(target, reason="long " * 100)}
        repository.add_run(id, conclusion="success", artifacts=artifacts)
    repository.add_run(400, artifacts={"plan": plan("working")})
    body = repository.draw()
    assert len(body) < 65_536
    assert (
        "[working]" in body
        and r"target\-399]" in body
        and r"target\-1]" not in body
        and "are not listed" in body
    )


def test_a_question_is_shown_until_a_person_answers():
    repository = Repository()
    repository.add_run(7, artifacts={"plan": plan("a")})
    assert "Nothing for you to do" in repository.draw()
    # Only a comment of Shepherd counts.
    repository.comments.append(comment(4, "## Decision needed: fake"))
    assert "Nothing for you to do" in repository.draw()
    ask(repository, "Decision needed: continue with TLX?")
    ask(repository, "Decision needed: allow a setting?", id=6)
    body = repository.draw()
    assert "[!IMPORTANT]" in body and "issuecomment-5" in body and "allow a setting" in body
    repository.comments.append({**comment(7, "/shepherd yes"), "created_at": "2026-12-01T02:00:00Z"})
    assert "Nothing for you to do" in repository.draw()


def test_information_is_nothing_to_do_and_hides_no_question():
    repository = Repository()
    repository.add_run(7, artifacts={"plan": plan("a")})
    ask(repository, "For your information: the goal is out of reach")
    assert "Nothing for you to do" in repository.draw()
    ask(repository, "Decision needed: allow a setting?", id=6)
    ask(repository, "For your information: the goal is out of reach", id=8)
    body = repository.draw()
    assert "allow a setting" in body and "out of reach" not in body


def test_the_end_of_a_request_is_shown_until_a_person_goes_on():
    repository = Repository()
    repository.add_run(7, conclusion="success", artifacts={"plan": plan("a")})
    ask(repository, "Request finished: goal reached")
    body = repository.draw()
    assert "**Request finished: goal reached**" in body and "Nothing for you to do" not in body
    repository.comments.append({**comment(7, "/shepherd go on"), "created_at": "2026-12-01T02:00:00Z"})
    assert "Request finished" not in repository.draw()


def test_the_form_of_a_comment_has_the_headings_that_the_dashboard_looks_for():
    form = (Path(facts.__file__).parent / "comment.md").read_text()
    assert [heading for heading, _ in facts.NOTE_HEADING.findall(form)] == [facts.QUESTION, facts.ENDING]


def test_a_stopped_request_says_how_it_goes_on():
    repository = Repository()
    repository.add_run(7, conclusion="cancelled")
    assert "Nothing new starts" not in repository.draw()
    repository.comments.append(comment(3, "/shepherd stop"))
    assert (
        "Nothing new starts.** a person stopped the request; `/shepherd` and what to do" in repository.draw()
    )


KERNEL = "aklr/plugins/a/impls/flydsl/gate/1b.json"


def round_details(number, gain, total, trials=(), candidates=(), goal=0.1):
    return {
        "round": number,
        "metric": "tput_per_gpu",
        "goal": goal,
        "gain": gain,
        "total_gain": total,
        "trials": list(trials),
        "candidates": list(candidates),
    }


def request_with_a_round():
    """A baseline of another scenario's Worker, a kernel, the round that kept it, and what goes on."""
    repository = Repository()
    repository.add_run(
        6,
        conclusion="success",
        artifacts={"plan": plan("baseline"), "snapshot-0-1-final": result("baseline")},
    )
    point = {"axes": {"m": 1, "n": 2}, "speedup": 1.2, "microseconds": 50, "over_served": None}
    kernel = result("gate", points=[point], delivered=KERNEL)
    served = [{"axes": {"n": 2, "m": 1}, "microseconds": 40}]
    artifacts = {"plan": plan("gate", schema="gate", served=served), "snapshot-0-1-final": kernel}
    repository.add_run(7, conclusion="success", artifacts=artifacts)
    trial = {"tested": ["flydsl/gate/1b", "flydsl/norm/2c"], "kept": False, "gains": {"tput_per_gpu": -0.02},
             "reason": "worse beyond the noise: tput_per_gpu, p90_ttft_ms"}  # fmt: skip
    details = round_details(1, 0.03, 0.03, [trial], [{"run": 7, "path": KERNEL}])
    artifacts = {
        "plan": plan("e2e", why="does the gate help"),
        "snapshot-0-1-final": result("e2e", **details),
    }
    repository.add_run(8, workflow="inference-worker", conclusion="success", artifacts=artifacts)
    return repository


def test_an_inference_request_shows_its_gain_and_what_each_round_decided():
    body = request_with_a_round().draw()
    assert "## Throughput per GPU +3.0%, 7.0% short of the goal of +10.0%" in body
    assert (
        r"[Round 1](https://github.com/o/r/actions/runs/8) | does the gate help | +3.0% | **+3.0%** | 2 tested, 0 kept |"
        in body
    )
    # Faster alone, and slower than what the trace showed.
    row = r"[gate](https://github.com/o/r/actions/runs/7) | 1.200x | 0.800x | -2.0% (2 together) | ❌ dropped: worse beyond the noise\: tput\_per\_gpu\, p90\_ttft\_ms |"
    assert row in body and "| `flydsl/norm/2c` | - | - |" in body


def test_an_inference_request_shows_what_the_baseline_measured_and_the_gain_over_it():
    """The baseline of issue 193: a gain of 0% alone said nothing."""
    repository = Repository()
    values = {"tput_per_gpu": 3713.16, "p90_tpot_ms": 4.528, "p99_e2el_ms": 9000.0}
    measured = {
        "metric": "p90_tpot_ms",
        "judged": ["p90_tpot_ms", "tput_per_gpu"],
        "concurrency": 16,
        "noise": {"tput_per_gpu": 0.0098, "p90_tpot_ms": 0.011, "p99_e2el_ms": 0.1},
    }
    first = {**round_details(1, 0.0, 0.0), **measured, "baseline": values, "metrics": values}
    artifacts = {"plan": plan("e2e"), "snapshot-0-1-final": result("e2e", **first)}
    repository.add_run(7, workflow="inference-worker", conclusion="success", artifacts=artifacts)
    body = repository.draw()
    assert r"## Baseline measured: p90\_tpot\_ms 4.53 ms, to improve by 10.0%" in body
    assert "### Measured at concurrency 16" in body and "Gain so far" not in body
    assert r"| **p90\_tpot\_ms** | 4.53 ms | 1.1% |" in body
    assert "| Throughput per GPU | 3,713.16 | 1.0% |" in body and "e2el" not in body

    repository.add_run(8, workflow="inference-worker", artifacts={"plan": plan("e2e")})
    assert "waits for a machine or is being prepared" in repository.draw()
    # As in issue 193, the second machine was a fifth faster than the first, with the same version.
    second = {**round_details(2, 0.05, 0.05), **measured, "metrics": {**values, "p90_tpot_ms": 3.4}}
    second["total_gains"] = {"p90_tpot_ms": 0.05, "tput_per_gpu": 0.02}
    repository.runs[-1].update(status="completed", conclusion="success")
    repository.artifacts[8]["snapshot-0-1-final"] = result("e2e", **second)
    body = repository.draw()
    assert r"| **p90\_tpot\_ms** | 4.53 ms | 1.1% | +5.0% |" in body and "3.40 ms" not in body
    assert "| Throughput per GPU | 3,713.16 | 1.0% | +2.0% |" in body


def test_a_finished_kernel_waits_for_a_round_and_a_rejected_one_does_not():
    repository = request_with_a_round()
    point = {"axes": {"m": 1}, "speedup": 1.3, "microseconds": None, "over_served": None}
    done = {
        "plan": plan("norm", schema="norm"),
        "snapshot-0-1-final": result("norm", points=[point], delivered="n"),
    }
    repository.add_run(9, conclusion="success", artifacts=done)
    refused = {
        "plan": plan("bmm", schema="bmm"),
        "snapshot-0-1-final": result("bmm", "unmet", "too slow", points=[], delivered=None),
    }
    repository.add_run(10, conclusion="success", artifacts=refused)
    body = repository.draw()
    assert (
        "| ⏳ [norm](https://github.com/o/r/actions/runs/9) | the gate is slow | awaiting end-to-end test | 1.300x | unknown |"
        in body
    )
    assert (
        "Other ended tasks (2)" in body
        and "[bmm](https://github.com/o/r/actions/runs/10) | ➖ target not met | too slow |" in body
    )


def test_a_round_that_was_not_committed_and_a_delivery_do_not_change_the_gain():
    repository = request_with_a_round()
    lost = {"plan": plan("e2e"), "snapshot-0-1-final": result("e2e", **round_details(2, 0.5, 0.5))}
    repository.add_run(9, workflow="inference-worker", conclusion="failure", artifacts=lost)
    details = {**round_details(1, None, 0.4), "mode": "delivery", "accuracy": "pass"}
    delivery = {"plan": plan("e2e"), "snapshot-0-1-final": result("e2e", **details)}
    repository.add_run(10, workflow="inference-worker", conclusion="success", artifacts=delivery)
    body = repository.draw()
    assert "## Throughput per GPU +3.0%" in body and "+50.0%" not in body
    assert "[Delivery acceptance]" in body and "accuracy: pass" in body


def test_a_request_without_an_inference_worker_keeps_the_default_look():
    repository = Repository()
    repository.add_run(7, artifacts={"plan": plan("a", schema="gemm")})
    assert "## 0 of 1 tasks ended" in repository.draw()


def read_files(directory):
    return {
        str(path.relative_to(directory)): path.read_text() for path in directory.rglob("*") if path.is_file()
    }


def test_a_new_request_finds_the_newest_checkpoints_of_its_thread(tmp_path):
    repository = Repository()
    first = {
        "snapshot-0-1-1": {"checkpoints/a": "a-7"},
        "snapshot-diagnosis-1-final": {"checkpoints/b": "b-7", "b.json": "{}"},
    }
    repository.add_run(7, conclusion="failure", artifacts=first)
    # One unreadable snapshot does not hide the others.
    second = {"snapshot-0-1-1": "unreadable", "snapshot-1-1-final": {"checkpoints/b": "b-8"}}
    repository.add_run(8, conclusion="failure", artifacts=second)
    repository.add_run(9, issue=43, artifacts={"snapshot-0-1-1": {"checkpoints/a": "other"}})
    runs = worker_runs(repository, 42)
    assert [run.id for run in runs] == [7, 8]
    download_checkpoints(runs, tmp_path / "checkpoints")
    assert read_files(tmp_path / "checkpoints") == {"a": "a-7", "b": "b-8"}


def test_a_run_takes_the_checkpoints_of_the_runs_before_it(monkeypatch, tmp_path):
    repository = Repository()
    repository.add_run(7, artifacts={"snapshot-0-1-1": {"checkpoints/a": "earlier"}})
    repository.add_run(11, artifacts={"snapshot-0-1-1": {"checkpoints/a": "its own"}})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_RUN_ID", "11")
    monkeypatch.setattr(checkpoint, "Repository", lambda name: repository)
    monkeypatch.setattr(sys, "argv", ["checkpoint", "--issue", "42"])
    checkpoint.main()
    assert read_files(tmp_path / "checkpoints") == {"a": "earlier"}


def test_the_results_of_a_run_come_from_the_newest_snapshot_of_every_group(tmp_path):
    repository = Repository()
    artifacts = {
        "snapshot-0-1-final": {"a.json": "old"},
        "snapshot-0-2-1": {"a.json": "new", **progress("a", stage="x")},
        "snapshot-1-1-final": {"b.json": "b", "checkpoints/b": "round-1"},
    }
    repository.add_run(7, attempt=2, artifacts=artifacts)
    download_results(repository, "7", tmp_path / "results")
    assert read_files(tmp_path / "results") == {"a.json": "new", "b.json": "b", "checkpoints/b": "round-1"}
