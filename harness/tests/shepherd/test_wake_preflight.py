import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "harness/automations/shepherd/scripts/wake_preflight.py"
TOKEN = "github-token"
RUN_ON_SAFE_PATH = ".github/workflows/run-on-safe.yml"
WAKE_RUN_ID = "900"
APP = "aklr-shepherd[bot]"


class FakeGitHubHandler(BaseHTTPRequestHandler):
    """GitHub's REST API for the repository r/r: issues, run-on-safe's runs, and the runs of shepherd-wake with
    their jobs and attempts."""

    def log_message(self, *args):
        pass

    def respond(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        state, url = self.server.state, urlsplit(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.respond(401, {"message": "Bad credentials"})
        state["calls"].append(path)
        path = path.removeprefix("/repos/r/r")
        parts = path.strip("/").split("/")
        if parts[:1] == ["issues"] and len(parts) == 2 and parts[1] in state["issues"]:
            return self.respond(200, state["issues"][parts[1]])
        if parts[:1] == ["collaborators"] and parts[2:] == ["permission"]:
            role = state["roles"].get(parts[1])
            if role is None:
                return self.respond(404, {"message": f"{parts[1]} is not a user"})
            permission = {"maintain": "write", "triage": "read"}.get(role, role)
            return self.respond(200, {"permission": permission, "role_name": role})
        if path == "/actions/workflows/shepherd-wake.yml/runs":
            runs = state["wake_runs"]
            if int(query.get("page", ["1"])[0]) > 1:
                runs = []
            return self.respond(200, {"total_count": len(state["wake_runs"]), "workflow_runs": runs})
        if parts[:2] == ["actions", "runs"] and len(parts) == 3 and parts[2] in state["runs"]:
            return self.respond(200, state["runs"][parts[2]])
        if parts[:2] == ["actions", "runs"] and parts[3:4] == ["attempts"] and len(parts) == 5:
            attempt = state["wake_attempts"].get((parts[2], parts[4]))
            return self.respond(200, attempt) if attempt else self.respond(404, {"message": path})
        if parts[:2] == ["actions", "runs"] and parts[3:] == ["jobs"]:
            if query.get("filter") != ["all"]:
                return self.respond(400, {"message": "every attempt's jobs are asked for"})
            jobs = state["wake_jobs"].get(parts[2], [])
            return self.respond(200, {"total_count": len(jobs), "jobs": jobs})
        return self.respond(404, {"message": path})


def campaign_run(run_id="123", attempt=2, **more):
    return {
        "id": int(run_id),
        "run_attempt": attempt,
        "status": "completed",
        "conclusion": "success",
        "path": RUN_ON_SAFE_PATH,
        "head_branch": "main",
        "event": "workflow_dispatch",
        "display_title": "campaign #42 abc x2",
        "repository": {"full_name": "r/r"},
        "head_repository": {"full_name": "r/r"},
        **more,
    }


@pytest.fixture
def github():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHubHandler)
    server.state = {
        "calls": [],
        "issues": {"42": {"number": 42, "state": "open", "labels": [{"name": "shepherd:running"}]}},
        "runs": {"123": campaign_run()},
        "wake_runs": [],
        "wake_jobs": {},
        "wake_attempts": {},
        "roles": {APP: "write", "maintainer": "maintain", "reader": "read", "other[bot]": "write"},
    }
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server
    server.shutdown()


def completed_event(**more):
    """The payload of workflow_run.completed for run-on-safe's run 123, attempt 2."""
    return {"action": "completed", "workflow_run": campaign_run(**more)}


def preflight(tmp_path, github, event_name, event, actor=APP, attempt="1", script=SCRIPT):
    """Run `wake_preflight.py preflight` as the workflow's step does and return its outputs and its result."""
    event_path, output = tmp_path / "event.json", tmp_path / "output"
    event_path.write_text(json.dumps(event))
    output.write_text("")
    env = {
        "PATH": "/usr/bin:/bin",
        "GITHUB_API_URL": f"http://127.0.0.1:{github.server_address[1]}",
        "GITHUB_REPOSITORY": "r/r",
        "GITHUB_RUN_ID": WAKE_RUN_ID,
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_ACTOR": actor,
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_OUTPUT": str(output),
        "GH_TOKEN": TOKEN,
    }
    process_result = subprocess.run(
        [sys.executable, "-I", str(script), "preflight", "--allowed-bot", APP],
        env=env,
        capture_output=True,
        text=True,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
    return outputs, process_result


def test_completed_campaign_run_resumes_running_issue(tmp_path, github):
    outputs, process_result = preflight(tmp_path, github, "workflow_run", completed_event())

    assert process_result.returncode == 0, process_result.stderr
    assert outputs == {
        "resume": "true",
        "issue": "42",
        "run_id": "123",
        "attempt": "2",
    }


@pytest.mark.parametrize("conclusion", ["success", "failure", "timed_out", "cancelled"])
def test_any_attempt_end_resumes_that_attempt(tmp_path, github, conclusion):
    # A rerun's end wakes for its own attempt: the request and the attempt are what the pass is routed by.
    github.state["runs"]["123"].update(run_attempt=3, conclusion=conclusion)

    outputs, process_result = preflight(
        tmp_path, github, "workflow_run", completed_event(attempt=3, conclusion=conclusion)
    )

    assert process_result.returncode == 0, process_result.stderr
    assert outputs == {"resume": "true", "issue": "42", "run_id": "123", "attempt": "3"}


def test_preflight_needs_only_shared_github_modules(tmp_path, github):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("wake_preflight.py", "github_api.py", "run_on_safe_status.py"):
        (scripts / name).write_bytes((SCRIPT.parent / name).read_bytes())
    outputs, process_result = preflight(
        tmp_path, github, "workflow_run", completed_event(), script=scripts / "wake_preflight.py"
    )
    assert process_result.returncode == 0, process_result.stderr
    assert outputs["resume"] == "true" and outputs["issue"] == "42"


def rerun(state):
    state["runs"]["123"]["run_attempt"] = 3
    state["runs"]["123"]["status"] = "queued"


@pytest.mark.parametrize(
    "change",
    [
        rerun,
        lambda state: state["runs"]["123"].update(path=".github/workflows/other.yml"),
        lambda state: state["runs"]["123"].update(head_branch="feature"),
        lambda state: state["runs"]["123"].update(event="push"),
        lambda state: state["runs"]["123"].update(head_repository={"full_name": "fork/r"}),
        lambda state: state["runs"]["123"].update(display_title="not a campaign"),
        lambda state: state["issues"]["42"].update(labels=[{"name": "shepherd:done"}]),
        lambda state: state["issues"]["42"].update(pull_request={"url": "u"}),
    ],
    ids=[
        "rerun",
        "other-path",
        "other-branch",
        "not-dispatched",
        "fork",
        "untitled",
        "not-running",
        "pull-request",
    ],  # fmt: skip
)
def test_stale_or_foreign_completion_does_not_resume(tmp_path, github, change):
    change(github.state)

    outputs, process_result = preflight(tmp_path, github, "workflow_run", completed_event())

    assert process_result.returncode == 0, process_result.stderr
    assert outputs == {"resume": "false"}
    assert "not resumed:" in process_result.stdout


def test_closed_running_request_is_resumed(tmp_path, github):
    # The shepherd's own pass lists shepherd:running issues of every state, to finish a closed one's work.
    github.state["issues"]["42"]["state"] = "closed"

    outputs, process_result = preflight(tmp_path, github, "workflow_run", completed_event())

    assert process_result.returncode == 0, process_result.stderr
    assert outputs["resume"] == "true" and outputs["issue"] == "42"


@pytest.mark.parametrize(
    ("actor", "resumes"),
    [
        (APP, True),
        ("maintainer", True),
        ("reader", False),
        ("other[bot]", False),
        ("gone[bot]", False),
        ("stranger", False),
    ],  # fmt: skip
    ids=["allowed-bot", "maintainer", "reader", "bot-not-allowed", "bot-not-installed", "not-a-collaborator"],
)
def test_only_allowed_bot_or_writer_can_wake(tmp_path, github, actor, resumes):
    outputs, process_result = preflight(tmp_path, github, "workflow_run", completed_event(), actor=actor)

    assert outputs.get("resume") == ("true" if resumes else "false"), process_result.stdout
    assert process_result.returncode == (0 if resumes else 1), process_result.stderr


@pytest.mark.parametrize(
    ("event_name", "event"),
    [
        ("workflow_dispatch", {"inputs": {"run_id": "123", "run_attempt": "2"}, "ref": "refs/heads/main"}),
        ("schedule", {"schedule": "*/30 * * * *"}),
        ("workflow_run", {"action": "requested", "workflow_run": campaign_run(status="queued")}),
        ("workflow_run", {"action": "in_progress", "workflow_run": campaign_run(status="in_progress")}),
    ],
    ids=["timer-dispatch", "schedule", "requested", "in-progress"],
)
def test_only_campaign_run_completion_wakes(tmp_path, github, event_name, event):
    # No timer and no scan: a run's end is the one wake, its queue deadline included, which the run's own
    # step budget turns into that end.
    outputs, process_result = preflight(tmp_path, github, event_name, event)

    assert process_result.returncode == 1
    assert outputs == {"resume": "false"}
    assert "refused:" in process_result.stdout
    assert not [call for call in github.state["calls"] if "/collaborators/" not in call]


@pytest.mark.parametrize(
    "run",
    [{"id": "123/../1"}, {"id": True}, {"run_attempt": "2"}, {"run_attempt": 0}],
    ids=["path-in-id", "bool-id", "string-attempt", "zero-attempt"],
)
def test_malformed_run_is_refused_before_github_call(tmp_path, github, run):
    outputs, process_result = preflight(tmp_path, github, "workflow_run", completed_event(**run))

    assert process_result.returncode == 1
    assert outputs == {"resume": "false"}
    assert not [call for call in github.state["calls"] if "/collaborators/" not in call]


def earlier_wake(state, run_id, title, *attempts):
    """A run of shepherd-wake titled by its wake: per attempt, how its call's agent job and the attempt ended."""
    state["wake_runs"].append({"id": run_id, "display_title": title, "run_attempt": len(attempts)})
    jobs = []
    for number, (agent, conclusion) in enumerate(attempts, start=1):
        jobs.append(
            {"name": "preflight", "run_attempt": number, "status": "completed", "conclusion": "success"}
        )
        if agent:
            jobs.append({"name": "resume / agent", "run_attempt": number, "status": "completed",
                         "conclusion": agent})  # fmt: skip
        state["wake_attempts"][(str(run_id), str(number))] = {"run_attempt": number, "conclusion": conclusion}
    state["wake_jobs"][str(run_id)] = [{"id": index, **job} for index, job in enumerate(jobs)]


KEY = "shepherd-wake 123-2 completed"


@pytest.mark.parametrize(
    ("earlier", "mine", "resumes"),
    [
        ([(KEY, ("success", "success"))], [], False),
        ([(KEY, ("success", "failure"))], [], True),
        ([(KEY, ("failure", "failure"))], [], True),
        ([(KEY, (None, "success"))], [], True),
        ([(KEY, ("success", "failure"), ("failure", "failure"))], [], True),
        ([(KEY, ("success", "success"), (None, "failure"))], [], False),
        (
            [
                ("shepherd-wake 123-1 completed", ("success", "success")),
                ("shepherd-wake 1234-2 completed", ("success", "success")),
            ],
            [],
            True,
        ),  # fmt: skip
        ([], [("success", "success")], False),
        ([], [("success", "failure")], True),
    ],
    ids=[
        "resumed",
        "safe-outputs-failed",
        "agent-failed",
        "not-resumed-then",
        "neither-attempt",
        "an-earlier-attempt",
        "other-wakes",
        "this-runs-earlier-attempt",
        "this-runs-failed-attempt",
    ],  # fmt: skip
)
def test_already_resumed_wake_is_not_resumed_again(tmp_path, github, earlier, mine, resumes):
    for run_id, (title, *attempts) in enumerate(earlier, start=800):
        earlier_wake(github.state, run_id, title, *attempts)
    # This run's own attempt in progress, after its earlier ones: a rerun of the run, as a person starts it.
    earlier_wake(github.state, int(WAKE_RUN_ID), KEY, *mine, ("success", None))

    outputs, process_result = preflight(
        tmp_path, github, "workflow_run", completed_event(), attempt=str(len(mine) + 1)
    )

    assert process_result.returncode == 0, process_result.stderr
    assert outputs["resume"] == ("true" if resumes else "false"), process_result.stdout
