import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from replayed_jobs import running_execute, waiting_execute

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "harness/automations/shepherd/scripts/wake.py"
TOKEN = "github-token"
RUN_ON_SAFE_PATH = ".github/workflows/run-on-safe.yml"
WAKE_RUN_ID = "900"
APP = "aklr-shepherd[bot]"


class FakeGitHubHandler(BaseHTTPRequestHandler):
    """GitHub's REST API for the repository r/r: issues, run-on-safe's runs and their jobs, and the runs of
    shepherd-wake with theirs."""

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
        if parts[:2] == ["actions", "runs"] and parts[3:4] == ["attempts"] and parts[5:] == ["jobs"]:
            key = (parts[2], parts[4])
            state["job_reads"].append(time.monotonic())
            jobs = state["jobs"].get(key, [])
            if len(state["job_reads"]) > 1 and key in state["then"]:
                jobs = state["then"][key]
            return self.respond(200, {"total_count": len(jobs), "jobs": jobs})
        if parts[:2] == ["actions", "runs"] and parts[3:4] == ["attempts"] and len(parts) == 5:
            found = state["wake_attempts"].get((parts[2], parts[4]))
            return self.respond(200, found) if found else self.respond(404, {"message": path})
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
        "runs": {"123": campaign_run(), WAKE_RUN_ID: wake_run()},
        "jobs": {},
        "then": {},
        "job_reads": [],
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


def wake_run(minutes_ago=361):
    """This run of shepherd-wake, dispatched when its campaign submitted its pod, so long ago. GitHub writes
    whole seconds, so the run is no younger than this."""
    created = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    return {
        "id": int(WAKE_RUN_ID),
        "event": "workflow_dispatch",
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def dispatch_event(**inputs):
    """The payload of the workflow_dispatch provision makes: run 123's attempt 2, as strings."""
    return {"inputs": {"run_id": "123", "run_attempt": "2", **inputs}, "ref": "refs/heads/main"}


def waiting_for_its_runner(state, execute="queued", **more):
    """Run 123's attempt 2 has started its pod, whose runner has not taken the campaign's job."""
    state["runs"]["123"].update(status="in_progress", conclusion=None)
    state["jobs"][("123", "2")] = [
        {"id": 1, "name": "provision", "status": "completed", "conclusion": "success"},
        {"id": 2, "name": "publish-track", "status": "completed", "conclusion": "success"},
        {
            "id": 3,
            "name": "execute",
            "status": execute,
            "conclusion": None,
            "runner_id": None,
            "runner_name": None,
            "steps": [],
            **more,
        },  # fmt: skip
    ]


def preflight(tmp_path, github, event_name, event, actor=APP, attempt="1", pickup="0", script=SCRIPT):
    """Run `wake.py preflight` as the workflow's step does and return its outputs and its result."""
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
    done = subprocess.run(
        [sys.executable, "-I", str(script), "preflight", "--allowed-bot", APP, "--pickup-seconds", pickup],
        env=env,
        capture_output=True,
        text=True,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
    return outputs, done


def test_a_completed_campaign_run_resumes_its_running_issue(tmp_path, github):
    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event())

    assert done.returncode == 0, done.stderr
    assert outputs == {
        "resume": "true",
        "issue": "42",
        "run_id": "123",
        "attempt": "2",
        "reason": "completed",
    }


def test_the_wake_needs_only_the_shared_github_modules_beside_it(tmp_path, github):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("wake.py", "github_api.py", "run_on_safe.py"):
        (scripts / name).write_bytes((SCRIPT.parent / name).read_bytes())
    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event(), script=scripts / "wake.py")
    assert done.returncode == 0, done.stderr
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
def test_a_completion_of_a_superseded_or_foreign_run_or_of_an_idle_request_does_not_resume(
    tmp_path, github, change
):
    change(github.state)

    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event())

    assert done.returncode == 0, done.stderr
    assert outputs == {"resume": "false"}
    assert "not resumed:" in done.stdout


def test_a_closed_request_still_labeled_running_is_resumed_as_the_shepherds_pass_takes_it(tmp_path, github):
    # The shepherd's own pass lists shepherd:running issues of every state, to finish a closed one's work.
    github.state["issues"]["42"]["state"] = "closed"

    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event())

    assert done.returncode == 0, done.stderr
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
def test_only_an_allowed_active_bot_or_a_writer_can_wake_the_shepherd(tmp_path, github, actor, resumes):
    waiting_for_its_runner(github.state)

    for event_name, event in (("workflow_run", completed_event()),
                              ("workflow_dispatch", dispatch_event())):  # fmt: skip
        outputs, done = preflight(tmp_path, github, event_name, event, actor=actor)

        assert outputs.get("resume") == ("true" if resumes else "false"), (event_name, done.stdout)
        assert done.returncode == (0 if resumes else 1), (event_name, done.stderr)


def test_a_due_queue_timeout_resumes_the_issue_while_its_campaign_still_waits_for_its_runner(
    tmp_path, github
):
    # A pod that is Running but whose runner never came online leaves execute queued, as a pending pod does.
    waiting_for_its_runner(github.state)

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())

    assert done.returncode == 0, done.stderr
    assert outputs == {
        "resume": "true",
        "issue": "42",
        "run_id": "123",
        "attempt": "2",
        "reason": "queue_timeout",
    }
    assert "/repos/r/r/actions/runs/123/attempts/2/jobs" in github.state["calls"]
    assert len(github.state["job_reads"]) == 1


def test_a_queue_timeout_resumes_a_campaign_whose_steps_github_lists_pending(tmp_path, github):
    waiting_for_its_runner(github.state)
    github.state["jobs"][("123", "2")][-1] = {"id": 3, **waiting_execute(2)}
    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())
    assert done.returncode == 0, done.stderr
    assert outputs["resume"] == "true" and outputs["reason"] == "queue_timeout"


def replayed_running(state):
    waiting_for_its_runner(state)
    state["jobs"][("123", "2")][-1] = {"id": 3, **running_execute(2)}


def started(state):
    waiting_for_its_runner(state, execute="in_progress", runner_id=7, runner_name="shepherd-jit-0123456789ab",
                           steps=[{"name": "Set up job", "status": "in_progress"}])  # fmt: skip


@pytest.mark.parametrize(
    "change",
    [
        started,
        lambda state: waiting_for_its_runner(state, execute="completed"),
        lambda state: waiting_for_its_runner(state, steps=[{"name": "Set up job", "status": "in_progress"}]),
        lambda state: state["jobs"][("123", "2")].append(dict(state["jobs"][("123", "2")][-1], id=4)),
        lambda state: state["runs"]["123"].update(status="completed"),
        rerun,
        replayed_running,
    ],
    ids=[
        "runner-took-it",
        "campaign-ended",
        "step-started",
        "two-executes",
        "run-ended",
        "rerun",
        "replayed",
    ],
)
def test_a_queue_timeout_whose_deadline_no_longer_holds_does_not_resume(tmp_path, github, change):
    waiting_for_its_runner(github.state)
    change(github.state)

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())

    assert done.returncode == 0, done.stderr
    assert outputs == {"resume": "false"}
    assert "not resumed:" in done.stdout
    assert len(github.state["job_reads"]) <= 1


@pytest.mark.parametrize("minutes_ago", [360, 361, 24 * 60])
def test_a_queue_timeout_resumes_once_360_minutes_have_passed_since_its_dispatch(
    tmp_path, github, minutes_ago
):
    waiting_for_its_runner(github.state)
    github.state["runs"][WAKE_RUN_ID].update(wake_run(minutes_ago=minutes_ago))

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())

    assert done.returncode == 0, done.stdout + done.stderr
    assert outputs["resume"] == "true", done.stdout


@pytest.mark.parametrize("minutes_ago", [359, 300])
def test_a_queue_timeout_let_through_early_for_a_running_request_is_refused_to_fix_the_wait_timer(
    tmp_path, github, minutes_ago
):
    waiting_for_its_runner(github.state)
    github.state["runs"][WAKE_RUN_ID].update(wake_run(minutes_ago=minutes_ago))

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())

    assert done.returncode == 1
    assert outputs == {"resume": "false"}
    assert "refused:" in done.stdout
    assert "configure the environment shepherd-queue-timeout with a wait timer of 360 minutes" in done.stdout
    assert not github.state["job_reads"]


def test_an_early_queue_timeout_for_a_request_that_no_longer_runs_is_not_resumed_quietly(tmp_path, github):
    waiting_for_its_runner(github.state)
    github.state["runs"][WAKE_RUN_ID].update(wake_run(minutes_ago=300))
    github.state["issues"]["42"].update(labels=[{"name": "shepherd:done"}])

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event())

    assert done.returncode == 0, done.stderr
    assert outputs == {"resume": "false"}
    assert "not resumed:" in done.stdout


ASSIGNED = {"runner_id": 7, "runner_name": "shepherd-jit-0123456789ab"}


@pytest.mark.parametrize(
    ("first", "then", "resumes"),
    [
        (ASSIGNED, waiting_for_its_runner, True),
        (ASSIGNED, lambda state: waiting_for_its_runner(state, **ASSIGNED), True),
        ({"status": "in_progress"}, lambda state: waiting_for_its_runner(state, execute="in_progress"), True),
        (ASSIGNED, started, False),
        (ASSIGNED, lambda state: waiting_for_its_runner(state, execute="completed", **ASSIGNED), False),
    ],
    ids=["assigned-then-requeued", "still-assigned", "in-progress-no-step", "then-started", "then-ended"],
)
def test_a_job_assigned_but_not_started_is_read_once_more_after_the_pickup_window(
    tmp_path, github, first, then, resumes
):
    # A runner may be handed the job and lose it, GitHub queueing it again: one read cannot tell that from a
    # runner about to start it, so the wake waits for the window and reads the job once more.
    waiting_for_its_runner(github.state, **first)
    first_jobs = github.state["jobs"][("123", "2")]
    then(github.state)
    github.state["then"][("123", "2")] = github.state["jobs"][("123", "2")]
    github.state["jobs"][("123", "2")] = first_jobs

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", dispatch_event(), pickup="0.3")

    assert done.returncode == 0, done.stderr
    assert outputs["resume"] == ("true" if resumes else "false"), done.stdout
    first_read, second_read = github.state["job_reads"]
    assert second_read - first_read >= 0.3


@pytest.mark.parametrize(
    "inputs",
    [
        {"run_id": "0123"},
        {"run_id": "123/../../issues/1"},
        {"run_id": "12a"},
        {"run_id": ""},
        {"run_id": 123},
        {"run_id": "1" * 21},
        {"run_attempt": "0"},
        {"run_attempt": "02"},
        {"run_attempt": "2\nresume=true"},
        {"run_attempt": 2},
        {"run_attempt": None},
        {"issue": "42"},
        {"wakeup": "{}"},
    ],
    ids=[
        "padded-run-id",
        "path-in-run-id",
        "letter-in-run-id",
        "empty-run-id",
        "number-run-id",
        "long-run-id",
        "zero-attempt",
        "padded-attempt",
        "newline-in-attempt",
        "number-attempt",
        "no-attempt",
        "extra-issue",
        "extra-wakeup",
    ],  # fmt: skip
)
def test_a_dispatch_whose_inputs_are_not_exactly_a_run_and_its_attempt_is_refused_before_github_is_asked(
    tmp_path, github, inputs
):
    waiting_for_its_runner(github.state)
    event = dispatch_event(**inputs)
    event["inputs"] = {key: value for key, value in event["inputs"].items() if value is not None}

    outputs, done = preflight(tmp_path, github, "workflow_dispatch", event)

    assert done.returncode == 1
    assert outputs == {"resume": "false"}
    assert "refused:" in done.stdout
    assert not [call for call in github.state["calls"] if "/collaborators/" not in call]


@pytest.mark.parametrize(
    "run",
    [{"id": "123/../1"}, {"id": True}, {"run_attempt": "2"}, {"run_attempt": 0}],
    ids=["path-in-id", "bool-id", "string-attempt", "zero-attempt"],
)
def test_a_completion_whose_run_is_not_a_run_is_refused_before_github_is_asked(tmp_path, github, run):
    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event(**run))

    assert done.returncode == 1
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
                ("shepherd-wake 123-2 queue_timeout", ("success", "success")),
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
def test_a_wake_an_earlier_attempt_resumed_in_full_is_not_resumed_again(
    tmp_path, github, earlier, mine, resumes
):
    for run_id, (title, *attempts) in enumerate(earlier, start=800):
        earlier_wake(github.state, run_id, title, *attempts)
    # This run's own attempt in progress, after its earlier ones: a rerun of the run, as a person starts it.
    earlier_wake(github.state, int(WAKE_RUN_ID), KEY, *mine, ("success", None))

    outputs, done = preflight(tmp_path, github, "workflow_run", completed_event(), attempt=str(len(mine) + 1))

    assert done.returncode == 0, done.stderr
    assert outputs["resume"] == ("true" if resumes else "false"), done.stdout
