"""The workflows' sources are under the shepherd; .github/workflows holds only what gh-aw compiled from them."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SOURCES = sorted((SHEPHERD / "workflows").glob("*.md"))
LOCKS = REPOSITORY / ".github/workflows"
FOREMAN, PLAYBOOK, DOCTOR = "foreman", "optimize-and-deliver-kernels", "diagnose-stops"
APP = "aklr-shepherd[bot]"


def source(name):
    """A workflow's front matter and its prompt."""
    front, prompt = (SHEPHERD / f"workflows/{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
    return yaml.safe_load(front), prompt


def compiled(name):
    return yaml.safe_load((LOCKS / f"{name}.lock.yml").read_text())


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert [path.stem for path in SOURCES] == sorted([FOREMAN, PLAYBOOK, DOCTOR])
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]
    # What the compile needs beside the sources is gone when it ends.
    assert not (SHEPHERD.parent / ".github").exists()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(path):
    front, _ = source(path.stem)
    # A run reads neither the source to check the lock against, nor the prompt: YAML reads the key `on` as True.
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert front["name"] == path.stem
    assert ".github/workflows/" + path.name not in (LOCKS / f"{path.stem}.lock.yml").read_text()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_model_gateway_is_declared_to_gh_aws_api_proxy(path):
    front, _ = source(path.stem)
    # A literal URL: gh-aw splits it into the proxy's host and path when it compiles, and cannot split a variable.
    assert front["engine"]["env"] == {
        "ANTHROPIC_API_KEY": "${{ secrets.SHEPHERD_LLM_API_KEY }}",
        "ANTHROPIC_BASE_URL": "https://llm-api.amd.com/Anthropic",
    }
    # The header the gateway reads its key from is the proxy's target's, not a variable of the proxy's own.
    assert front["sandbox"]["agent"]["targets"] == {"anthropic": {"auth-header": "Ocp-Apim-Subscription-Key"}}
    jobs = compiled(path.stem)["jobs"]
    for name in ("agent", "detection"):
        runs = "\n".join(step.get("run", "") for step in jobs[name]["steps"])
        assert "--anthropic-api-base-path /Anthropic" in runs
        assert (
            r"\"anthropic\":{\"host\":\"llm-api.amd.com\",\"authHeader\":\"Ocp-Apim-Subscription-Key\"}"
            in runs
        )
        assert "SHEPHERD_LLM_BASE_URL" not in json.dumps(jobs[name])


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_step_written_by_hand_uses_an_action_at_the_version_gh_aw_does(path):
    # A lock's jobs share runners: an action the source names follows the version gh-aw pins for its own steps.
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    pins = {}
    for action, sha in re.findall(r"uses: (\S+)@([0-9a-f]{40})", lock):
        pins.setdefault(action, set()).add(sha)
    assert pins and not {action: shas for action, shas in pins.items() if len(shas) > 1}


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_no_job_on_the_shepherds_runner_runs_what_an_agent_left_in_its_checkout(path):
    # An agent's sandbox writes the runner's checkout, `.git` included: each job empties it before it checks out.
    for name, job in compiled(path.stem)["jobs"].items():
        checkouts = [
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        ]
        if job["runs-on"] == "aklr-shepherd" and checkouts:
            names = [step.get("name") for step in job["steps"]]
            assert names.index("Start from an empty workspace") < min(checkouts), name


def test_spurs_key_is_the_batch_jobs_alone_and_no_script_is_handed_the_models():
    for path in SOURCES:
        front, _ = source(path.stem)
        # No agent has a tool of spur's or a route to its cluster, and no sandbox mounts the request records.
        assert "mcp-servers" not in front
        assert "SPUR" not in json.dumps(front["network"])
        assert "state" not in json.dumps(front["sandbox"]["agent"].get("mounts", []))
        for name, job in compiled(path.stem)["jobs"].items():
            holds = "SHEPHERD_SPUR_SSH_KEY" in json.dumps(job)
            assert holds == ((path.stem, name) == (PLAYBOOK, "batch")), (path.stem, name)
    jobs = compiled(PLAYBOOK)["jobs"]
    # A batch's model access is a secret of the cluster's: no job hands the model's key to a script.
    scripted = [jobs[name] for name in ("gate", "answer_request", "batch", "progress")]
    scripted += [compiled(FOREMAN)["jobs"][name] for name in ("gate", "answer_request", "progress")]
    assert "SHEPHERD_LLM_API_KEY" not in json.dumps(scripted)


def test_the_foreman_starts_the_workflows_it_lists_and_does_an_ordinary_task_itself():
    front, prompt = source(FOREMAN)
    outputs = front["safe-outputs"]
    # All its agent may write: a workflow's start, a draft pull request, and its answer to a request's owner.
    assert set(outputs) - {"github-app", "threat-detection", "report-failure-as-issue"} == {
        "dispatch-workflow",
        "create-pull-request",
        "jobs",
    }
    # An ordinary task takes a shell, the checkout and GitHub to read: no token of the agent's writes.
    assert {"bash", "edit", "github"} == set(front["tools"]) and front["tools"]["bash"] == [":*"]
    assert front["tools"]["github"]["min-integrity"] == "approved"
    assert set(front["permissions"].values()) == {"read"}
    assert set(front["permissions"]) == {"contents", "issues", "pull-requests", "actions"}
    # What it changed is a draft against main that a person merges, and closes no issue by itself.
    pull = outputs["create-pull-request"]
    assert (pull["draft"], pull["base-branch"], pull["auto-close-issue"]) == (True, "main", False)
    # The paths are the task's: gh-aw's own protection stays, and no pull request changes a lock.
    assert not {"allowed-files", "protected-files", "allow-workflows", "auto-merge"} & set(pull)
    # It answers a request it did itself as a playbook's agent does, and decides nothing of a batch.
    assert list(outputs["jobs"]) == ["answer-request"]
    answer = outputs["jobs"]["answer-request"]
    assert set(answer["inputs"]) == {"issue", "rev", "message", "status"}
    assert all(field["required"] for field in answer["inputs"].values())
    assert answer["inputs"]["status"]["options"] == ["done", "needs-owner", "idle"]
    assert answer["max"] == outputs["dispatch-workflow"]["max"] == pull["max"]
    assert "needs.agent.result == 'success'" in answer["if"] and "detection_success == 'true'" in answer["if"]
    assert "`answer_request`" in prompt and "An ordinary task" in prompt
    started = outputs["dispatch-workflow"]["workflows"]
    assert sorted(started) == sorted(path.stem for path in SOURCES if path.stem != FOREMAN)
    lock = (LOCKS / f"{FOREMAN}.lock.yml").read_text()
    for name in started:
        on = source(name)[0][True]
        # A request is what a workflow is started with, and the foreman's dispatch is the shepherd App's.
        issue = on["workflow_dispatch"]["inputs"]["issue"]
        assert issue["type"] == "string" and issue.get("required", False) is (name == PLAYBOOK)
        assert set(on["workflow_dispatch"]["inputs"]) - {"issue"} == ({"run"} if name == DOCTOR else set())
        assert on["bots"] == [APP]
        # gh-aw gives the agent one tool a workflow, named after it: the prompt names the same.
        tool = name.replace("-", "_")
        assert f'"name": "{tool}"' in lock and f"`{tool}`" in prompt and f"`{name}`" in prompt
    on = front[True]
    # Every event that changes a request comes here, and a playbook's run dispatches it as it ends: none comes
    # on a timer, and none by a `workflow_run`, which gh-aw does not start in a fork.
    assert on["issues"] == {"types": ["labeled", "closed"], "names": ["shepherd"]}
    assert set(on) == {"issues", "workflow_dispatch", "bots", "stale-check"} and on["bots"] == [APP]
    jobs = compiled(FOREMAN)
    # One issue's events run in the order they came, and none cancels another's gate.
    assert jobs["concurrency"].get("cancel-in-progress") is not True and jobs["concurrency"]["queue"] == "max"
    assert "github.event.issue.number" in jobs["concurrency"]["group"]
    jobs = jobs["jobs"]
    # Closing an issue that is not a request starts no job: `names` filters only the labeled events.
    assert "contains(github.event.issue.labels.*.name, 'shepherd')" in jobs["pre_activation"]["if"]
    # The gate holds who caused the event to the members, and the agent starts only when a request needs a workflow.
    enter = next(step for step in jobs["gate"]["steps"] if step.get("id") == "enter")
    assert enter["env"]["MEMBERS"] == "${{ vars.SHEPHERD_ALLOWED_USERS }}"
    assert '"$SHEPHERD" enter' in enter["run"] and '--actor "$GITHUB_TRIGGERING_ACTOR"' in enter["run"]
    assert "gate" in jobs["agent"]["needs"] and "needs.gate.outputs.due == 'true'" in jobs["agent"]["if"]
    assert "shepherd.py handover" in front["steps"][0]["run"] and "--playbook" not in front["steps"][0]["run"]
    assert front["safe-outputs"]["report-failure-as-issue"] is False
    # The answer is recorded after gh-aw's threat detection, by a job that holds no key but the App's.
    record = jobs["answer_request"]
    assert {"agent", "detection"} <= set(record["needs"]) and answer["if"] in record["if"]
    assert '"$SHEPHERD" record' in record["steps"][-1]["run"] and "SHEPHERD_ALLOWED_USERS" not in json.dumps(
        record
    )
    # The run lets go of its requests and the owner reads the answer, whatever became of the agent.
    assert {"agent", "answer_request"} <= set(jobs["progress"]["needs"])
    assert any('"$SHEPHERD" progress' in step.get("run", "") for step in jobs["progress"]["steps"])
    # The agent's step may use its whole time and still leave the job the minutes to set up and upload its output.
    assert jobs["agent"]["timeout-minutes"] >= front["timeout-minutes"] + 15
    assert jobs["agent"]["permissions"] == {name: "read" for name in sorted(front["permissions"])}
    # A run of the foreman's that failed starts the doctor for itself, and nothing when it did not.
    assert starts(FOREMAN) == [f'[[ "$FAILED" != true ]] || {STARTS_THE_DOCTOR}']


STARTS_THE_DOCTOR = (
    'gh workflow run diagnose-stops.lock.yml --repo "$GITHUB_REPOSITORY" --ref main -f run="$GITHUB_RUN_ID"'
)


def starts(name):
    """What the last step of a run starts, once the run has let go of its requests."""
    jobs = compiled(name)["jobs"]
    progress, last = jobs["progress"], jobs["progress"]["steps"][-1]
    # After every job, whatever became of them, when the agent ran or a job failed: a gate that failed too.
    assert set(jobs) - {"progress", "conclusion", "pre_activation"} == set(progress["needs"])
    assert (
        progress["if"]
        == "always() && (needs.agent.result != 'skipped' || contains(needs.*.result, 'failure'))"
    )
    assert last["if"] == "always()" and last["env"] == {
        "GH_TOKEN": "${{ steps.app.outputs.token }}",
        "FAILED": "${{ contains(needs.*.result, 'failure') || job.status == 'failure' }}",
    }
    # As the shepherd's App, whose token may start a run; the job holds no key of spur's or of the model's.
    token = next(step for step in progress["steps"] if step.get("id") == "app")
    assert token["with"]["permission-actions"] == "write"
    assert not re.search(r"SPUR|LLM|ALLOWED_USERS", json.dumps(progress))
    return last["run"].splitlines()


def test_the_playbooks_agent_answers_through_a_safe_output_and_its_batch_is_a_job_of_the_run():
    front, _ = source(PLAYBOOK)
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == ["aklr/plugins/aiter/provider/**", "harness/skills/kernel-optimization-book/**"]
    # Only a dispatch starts a run, for one request, and runs for other requests do not wait for it.
    assert set(front[True]) == {"workflow_dispatch", "bots", "stale-check"}
    assert "github.run_id" in front["concurrency"]["group"] and "concurrency" not in front["engine"]
    # What a run reads of GitHub is in its inbox: the agent has no GitHub tool and no token that reads beyond the code.
    assert front["tools"]["github"] is False and front["permissions"] == {"contents": "read"}
    # The safe outputs are a command: an answer goes to it from a file.
    assert front["tools"]["cli-proxy"] is True
    assert "mounts" not in front["sandbox"]["agent"]
    # It answers through a safe output: the job that records runs after gh-aw's threat detection.
    answer = front["safe-outputs"]["jobs"]["answer-request"]
    assert {name for name, field in answer["inputs"].items() if field.get("required")} == {
        "issue",
        "rev",
        "message",
    }
    # A batch is its specs: the agent reports nothing of a machine.
    assert {"batch", "outcomes"} <= set(answer["inputs"]) and "batches" not in answer["inputs"]
    # One request a run, one answer: gh-aw's own limit. Its detection job succeeds whatever it found.
    assert "max" not in answer and "detection_success == 'true'" in answer["if"]
    assert "needs.agent.result == 'success'" in answer["if"]
    jobs = compiled(PLAYBOOK)["jobs"]
    record = jobs["answer_request"]
    assert {"agent", "detection"} <= set(record["needs"]) and answer["if"] in record["if"]
    assert record["steps"][-1]["timeout-minutes"] <= 15 and '"$SHEPHERD" record' in record["steps"][-1]["run"]
    # The gate looks at the dispatched request alone, as a member froze it.
    observe = next(step for step in jobs["gate"]["steps"] if step.get("id") == "observe")
    assert '--issue "$ISSUE"' in observe["run"] and observe["env"]["ISSUE"] == "${{ inputs.issue }}"
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(jobs)
    # The batch's job runs once the answer is recorded and the detection found nothing, never after a failed one.
    batch = jobs["batch"]
    assert "answer_request" in batch["needs"] and "always()" not in batch["if"]
    assert "needs.detection.outputs.detection_success == 'true'" in batch["if"]
    run, release = batch["steps"][-2:]
    assert '"$SHEPHERD" batch' in run["run"] and '"$SHEPHERD" release' in release["run"]
    # A spur job is deleted whatever became of the job that waited for it.
    assert release["if"] == "always()" and "if" not in run
    # Both reach the login node the repository names, with its host keys: a key is never sent to another host.
    for step in (run, release):
        assert step["env"]["SHEPHERD_SPUR_SSH_KEY"] == "${{ secrets.SHEPHERD_SPUR_SSH_KEY }}"
        assert step["env"]["SHEPHERD_SPUR_HOST"] == "${{ vars.SHEPHERD_SPUR_HOST }}"
        assert step["env"]["SHEPHERD_SPUR_KNOWN_HOSTS"] == "${{ vars.SHEPHERD_SPUR_KNOWN_HOSTS }}"
    # The inbox reaches the agent on the runner, with what the batch returned: the repository's artifacts are public.
    assert "shepherd-inbox" not in json.dumps(jobs)
    manual = (SHEPHERD / "RESOURCES.md").read_text().split("\n---\n")[0]
    work = yaml.safe_load(manual)["execution"]["work_dir"]
    assert work.startswith("/var/tmp/") and "upload-artifact" not in json.dumps([jobs["gate"], batch])
    # The agent is handed the request as this workflow's, and is not started when another run has it.
    hand = front["steps"][0]["run"]
    assert "shepherd.py handover" in hand and "--to /tmp/gh-aw/agent/shepherd" in hand
    assert f"--playbook {PLAYBOOK}" in hand and '"type":"noop"' in hand
    # The owner is told where the request stands whatever became of the agent, the detection and the batch.
    assert {"batch", "answer_request"} <= set(jobs["progress"]["needs"])
    # The agent's step may use its whole time and still leave the job the minutes to set up and upload its output.
    assert jobs["agent"]["timeout-minutes"] >= front["timeout-minutes"] + 15
    assert jobs["agent"]["permissions"] == {"contents": "read"}
    # The detection has taken half of gh-aw's ten minutes: one that times out holds back the run's answer.
    assert jobs["detection"]["timeout-minutes"] >= 20
    # A failed run is the doctor's to report, in one place: gh-aw opens no issue of its own for it.
    assert front["safe-outputs"]["report-failure-as-issue"] is False
    assert 'GH_AW_FAILURE_REPORT_AS_ISSUE: "false"' in (LOCKS / f"{PLAYBOOK}.lock.yml").read_text()
    # The scripts the agent runs are standard library only: its sandbox reaches no package index.
    assert "python" not in front["network"]["allowed"]
    # Its last step starts the foreman, which looks at what the run left; and the doctor first when a job of the
    # run failed, so a foreman that cannot be started hides no failure.
    assert starts(PLAYBOOK) == [
        f'[[ "$FAILED" != true ]] || {STARTS_THE_DOCTOR}',
        'gh workflow run foreman.lock.yml --repo "$GITHUB_REPOSITORY" --ref main',
    ]


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run(
        [SHEPHERD / "scripts/compile_workflows.sh", "--check"], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr[-2000:]
