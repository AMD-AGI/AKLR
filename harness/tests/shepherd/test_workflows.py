"""The workflows' sources are under the shepherd; .github/workflows holds what gh-aw compiled from them, and the
node's workflow, which no agent runs in and which is written by hand."""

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
NODE = yaml.safe_load((LOCKS / "shepherd-node.yml").read_text())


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
    # The one workflow written by hand: the node's, which holds spur's key and runs no agent.
    assert [path.name for path in LOCKS.glob("shepherd*")] == ["shepherd-node.yml"]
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


def test_spurs_key_is_the_nodes_job_alone_and_no_script_is_handed_the_models():
    for path in SOURCES:
        front, _ = source(path.stem)
        # No agent has a tool of spur's or a route to its cluster, and no sandbox mounts the request records.
        assert "mcp-servers" not in front
        assert "SPUR" not in json.dumps(front["network"])
        assert "state" not in json.dumps(front["sandbox"]["agent"].get("mounts", []))
        for name, job in compiled(path.stem)["jobs"].items():
            # No workflow an agent runs in reaches spur.
            assert "SPUR" not in json.dumps(job), (path.stem, name)
    # The node's workflow is no gh-aw workflow: no model, no agent, and the key in the one step that looks at spur.
    assert "LLM" not in json.dumps(NODE) and "gh-aw" not in json.dumps(NODE["jobs"])
    assert "SPUR" not in json.dumps(NODE["jobs"]["after"]) and "SPUR" not in json.dumps(NODE.get("env"))
    holds = [step for step in NODE["jobs"]["node"]["steps"] if "SPUR" in json.dumps(step)]
    assert [step["run"] for step in holds] == [
        'python3 -I "$SHEPHERD" node --config "$POLICY" --issue "$ISSUE"'
    ]
    # It reaches the login node the repository names, with its host keys: a key is never sent to another host.
    assert {name: value for name, value in holds[0]["env"].items() if "SPUR" in name} == {
        "SHEPHERD_SPUR_SSH_KEY": "${{ secrets.SHEPHERD_SPUR_SSH_KEY }}",
        "SHEPHERD_SPUR_HOST": "${{ vars.SHEPHERD_SPUR_HOST }}",
        "SHEPHERD_SPUR_KNOWN_HOSTS": "${{ vars.SHEPHERD_SPUR_KNOWN_HOSTS }}",
    }
    jobs = compiled(PLAYBOOK)["jobs"]
    # A batch's model access is a secret of the cluster's: no job hands the model's key to a script.
    scripted = [jobs[name] for name in ("gate", "answer_request", "progress")]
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
    # A run of the foreman's that failed starts the doctor for itself. A request that is over and left a node
    # or a folder on the cluster has its node's job started, which gives them up.
    assert starts(FOREMAN) == [
        f'[[ "$FAILED" != true ]] || {start(DOCTOR_LOCK)} -f run="$GITHUB_RUN_ID"',
        'for issue in $(python3 -I "$SHEPHERD" leftovers --config "$POLICY" | jq -r ".nodes[]"); do',
        f'  {start(NODE_FILE)} -f issue="$issue"',
        "done",
    ]


DOCTOR_LOCK, FOREMAN_LOCK, NODE_FILE = "diagnose-stops.lock.yml", "foreman.lock.yml", "shepherd-node.yml"


def start(workflow):
    return f'gh workflow run {workflow} --repo "$GITHUB_REPOSITORY" --ref main'


def starts(name, env=()):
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
        **dict(env),
    }
    # As the shepherd's App, whose token may start a run; the job holds no key of spur's or of the model's.
    token = next(step for step in progress["steps"] if step.get("id") == "app")
    assert token["with"]["permission-actions"] == "write"
    assert not re.search(r"SPUR|LLM|ALLOWED_USERS", json.dumps(progress))
    return last["run"].splitlines()


def test_the_playbooks_agent_answers_through_a_safe_output_and_no_job_of_its_run_waits_for_a_batch():
    front, _ = source(PLAYBOOK)
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == ["aklr/plugins/aiter/provider/**", "harness/skills/kernel-optimization-book/**"]
    # A change is delivered on the commit its batch measured it on: `main` may have moved since, and the job
    # that opens the pull request, which checks out one commit of `main`, fetches the history between.
    assert front["safe-outputs"]["create-pull-request"]["allow-full-history-fetch"] is True
    handlers = compiled(PLAYBOOK)["jobs"]["safe_outputs"]["steps"]
    config = next(
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in handlers
        if "env" in step and "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step["env"]
    )
    assert json.loads(config)["create_pull_request"]["allow_full_history_fetch"] is True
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
    # No job of the run waits for a batch: the agent's run is over in minutes, and the node's workflow holds the node.
    assert set(jobs) == {
        "pre_activation", "activation", "gate", "agent", "detection", "answer_request", "safe_outputs",
        "progress", "conclusion",
    }  # fmt: skip
    # The inbox reaches the agent on the runner, with what the batch returned: the repository's artifacts are public.
    assert "shepherd-inbox" not in json.dumps(jobs)
    manual = (SHEPHERD / "RESOURCES.md").read_text().split("\n---\n")[0]
    work = yaml.safe_load(manual)["execution"]["work_dir"]
    assert work.startswith("/var/tmp/") and "upload-artifact" not in json.dumps(jobs["gate"])
    # The agent is handed the request as this workflow's, and is not started when another run has it.
    hand = front["steps"][0]["run"]
    assert "shepherd.py handover" in hand and "--to /tmp/gh-aw/agent/shepherd" in hand
    assert f"--playbook {PLAYBOOK}" in hand and '"type":"noop"' in hand
    # The owner is told where the request stands whatever became of the agent and the detection.
    assert "answer_request" in jobs["progress"]["needs"]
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
    # Its last step starts what comes next, from the request's record: the doctor first, when a job of the run
    # failed or a script stopped the request, so a stop is told even when nothing else can be started; the node's
    # workflow for the batches the agent asked for; and the foreman, which looks at what the run left.
    assert starts(PLAYBOOK, {"ISSUE": "${{ inputs.issue }}"}.items()) == [
        f'[[ "$FAILED" != true ]] || {start(DOCTOR_LOCK)} -f run="$GITHUB_RUN_ID"',
        'after=$(python3 -I "$SHEPHERD" after --config "$POLICY" --issue "$ISSUE") && echo "$after"',
        f'! jq -e .doctor <<< "$after" > /dev/null || {start(DOCTOR_LOCK)} -f issue="$ISSUE"',
        f'! jq -e .node <<< "$after" > /dev/null || {start(NODE_FILE)} -f issue="$ISSUE"',
        start(FOREMAN_LOCK),
    ]


def test_the_nodes_workflow_holds_one_requests_node_and_starts_what_comes_next():
    # Only a dispatch starts it, for one request; a second run for the request waits, and none is cancelled.
    assert set(NODE[True]) == {"workflow_dispatch"}
    assert NODE[True]["workflow_dispatch"]["inputs"]["issue"]["required"] is True
    assert NODE["concurrency"] == {"group": "shepherd-node-${{ inputs.issue }}", "cancel-in-progress": False}
    assert NODE["permissions"] == {"contents": "read"} and set(NODE["jobs"]) == {"node", "after"}
    node, after = NODE["jobs"]["node"], NODE["jobs"]["after"]
    for job in (node, after):
        # As every job on the shepherd's runner: nothing an agent left in the checkout is run.
        names = [step.get("name") for step in job["steps"]]
        checkout = next(
            i for i, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        )
        assert job["runs-on"] == "aklr-shepherd" and names.index("Start from an empty workspace") < checkout
    # The actions are the ones gh-aw pins in the locks, at the same commits.
    pinned = dict(re.findall(r"uses: (\S+)@([0-9a-f]{40})", (LOCKS / f"{PLAYBOOK}.lock.yml").read_text()))
    used = re.findall(r"uses: (\S+)@(\S+)", (LOCKS / NODE_FILE).read_text())
    assert used and all(pinned[action] == sha for action, sha in used)
    # Whatever became of the node's job, what comes next is read from the record and started: the doctor first.
    assert after["needs"] == ["node"] and after["if"] == "always()"
    said = next(step for step in after["steps"] if step.get("id") == "next")
    assert said["env"]["FAILED"] == "${{ needs.node.result != 'success' }}"
    assert 'after --config "$POLICY" --issue "$ISSUE" --node "${failed[@]}"' in said["run"]
    token = next(step for step in after["steps"] if step.get("id") == "app")
    assert token["with"]["permission-actions"] == "write"
    last = after["steps"][-1]
    assert last["if"] == "always()" and last["run"].splitlines() == [
        'start() { gh workflow run "$@" --repo "$GITHUB_REPOSITORY" --ref main; }',
        f'[[ -n "$NODE" ]] || start {DOCTOR_LOCK} -f run="$GITHUB_RUN_ID"',
        f'[[ "$DOCTOR" != true ]] || start {DOCTOR_LOCK} -f issue="$ISSUE"',
        f'[[ "$FOREMAN" != true ]] || start {FOREMAN_LOCK}',
        f'[[ "$NODE" != true ]] || start {NODE_FILE} -f issue="$ISSUE"',
    ]


def test_the_doctors_verdict_is_recorded_by_a_script_and_a_doctor_that_says_nothing_leaves_the_owner():
    front, prompt = source(DOCTOR)
    verdict = front["safe-outputs"]["jobs"]["doctor-verdict"]
    # The request is the run's, never the doctor's word: it says whether it goes on, and why.
    assert set(verdict["inputs"]) == {"verdict", "message"}
    assert verdict["inputs"]["verdict"]["options"] == ["retry", "needs-owner"]
    assert (
        "needs.agent.result == 'success'" in verdict["if"] and "detection_success == 'true'" in verdict["if"]
    )
    assert "`doctor_verdict`" in prompt and "needs-doctor" in prompt
    jobs = compiled(DOCTOR)["jobs"]
    record = jobs["doctor_verdict"]
    assert {"agent", "detection"} <= set(record["needs"]) and record["steps"][-1]["env"][
        "ISSUE"
    ] == "${{ inputs.issue }}"
    run = record["steps"][-1]["run"]
    assert '"$SHEPHERD" verdict --config "$POLICY" --issue "$ISSUE"' in run
    # A request that goes on is given its node's job again; the foreman when an agent has something to see.
    assert f'{start(NODE_FILE)} -f issue="$ISSUE"' in run and start(FOREMAN_LOCK) in run
    # No request waits for a doctor that failed, timed out or said nothing: it is its owner's then.
    settle = jobs["settle"]
    assert "doctor_verdict" in settle["needs"]
    assert settle["if"] == "always() && inputs.issue != '' && needs.doctor_verdict.result != 'success'"
    assert (
        '"$SHEPHERD" verdict --config "$POLICY" --issue "$ISSUE" --verdict default'
        in settle["steps"][-1]["run"]
    )
    assert not re.search(r"SPUR|LLM_API_KEY", json.dumps([record, settle]))
    # The doctor's GitHub tools return no job's log (gh-aw's integrity filter): a step before the agent hands
    # it the failed jobs' logs, read with the job's own token, and the doctor runs whether or not it could.
    (logs,) = [step for step in jobs["agent"]["steps"] if "shepherd.py logs" in step.get("run", "")]
    assert (
        logs["env"]["GH_TOKEN"] == "${{ github.token }}"
        and "--to /tmp/gh-aw/agent/failed-logs || true" in logs["run"]
    )
    assert jobs["agent"]["permissions"]["actions"] == "read"
    assert "/tmp/gh-aw/agent/failed-logs/<run>-<job>.log" in prompt


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run(
        [SHEPHERD / "scripts/compile_workflows.sh", "--check"], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr[-2000:]
