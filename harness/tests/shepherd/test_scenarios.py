"""Every scenario of the routing table is connected the way .github/aw/instructions.md asks, and the small programs in
the workflows and actions do what they say."""

import json
import os
import re
import shlex
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
sys.path.insert(0, str(SHEPHERD))

from common.request.evidence import HANDOFF
from common.request.facts import QUESTION
from common.request.worker_run import scenario_shepherds, shepherd_workflows, worker_workflows
from scenarios.inference.workers.plugin.check import AGENT_PATCH, agent_files
from scenarios.inference.workers.plugin.target import PluginTarget


def read_workflow(path):
    """The settings and the prompt of an agentic workflow's source."""
    _, settings, body = (SHEPHERD / path).read_text().split("---\n", 2)
    return yaml.safe_load(settings), body


# The triage, whose table has every scenario.
TRIAGE, TRIAGE_BODY = read_workflow("workflows/shepherd.md")
# What the Shepherd of every scenario imports.
FRONTMATTER, BODY = read_workflow("workflows/shared/shepherd-scenario.md")
EVENTS = yaml.safe_load((SHEPHERD / "workflows/shepherd-events.yml").read_text())
ROWS = [
    [cell.strip().strip("`") for cell in line.strip("|").split("|")]
    for line in TRIAGE_BODY.splitlines()
    if line.startswith("| `")
]
SCENARIOS = [row[0] for row in ROWS]
SHEPHERDS = {name: read_workflow(f"workflows/{name}-orchestrator.md") for name in SCENARIOS}
WORKERS = [name.removesuffix(".yml") for name in worker_workflows()]
COMMON_INPUTS = {"issue", "targets", "reason", "aw_context"}


def source(name):
    """The source of a workflow, wherever it lies."""
    (path,) = SHEPHERD.rglob(name)
    return path.read_text()


def test_every_scenario_has_a_row_a_label_and_a_shepherd():
    labels = [f"shepherd-{scenario}" for scenario in SCENARIOS]
    assert SCENARIOS and [row[1] for row in ROWS] == labels
    # The triage can set the label of every scenario, and the program starts the workflow of that scenario.
    assert TRIAGE["safe-outputs"]["add-labels"]["allowed"] == labels
    shepherds = [f"{scenario}-orchestrator" for scenario in SCENARIOS]
    assert scenario_shepherds() == dict(sorted(zip(labels, shepherds)))
    assert shepherd_workflows() == [TRIAGE["name"], *sorted(shepherds)]
    dispatched = set()
    for scenario, label, asks, not_this in ROWS:
        assert asks and not_this
        settings, body = SHEPHERDS[scenario]
        assert settings["name"] == scenario_shepherds()[label] and settings["imports"] == [
            "shared/shepherd-scenario.md"
        ]
        # After the shared part comes that of the scenario.
        assert body.lstrip().startswith(f"# The scenario `{scenario}`: ")
        dispatched |= set(settings["safe-outputs"]["dispatch-workflow"]["workflows"])
    assert dispatched == set(WORKERS)
    # YAML 1.1 reads the key `on` as True.
    assert EVENTS[True]["workflow_run"]["workflows"] == [TRIAGE["name"], *shepherds, *WORKERS]


def test_the_triage_only_labels_or_asks_and_an_issue_template_names_each_scenario():
    outputs = TRIAGE["safe-outputs"]
    assert outputs.keys() - {"report-failure-as-issue", "github-app", "threat-detection"} == {
        "add-labels",
        "add-comment",
    }
    assert (
        outputs["add-labels"]["max"]
        == outputs["add-labels"]["max-labels"]
        == outputs["add-comment"]["max"]
        == 1
    )
    assert "bash" not in TRIAGE["tools"]
    # The dashboard points a person to the question by this heading.
    assert f"## {QUESTION}: " in TRIAGE_BODY
    for scenario in SCENARIOS:
        template = yaml.safe_load((ROOT / f".github/ISSUE_TEMPLATE/shepherd-{scenario}.yml").read_text())
        assert template["labels"] == [f"shepherd-{scenario}"]


def test_the_shepherds_differ_only_in_what_is_their_scenarios():
    """gh-aw takes some settings only from the importing workflow, so every Shepherd repeats them."""

    def repeated(scenario):
        settings = dict(SHEPHERDS[scenario][0])
        outputs = settings.pop("safe-outputs")
        assert outputs.keys() == {"dispatch-workflow"}
        for own in ("name", "description", "network"):
            settings.pop(own, None)
        return settings, {**outputs["dispatch-workflow"], "workflows": None}

    first, *others = SCENARIOS
    assert all(repeated(scenario) == repeated(first) for scenario in others)
    # What gh-aw would take from only one of two sources is in the shared part alone.
    assert "dispatch-workflow" not in FRONTMATTER["safe-outputs"] and "steps" in FRONTMATTER["safe-outputs"]


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = yaml.safe_load(source(f"{name}.yml"))
    inputs = set(worker[True]["workflow_dispatch"]["inputs"])
    assert worker["run-name"].endswith("#${{ inputs.issue || '0' }}")
    group = "shepherd-plan-${{ inputs.issue || github.run_id }}"
    assert worker["jobs"]["plan"]["concurrency"] == {"group": group, "queue": "max"}
    assert COMMON_INPUTS <= inputs
    assert {"plan", "worker", "finish"} <= set(worker["jobs"])
    jobs = list(worker["jobs"].values())
    # Workers of one scenario may share their plan job.
    if shared := worker["jobs"]["plan"].get("uses"):
        jobs += yaml.safe_load(source(Path(shared).name))["jobs"].values()
    used = {step.get("uses") for job in jobs for step in job.get("steps", [])}
    assert {f"./harness/automations/shepherd/actions/{action}" for action in ("plan", "finish")} <= used
    *_, files, script, results = [
        step
        for step in worker["jobs"]["worker"]["steps"]
        if not step.get("with", {}).get("name", "").startswith("traces")
    ]
    assert files["with"] == {"name": "worker-files"}
    assert "common/worker/publisher.cjs" in script["with"]["script"]
    assert {"COMMAND", "GROUP", "MINUTES"} <= set(script["env"])
    assert results["if"] == "always()" and results["with"]["path"] == "results/"
    assert "!endsWith(github.actor, '[bot]')" in worker["jobs"].get("deliver", {}).get(
        "if", "!endsWith(github.actor, '[bot]')"
    )


@pytest.mark.parametrize("name", WORKERS)
def test_a_step_in_a_container_needs_neither_bash_nor_a_local_action(name):
    # GitHub runs it with sh there, unless the step names a shell. The runner's host has no checkout to find an action in.
    worker = yaml.safe_load(source(f"{name}.yml"))
    for job in worker["jobs"].values():
        for step in job.get("steps", []) if "container" in job else []:
            assert step.get("run", "bash ").startswith("bash "), step
            assert not step.get("uses", "").startswith("./"), step


def test_shepherd_is_started_by_the_app():
    """GitHub sends no event for the end of a run that a workflow's own token started: three failed rounds of issue 193
    were never repeated."""
    for job, command in (("request", "ask"), ("wake", "wake")):
        (step,) = [
            step for step in EVENTS["jobs"][job]["steps"] if f"dispatch {command}" in step.get("run", "")
        ]
        assert step["env"] == {"GH_TOKEN": "${{ steps.app.outputs.token }}"}


def test_a_published_job_uses_only_steps_that_it_has():
    """gh-aw v1.4.8 lets a job use the App token of `on.github-app` without the step that creates it."""
    for path in sorted((ROOT / ".github/workflows").glob("*.lock.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            ids = {step.get("id") for step in job.get("steps", [])}
            used = set(re.findall(r"steps\.([\w-]+)\.(?:outputs|outcome|conclusion)", json.dumps(job)))
            assert used <= ids, (path.name, name)


def test_the_common_code_names_no_scenario():
    common = [path for path in (SHEPHERD / "common").rglob("*") if path.suffix in {".py", ".cjs", ".yml"}]
    assert common
    for path in common:
        for name in SCENARIOS:
            assert name not in path.read_text().lower(), f"{path} names the scenario {name}"


def test_shepherd_uses_the_code_of_no_scenario_by_its_name():
    """What a scenario runs before and after a round of Shepherd is its prepare_round.sh and check_round.sh."""
    shared = [*(SHEPHERD / "workflows/shared").iterdir(), *(SHEPHERD / "actions").rglob("*.yml")]
    for path in (*shared, SHEPHERD / "common/request/prepare_shepherd.sh"):
        used = set(re.findall(r"scenarios[./][a-z_]+[./][\w./-]+", path.read_text()))
        assert not used, f"{path} uses {used}"
    hooks = sorted(path.name for path in SHEPHERD.glob("scenarios/*/*_round.sh"))
    assert hooks == ["check_round.sh", "prepare_round.sh"]


def test_every_scenario_has_the_same_layout():
    for scenario in (path for path in (SHEPHERD / "scenarios").iterdir() if path.is_dir()):
        directories = {path.name for path in scenario.iterdir() if path.is_dir()} - {"__pycache__"}
        assert directories <= {"workers", "acceptance"}, scenario
        workers = [
            path for path in scenario.glob("workers/*") if path.is_dir() and path.name != "__pycache__"
        ]
        for worker in workers:
            workflow = f"{worker.name}-worker"
            assert workflow in WORKERS and (SHEPHERD / f"workflows/{workflow}.yml").is_file(), worker
            assert all((worker / name).is_file() for name in ("worker.py", "target.py")), worker
        # Only a scenario that a Shepherd drives has Workers.
        assert bool(workers) == (scenario.name in SCENARIOS), scenario
        files = {path.name for path in scenario.iterdir() if path.is_file()}
        hooks = {"prepare_round.sh", "check_round.sh"}
        assert files <= {"AGENTS.md", "dashboard.py", "hotspot_status.py"} | hooks, scenario
    assert len(list(SHEPHERD.glob("scenarios/*/workers/*/worker.py"))) == len(WORKERS)


def test_every_workflow_lies_in_workflows_as_github_has_them():
    """workflows/ has the layout of .github/workflows: the workflows at the top, and in shared/ what several import."""
    workflows = SHEPHERD / "workflows"
    assert [path.name for path in workflows.iterdir() if path.is_dir()] == ["shared"]
    for path in (path for path in SHEPHERD.rglob("*") if path.suffix in {".md", ".yml"}):
        if path.name.endswith(".zh.md"):
            assert path.with_name(path.name.replace(".zh.md", ".md")).is_file(), path
        elif path.name != "action.yml":
            is_workflow = path.suffix == ".yml" or path.read_text().startswith("---\n")
            assert is_workflow == (workflows in path.parents), path


def test_no_scenario_uses_the_code_of_another():
    for path in (SHEPHERD / "scenarios").rglob("*.py"):
        scenario = path.relative_to(SHEPHERD / "scenarios").parts[0]
        used = set(re.findall(r"^\s*(?:from|import) scenarios\.(\w+)", path.read_text(), re.MULTILINE))
        assert used <= {scenario}, path


def test_the_code_of_a_worker_does_not_use_that_of_the_request():
    for path in (SHEPHERD / "common/worker").glob("*.py"):
        assert "common.request" not in path.read_text(), path


@pytest.mark.parametrize("workflow", ["shared/shepherd-scenario.md", "diagnose-stops.md"])
def test_a_repair_may_change_any_file_in_a_draft_but_of_github_only_the_workflows(workflow):
    settings = yaml.safe_load((SHEPHERD / "workflows" / workflow).read_text().split("---\n", 2)[1])
    outputs = settings["safe-outputs"]
    assert outputs["create-pull-request"]["draft"] is True and "merge-pull-request" not in outputs
    for name in {"create-pull-request", "push-to-pull-request-branch"} & outputs.keys():
        output = outputs[name]
        assert "allowed-files" not in output and output["allow-workflows"] is True
        protected = output["protected-files"]
        assert protected["policy"] == "blocked"
        assert [path for path in protected["exclude"] if ".github" in path] == ["/.github/workflows/*.yml"]


def test_every_output_that_changes_files_protects_the_same_ones():
    """gh-aw has no place to say it once: an output that was forgotten would allow what the others refuse."""
    protections = [
        output["protected-files"]
        for workflow in ("shared/shepherd-scenario.md", "diagnose-stops.md")
        for output in read_workflow(f"workflows/{workflow}")[0]["safe-outputs"].values()
        if isinstance(output, dict) and "protected-files" in output
    ]
    assert len(protections) == 3 and all(protection == protections[0] for protection in protections)


def bash(script, directory, answers=None, **environment):
    """Run a step's script with a `gh` that records its calls and answers `gh <command>` from `answers`."""
    fake = directory / "bin/gh"
    fake.parent.mkdir(exist_ok=True)
    cases = "".join(
        f"  {shlex.quote(command)}*) printf '%b' {shlex.quote(answer)} ;;\n"
        for command, answer in (answers or {}).items()
    )
    fake.write_text(
        f'#!/bin/bash\necho "$*" >> {directory}/calls\ncase "$*" in\n{cases}'
        f"  'workflow run'*) cat > {directory}/dispatched ;;\nesac\n"
    )
    fake.chmod(0o755)
    path = f"{fake.parent}:{os.environ['PATH']}"
    environment = {**os.environ, "PATH": path, "RUNNER_TEMP": str(directory), **environment}
    # Where its input is a socket, bash reads ~/.bashrc, which can put the real `gh` first.
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        cwd=directory,
        env=environment,
        stdin=subprocess.DEVNULL,
    )
    calls = (directory / "calls").read_text().splitlines() if (directory / "calls").exists() else []
    return done.returncode, calls


@pytest.mark.parametrize("title, issue", [("Example #42", "42"), ("Comment #42", "42"), ("Example #0", None)])
def test_a_changed_run_redraws_the_dashboard_of_its_thread(tmp_path, title, issue):
    script = EVENTS["jobs"]["dashboard"]["steps"][0]["run"]
    code, calls = bash(script, tmp_path, TITLE=title, GITHUB_REPOSITORY="o/r")
    assert code == 0
    assert calls == (
        [f"workflow run shepherd-dashboard.yml --repo o/r --ref main -f issue={issue}"] if issue else []
    )


def test_only_shepherd_writes_the_comments_of_a_request():
    finish = (SHEPHERD / "actions/finish/action.yml").read_text()
    assert "comment" not in finish
    for name in WORKERS:
        job = yaml.safe_load(source(f"{name}.yml"))["jobs"]["finish"]
        assert job["permissions"] == {"actions": "read", "contents": "read"}


def test_requests_and_wakes_start_rounds_one_after_the_other():
    jobs = EVENTS["jobs"]
    assert jobs["request"]["concurrency"] == jobs["wake"]["concurrency"]
    # A request that waits must not be dropped for a newer one, which may be of another issue.
    assert jobs["wake"]["concurrency"]["queue"] == "max"
    assert jobs["request"]["steps"][-1]["run"] == "python3 -m common.request.dispatch ask"


PLAN = yaml.safe_load((SHEPHERD / "actions/plan/action.yml").read_text())["runs"]["steps"]


@pytest.mark.parametrize(
    "inputs, state, refused",
    [({}, "open", False), ({"issue": "42"}, "open", False), ({"issue": "42"}, "closed", True)],
)
def test_planning_marks_a_refused_run(tmp_path, inputs, state, refused):
    inputs = {"targets": "[]", **inputs}
    environment = {
        "INPUTS": json.dumps(inputs),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "20",
        "GITHUB_REF_NAME": "main",
        "GITHUB_SHA": "0",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "PYTHONPATH": str(SHEPHERD),
    }
    answers = {
        "api --paginate --slurp repos/o/r/actions": '[{"workflow_runs": []}]',
        "api --paginate --slurp repos/o/r/issues": "[[]]",
        "api repos/o/r/issues/42": json.dumps({"state": state}),
    }
    code, _ = bash("\n".join(step["run"] for step in PLAN[:1]), tmp_path, answers, **environment)
    assert code == 0
    assert (tmp_path / "refused.txt").exists() == refused
    output = tmp_path / "output"
    assert (output.exists() and output.read_text() == "refused=true\n") == refused


GUARD = FRONTMATTER["safe-outputs"]["steps"][0]["run"]
TRUSTED = {"TRUSTED_ISSUE": "42", "GIVEN_TARGETS": ""}


@pytest.mark.parametrize(
    "changes, allowed",
    [
        ({}, True),
        ({"deliver": "true"}, False),
        ({"deliver": None}, True),
        ({"issue": None}, False),
        ({"issue": "43"}, False),
        ({"targets": "{}"}, False),
    ],
)
def test_shepherd_may_dispatch_only_for_the_trusted_request(tmp_path, changes, allowed):
    inputs = {
        "deliver": "false",
        "issue": "42",
        "targets": "[]",
    }
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": "dispatch_workflow", "inputs": {**inputs, **changes}}]}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **TRUSTED)
    assert (code == 0) == allowed


@pytest.mark.parametrize(
    "dispatches, given, allowed",
    [
        ([], '[{"id": "a"}]', True),
        ([{"targets": '[{"id": "a"}]'}], '[{"id": "a"}]', True),
        ([{"targets": '[{"id": "a"}]'}], '[{"id": "b"}]', False),
        ([{}, {}], "", True),
        ([{}, {"issue": "43"}], "", False),
        ([{"targets": '[{"id": "a"}]'}, {"targets": '[{"id": "b"}]'}], '[{"id": "a"}, {"id": "b"}]', True),
        ([{"targets": '[{"id": "a"}]'}] * 2, '[{"id": "a"}]', False),
    ],
)
def test_several_workers_are_dispatched_together_and_share_the_given_targets(
    tmp_path, dispatches, given, allowed
):
    inputs = {"deliver": "false", "issue": "42", "targets": "[]"}
    items = [{"type": "dispatch_workflow", "inputs": {**inputs, **changes}} for changes in dispatches]
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": items}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **{**TRUSTED, "GIVEN_TARGETS": given})
    assert (code == 0) == allowed


@pytest.mark.parametrize(
    "ref, allowed",
    [
        ("main", True),
        ("shepherd/fix-42", True),
        ("shepherd/fix-43", False),
        ("feature", False),
    ],
)
def test_a_worker_runs_a_repair_only_of_its_own_request(tmp_path, ref, allowed):
    item = {"type": "dispatch_workflow", "ref": ref, "inputs": {"issue": "42", "targets": "[]"}}
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [item]}))
    assert (bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **TRUSTED)[0] == 0) == allowed


PULL_REQUEST_GUARD = FRONTMATTER["safe-outputs"]["steps"][1]["run"]


@pytest.mark.parametrize(
    "branch, allowed",
    [
        ("shepherd/fix-42", True),
        ("shepherd/deliver-42", True),
        ("shepherd/fix-43", False),
        ("shepherd/deliver-43", False),
        ("main", False),
        (None, False),
    ],
)
@pytest.mark.parametrize("type", ["create_pull_request", "push_to_pull_request_branch"])
def test_shepherd_changes_only_the_branches_of_its_request(tmp_path, type, branch, allowed):
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": type, "branch": branch, "pull_request_number": 9}]}))
    answers = {"api repos/o/r/pulls/9": f"{branch}\n"}
    environment = {"GITHUB_REPOSITORY": "o/r", **TRUSTED}
    code, _ = bash(PULL_REQUEST_GUARD, tmp_path, answers, GH_AW_AGENT_OUTPUT=str(output), **environment)
    assert (code == 0) == allowed


@pytest.mark.parametrize(
    "type, head, allowed",
    [
        ("mark_pull_request_as_ready_for_review", "shepherd/fix-42", True),
        # Only the acceptance of the delivery does.
        ("mark_pull_request_as_ready_for_review", "shepherd/deliver-42", False),
        ("update_pull_request", "shepherd/deliver-42", True),
        ("update_pull_request", "shepherd/deliver-43", False),
        ("push_to_pull_request_branch", "shepherd/fix-43", False),
    ],
)
def test_shepherd_changes_only_the_pull_requests_of_its_request(tmp_path, type, head, allowed):
    output = tmp_path / "output.json"
    item = {"type": type, "pull_request_number": 9, "branch": "shepherd/fix-42"}
    output.write_text(json.dumps({"items": [item]}))
    environment = {"GITHUB_REPOSITORY": "o/r", **TRUSTED}
    answers = {"api repos/o/r/pulls/9": f"{head}\n"}
    code, _ = bash(PULL_REQUEST_GUARD, tmp_path, answers, GH_AW_AGENT_OUTPUT=str(output), **environment)
    assert (code == 0) == allowed


@pytest.mark.parametrize("head, is_ready", [("a1", True), ("b2", False)])
def test_a_delivery_is_ready_only_as_it_was_accepted(tmp_path, head, is_ready):
    job = yaml.safe_load(source("inference-worker.yml"))["jobs"]["ready"]
    environment = {"GITHUB_REPOSITORY": "o/r", "BRANCH": "shepherd/deliver-42", "VERSION": "a1"}
    code, calls = bash(job["steps"][-1]["run"], tmp_path, {"pr list": f"9 {head}\n"}, **environment)
    assert (code == 0) == is_ready and any(call.startswith("pr ready 9") for call in calls) == is_ready


@pytest.mark.parametrize("is_changed", [True, False])
def test_a_run_says_when_a_repair_changed_the_acceptance_that_judges_it(tmp_path, is_changed):
    steps = yaml.safe_load(source("prepare-inference-version.yml"))["jobs"]["prepare"]["steps"]
    (check,) = [step for step in steps if step.get("if") == "github.ref != 'refs/heads/main'"]
    repository = tmp_path / "repository"
    file = repository / "harness/automations/shepherd/scenarios/inference/acceptance/decision.py"
    file.parent.mkdir(parents=True)

    def git(*arguments):
        identity = ("-c", "user.name=t", "-c", "user.email=t")
        subprocess.run(["git", *identity, *arguments], cwd=repository, check=True, capture_output=True)

    file.write_text("old")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "main")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    (file if is_changed else repository / "other.py").write_text("new")
    git("add", ".")
    git("commit", "-qm", "repair")
    run = subprocess.run(["bash", "-e", "-c", check["run"]], cwd=repository, capture_output=True, text=True)
    assert run.returncode == 0 and ("::warning::" in run.stdout) == is_changed


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_starts_from_main_or_a_repair_of_its_issue(name):
    jobs = yaml.safe_load(source(f"{name}.yml"))["jobs"]
    condition = " ".join(jobs["plan"]["if"].split())
    assert condition == (
        "github.ref == 'refs/heads/main' || github.ref == format('refs/heads/shepherd/fix-{0}', inputs.issue)"
    )
    assert "needs.plan.result != 'skipped'" in jobs["finish"]["if"]


@pytest.mark.parametrize(
    "name", ["shepherd", "diagnose-stops", *(f"{scenario}-orchestrator" for scenario in SCENARIOS)]
)
def test_every_agent_sends_the_key_as_the_models_gateway_expects_it(name):
    """gh-aw v1.4.8 ignores `sandbox` in an imported file without a warning, and the gateway then refuses every call."""
    lock = (ROOT / f".github/workflows/{name}.lock.yml").read_text()
    assert "Ocp-Apim-Subscription-Key" in lock


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_issue_has_a_session_and_a_group_of_its_own(scenario):
    lock = yaml.safe_load((ROOT / f".github/workflows/{scenario}-orchestrator.lock.yml").read_text())
    assert FRONTMATTER["engine"]["durable"]["retention-days"] == 65
    assert lock["concurrency"]["group"] == f"gh-aw-durable-{scenario}-orchestrator-${{{{ inputs.issue }}}}"


def test_a_comment_on_a_stack_upgrade_is_handed_over_with_the_person_who_asked(tmp_path):
    path = tmp_path / "event.json"
    path.write_text(json.dumps({"issue": {"number": 7}, "comment": {"id": 9}, "sender": {"login": "ann"}}))
    script = EVENTS["jobs"]["maintain"]["steps"][0]["run"]
    code, calls = bash(script, tmp_path, GITHUB_EVENT_PATH=str(path), GITHUB_REPOSITORY="o/r")
    assert code == 0 and calls[0].startswith("workflow run maintain-pull-requests.lock.yml")
    sent = json.loads((tmp_path / "dispatched").read_text())
    assert json.loads(sent.pop("aw_context"))["actor"] == "ann"
    assert sent == {"pr": "7", "comment_id": "9"}


UPGRADE = {
    "state": "open",
    "user": {"login": "aklr-shepherd[bot]"},
    "base": {"ref": "main"},
    "head": {"ref": "upgrade-stack/x", "repo": {"full_name": "o/r"}},
    "labels": [{"name": "upgrade-stack"}],
}


@pytest.mark.parametrize(
    "pull, comment, accepted",
    [
        ({}, {}, True),
        ({"state": "closed"}, {}, False),
        ({"user": {"login": "ann"}}, {}, False),
        ({"labels": []}, {}, False),
        ({"head": {"ref": "upgrade-stack/x", "repo": None}}, {}, False),
        ({}, {"updated_at": "2"}, False),
        ({}, {"issue_url": "https://x/issues/17"}, False),
    ],
)
def test_only_a_stack_upgrade_of_shepherd_is_maintained_as_an_unedited_comment_asks(
    tmp_path, pull, comment, accepted
):
    steps = yaml.safe_load(source("maintain-pull-requests.md").split("---\n")[1])["steps"]
    script = steps[0]["run"].replace("/tmp/gh-aw/agent/maintenance", str(tmp_path / "state"))
    comment = {
        "issue_url": "https://x/issues/7",
        "created_at": "1",
        "updated_at": "1",
        "body": "fix it",
        **comment,
    }
    answers = {
        "api repos/o/r/pulls/7": json.dumps({**UPGRADE, **pull}),
        "api repos/o/r/issues/comments/9": json.dumps(comment),
    }
    code, _ = bash(script, tmp_path, answers, GITHUB_REPOSITORY="o/r", PR="7", COMMENT_ID="9")
    assert (code == 0) == accepted
    assert not accepted or (tmp_path / "state/request.md").read_text() == "fix it\n"


@pytest.mark.parametrize("name", ["inference-worker", "plugin-worker", "experiment-worker"])
def test_code_that_an_agent_wrote_runs_without_secrets_and_with_a_token_that_only_reads(name):
    worker = yaml.safe_load(source(f"{name}.yml"))["jobs"]["worker"]
    assert worker["permissions"] == {"contents": "read"} and "environment" not in worker
    assert "secrets." not in json.dumps(worker) and "github.token" not in json.dumps(worker)


def test_a_file_that_an_agent_uploads_is_downloaded_to_where_it_is_read():
    text = source("add-aklr-plugin.md")
    allowed = yaml.safe_load(text.split("---")[1])["safe-outputs"]["upload-artifact"]["allowed-paths"]
    jobs = yaml.safe_load(source("plugin-worker.yml"))["jobs"]
    hotspot = {"id": "moe", "call_site": "moe.py:120 forward"}
    target = PluginTarget.from_dict(
        {"id": "plugin-moe", "workload": "m/t/f/w", "concurrency": 1, "hotspot": hotspot}
    )
    # A run has an agent for each target, which leaves its files in a directory of that target's name.
    folder = jobs["write"]["with"]["directory"]
    assert folder.replace("${{ matrix.targets[0].id }}", target.id) == str(agent_files(target))
    assert f"${{{{ inputs.directory }}}}/{AGENT_PATCH}" in text
    assert fnmatch(f"{agent_files(target)}/{AGENT_PATCH}", allowed[0])
    steps = jobs["worker"]["steps"]
    (download,) = (step["with"] for step in steps if step.get("with", {}).get("name") == folder)
    # The artifact keeps the path of the file in the agent's workspace.
    assert "path" not in download


def test_a_round_leaves_files_for_the_later_ones_only_when_it_was_not_cut_off():
    outputs = FRONTMATTER["safe-outputs"]
    assert outputs["require-agent-success"] is True
    assert outputs["upload-artifact"]["allowed-paths"] == [f"{HANDOFF}/**"]


def test_plugin_agents_of_different_runs_work_at_the_same_time():
    lock = yaml.safe_load((ROOT / ".github/workflows/add-aklr-plugin.lock.yml").read_text())
    groups = [lock.get("concurrency"), *(job.get("concurrency") for job in lock["jobs"].values())]
    groups = [group["group"] for group in groups if group]
    assert groups and all("github.run_id" in group for group in groups)


@pytest.mark.parametrize(
    "dispatched, deferred, allowed",
    [(["gate", "norm"], {}, True), (["gate"], {}, False), (["gate"], {"norm": "follows gate"}, True)],
)
def test_nothing_is_dispatched_while_a_hotspot_is_forgotten(tmp_path, dispatched, deferred, allowed):
    job = yaml.safe_load((ROOT / ".github/workflows/inference-orchestrator.lock.yml").read_text())["jobs"][
        "safe_outputs"
    ]
    names = [step.get("name") for step in job["steps"]]
    (check,) = [step for step in job["steps"] if step.get("name", "").startswith("Let the scenario check")]
    fetch = "Download the handoff of this round"
    assert names.index(fetch) < names.index(check["name"]) < names.index("Process Safe Outputs")

    handoff = tmp_path / "round/handoff"
    handoff.mkdir(parents=True)
    (handoff / "hotspots.json").write_text(json.dumps({"hotspots": [{"id": "gate"}, {"id": "norm"}]}))
    (handoff / "deferred_hotspots.json").write_text(json.dumps(deferred))
    targets = json.dumps([{"id": f"k-{id}", "hotspot": id} for id in dispatched])
    output = tmp_path / "output.json"
    item = {"type": "dispatch_workflow", "inputs": {"targets": targets}}
    output.write_text(json.dumps({"items": [item]}))
    # The archive that GitHub makes of a commit has everything in one directory.
    subprocess.run(
        ["tar", "-czf", tmp_path / "archive", "--transform", "s,^,o-r-a1/,", SHEPHERD.relative_to(ROOT)],
        cwd=ROOT,
        check=True,
    )
    answers = {
        "api --paginate --slurp repos/o/r/actions": '[{"workflow_runs": []}]',
        "api repos/o/r/actions/runs/20": '{"run_started_at": "2026-12-26T00:00:00Z"}',
    }
    environment = {"GITHUB_REPOSITORY": "o/r", "GITHUB_SHA": "a1", "GITHUB_RUN_ID": "20", "ISSUE": "42"}
    environment["HANDOFF"] = str(handoff)
    script = f'gh() {{ case "$2" in */tarball/*) cat {tmp_path}/archive ;; *) command gh "$@" ;; esac; }}\nexport -f gh\n'
    environment["GH_AW_AGENT_OUTPUT"] = str(output)
    code, _ = bash(
        script + check["run"], tmp_path, answers, GITHUB_WORKFLOW="inference-orchestrator", **environment
    )
    assert (code == 0) == allowed
    # Only the scenario of the request checks: the Shepherd of one that has no check passes.
    other = tmp_path / "kernel"
    other.mkdir()
    code, _ = bash(
        script + check["run"], other, answers, GITHUB_WORKFLOW="kernel-orchestrator", **environment
    )
    assert code == 0
