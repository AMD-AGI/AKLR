"""Every scenario of the routing table is connected the way .github/aw/instructions.md asks, and the small programs in
the workflows and actions do what they say."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
sys.path.insert(0, str(SHEPHERD))

from common.progress.evidence import HANDOFF
from common.worker_run import worker_workflows

_, FRONTMATTER, BODY = (SHEPHERD / "shepherd.md").read_text().split("---\n", 2)
FRONTMATTER = yaml.safe_load(FRONTMATTER)
EVENTS = yaml.safe_load((SHEPHERD / "shepherd-events.yml").read_text())
ROWS = [
    [cell.strip().strip("`") for cell in line.strip("|").split("|")]
    for line in BODY.splitlines()
    if line.startswith("| `")
]
SCENARIOS = [row[0] for row in ROWS]
WORKERS = FRONTMATTER["safe-outputs"]["dispatch-workflow"]["workflows"]
COMMON_INPUTS = {"issue", "targets", "reason", "aw_context"}


def source(name):
    """The source of a workflow, wherever it lies."""
    (path,) = [
        *SHEPHERD.glob(name),
        *SHEPHERD.glob(f"scenarios/*/{name}"),
    ]
    return path.read_text()


def test_every_scenario_has_a_row_a_playbook_and_a_worker_that_wakes_shepherd():
    # A playbook may use more Workers than the one its row names.
    assert SCENARIOS and {row[3] for row in ROWS} <= set(WORKERS)
    for scenario, asks, not_this, _, playbook in ROWS:
        assert asks and not_this
        assert (ROOT / playbook).parent == SHEPHERD / "scenarios" / scenario and (ROOT / playbook).is_file()
    # YAML 1.1 reads the key `on` as True.
    assert EVENTS[True]["workflow_run"]["workflows"] == ["shepherd", *WORKERS]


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
    assert {
        f"./harness/automations/shepherd/common/actions/{action}" for action in ("plan", "finish")
    } <= used
    *_, files, script, results = [
        step for step in worker["jobs"]["worker"]["steps"] if step.get("with", {}).get("name") != "traces"
    ]
    assert files["with"] == {"name": "worker-files"}
    assert "common/progress/publisher.cjs" in script["with"]["script"]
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


def test_the_shared_code_knows_every_worker():
    assert worker_workflows() == [f"{name}.yml" for name in WORKERS]


@pytest.mark.parametrize("title, issue", [("Example #42", "42"), ("Comment #42", "42"), ("Example #0", None)])
def test_a_changed_run_redraws_the_dashboard_of_its_thread(tmp_path, title, issue):
    script = EVENTS["jobs"]["dashboard"]["steps"][0]["run"]
    code, calls = bash(script, tmp_path, TITLE=title, GITHUB_REPOSITORY="o/r")
    assert code == 0
    assert calls == (
        [f"workflow run shepherd-dashboard.yml --repo o/r --ref main -f issue={issue}"] if issue else []
    )


def test_only_shepherd_writes_the_comments_of_a_request():
    finish = (SHEPHERD / "common/actions/finish/action.yml").read_text()
    assert "comment" not in finish
    for name in WORKERS:
        job = yaml.safe_load(source(f"{name}.yml"))["jobs"]["finish"]
        assert job["permissions"] == {"actions": "read", "contents": "read"}


def test_requests_and_wakes_start_rounds_one_after_the_other():
    jobs = EVENTS["jobs"]
    assert jobs["request"]["concurrency"] == jobs["wake"]["concurrency"]
    # A request that waits must not be dropped for a newer one, which may be of another issue.
    assert jobs["wake"]["concurrency"]["queue"] == "max"
    assert jobs["request"]["steps"][-1]["run"] == "python3 -m common.dispatch ask"


PLAN = yaml.safe_load((SHEPHERD / "common/actions/plan/action.yml").read_text())["runs"]["steps"]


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
TRUSTED = {"TRUSTED_ISSUE": "42", "GIVEN_TARGETS": "", "SELF_REPAIR": ""}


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
    "ref, self_repair, allowed",
    [
        ("main", "", True),
        ("shepherd/fix-42", "true", True),
        ("shepherd/fix-42", "", False),
        ("shepherd/fix-43", "true", False),
        ("feature", "true", False),
    ],
)
def test_a_worker_runs_a_repair_only_of_its_own_request_and_where_the_repository_allows_it(
    tmp_path, ref, self_repair, allowed
):
    item = {"type": "dispatch_workflow", "ref": ref, "inputs": {"issue": "42", "targets": "[]"}}
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [item]}))
    environment = {**TRUSTED, "SELF_REPAIR": self_repair}
    assert (bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **environment)[0] == 0) == allowed


PULL_REQUEST_GUARD = FRONTMATTER["safe-outputs"]["steps"][1]["run"]
KERNEL = "aklr/plugins/a/impls/a.json"
SCRIPT = "harness/automations/shepherd/common/target.py"


@pytest.mark.parametrize(
    "branch, file, allowed",
    [
        ("shepherd/fix-42", SCRIPT, True),
        ("shepherd/deliver-42", KERNEL, True),
        ("shepherd/deliver-42", "tests/plugins/a/cases.py", True),
        ("shepherd/fix-42", KERNEL, False),
        # A delivery may have merged main. Its acceptance checks what it changes, by the versions themselves.
        ("shepherd/deliver-42", SCRIPT, True),
        ("shepherd/fix-43", SCRIPT, False),
        ("shepherd/deliver-43", KERNEL, False),
        # The change is not where it is expected.
        ("shepherd/fix-42", None, False),
    ],
)
@pytest.mark.parametrize("type", ["create_pull_request", "push_to_pull_request_branch"])
def test_a_branch_of_the_request_gets_only_the_files_it_is_for(tmp_path, type, branch, file, allowed):
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": type, "branch": branch, "pull_request_number": 9}]}))
    if file:
        patch = tmp_path / f"aw-{branch.replace('/', '-')}.patch"
        patch.write_text(f"diff --git a/{file} b/{file}\n+x\n")
    environment = {"GITHUB_REPOSITORY": "o/r", "PATCHES": str(tmp_path), **TRUSTED}
    answers = {"api repos/o/r/pulls/9": f"{branch}\n"}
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
    (tmp_path / "aw-shepherd-fix-42.patch").write_text("diff --git a/harness/a b/harness/a\n")
    environment = {"GITHUB_REPOSITORY": "o/r", "PATCHES": str(tmp_path), **TRUSTED}
    answers = {"api repos/o/r/pulls/9": f"{head}\n"}
    code, _ = bash(PULL_REQUEST_GUARD, tmp_path, answers, GH_AW_AGENT_OUTPUT=str(output), **environment)
    assert (code == 0) == allowed


@pytest.mark.parametrize("head, is_ready", [("a1", True), ("b2", False)])
def test_a_delivery_is_ready_only_as_it_was_accepted(tmp_path, head, is_ready):
    job = yaml.safe_load(source("inference-campaign.yml"))["jobs"]["ready"]
    environment = {"GITHUB_REPOSITORY": "o/r", "BRANCH": "shepherd/deliver-42", "VERSION": "a1"}
    code, calls = bash(job["steps"][-1]["run"], tmp_path, {"pr list": f"9 {head}\n"}, **environment)
    assert (code == 0) == is_ready and any(call.startswith("pr ready 9") for call in calls) == is_ready


def test_a_repair_cannot_change_a_published_workflow_or_what_only_a_person_may():
    outputs = FRONTMATTER["safe-outputs"]
    patterns = outputs["create-pull-request"]["allowed-files"]
    assert patterns == outputs["push-to-pull-request-branch"]["allowed-files"]
    # A workflow's source has no effect until a person compiled it. An action has one at once.
    sources = [pattern for pattern in patterns if pattern.endswith((".yml", "*.md"))]
    scenarios = (
        "harness/automations/shepherd/scenarios/kernel/*.",
        "harness/automations/shepherd/scenarios/inference/*.",
    )
    assert sources and all(pattern.startswith(scenarios) for pattern in sources)
    assert not [pattern for pattern in patterns if ".github" in pattern or "diagnose-stops" in pattern]
    assert not [pattern for pattern in patterns if pattern.startswith("measured")]
    # These lie among the files a repair may change, so every run on a repair compares them with main.
    steps = yaml.safe_load(source("prepare-inference-version.yml"))["jobs"]["prepare"]["steps"]
    (check,) = [step for step in steps if step.get("if") == "github.ref != 'refs/heads/main'"]
    assert "git diff --exit-code origin/main HEAD -- decision.py acceptance.py" in check["run"]
    assert steps.index(check) == 1


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_starts_from_main_or_an_allowed_repair_of_its_issue(name):
    jobs = yaml.safe_load(source(f"{name}.yml"))["jobs"]
    condition = " ".join(jobs["plan"]["if"].split())
    assert condition == (
        "github.ref == 'refs/heads/main' || (vars.SHEPHERD_SELF_REPAIR == 'true' && "
        "github.ref == format('refs/heads/shepherd/fix-{0}', inputs.issue))"
    )
    assert "needs.plan.result != 'skipped'" in jobs["finish"]["if"]


def test_every_issue_has_a_session_and_a_group_of_its_own():
    lock = yaml.safe_load((ROOT / ".github/workflows/shepherd.lock.yml").read_text())
    assert FRONTMATTER["engine"]["durable"]["retention-days"] == 65
    assert lock["concurrency"]["group"] == "gh-aw-durable-shepherd-${{ inputs.issue }}"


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


@pytest.mark.parametrize("name", ["inference-campaign", "plugin-campaign", "experiment-campaign"])
def test_code_that_an_agent_wrote_runs_without_secrets_and_with_a_token_that_only_reads(name):
    worker = yaml.safe_load(source(f"{name}.yml"))["jobs"]["worker"]
    assert worker["permissions"] == {"contents": "read"} and "environment" not in worker
    assert "secrets." not in json.dumps(worker) and "github.token" not in json.dumps(worker)


@pytest.mark.parametrize(
    "agent, worker, job, file",
    [
        ("add-aklr-plugin", "plugin-campaign", "worker", "plugin/plugin.patch"),
    ],
)
def test_a_file_that_an_agent_uploads_is_downloaded_to_where_it_is_read(agent, worker, job, file):
    text = source(f"{agent}.md")
    allowed = yaml.safe_load(text.split("---")[1])["safe-outputs"]["upload-artifact"]["allowed-paths"]
    steps = yaml.safe_load(source(f"{worker}.yml"))["jobs"][job]["steps"]
    folder = allowed[0].removesuffix("/**")
    (download,) = (step["with"] for step in steps if step.get("with", {}).get("name") == folder)
    # The artifact keeps the path of the file in the agent's workspace.
    assert Path(download.get("path", "."), folder, Path(file).name) == Path(file)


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
    job = yaml.safe_load((ROOT / ".github/workflows/shepherd.lock.yml").read_text())["jobs"]["safe_outputs"]
    names = [step.get("name") for step in job["steps"]]
    (check,) = [step for step in job["steps"] if step.get("name", "").startswith("Refuse a round")]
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
    environment = {"GITHUB_REPOSITORY": "o/r", "GITHUB_SHA": "a1", "GITHUB_RUN_ID": "20", **TRUSTED}
    script = f'gh() {{ case "$2" in */tarball/*) cat {tmp_path}/archive ;; *) command gh "$@" ;; esac; }}\n'
    code, _ = bash(script + check["run"], tmp_path, answers, GH_AW_AGENT_OUTPUT=str(output), **environment)
    assert (code == 0) == allowed
