import base64
import importlib.util
import json
import os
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
MAINTAIN = "maintain-pull-requests"
RELEASE, UPGRADE = "fortnightly-release", "fortnightly-stack-upgrade"
BOOK, VERIFY = "weekly-book-update", "book-gpu-verify"
PR_COMMAND = (
    "github.event_name != 'issue_comment' || (github.event.action == 'created' && "
    "github.event.issue.pull_request && contains(github.event.comment.body, '@aklr-shepherd') && "
    "github.event.comment.user.type == 'User')"
)
ISSUE_PASS = "github.event_name != 'issue_comment' && !inputs.pr"
GATE = "needs.pre_activation.outputs.activated == 'true' && (!inputs.pr || github.ref == 'refs/heads/main')"
SKILLS = {RELEASE: "release", UPGRADE: "upgrade-stack"}
MODEL = "Claude-Opus-5.5"
APP = "aklr-shepherd[bot]"
NODE_WORKFLOW = yaml.safe_load((LOCKS / "shepherd-spur.yml").read_text())


def read_workflow_source(name):
    front, prompt = (SHEPHERD / f"workflows/{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
    return yaml.safe_load(front), prompt


def merge_frontmatter(shared, front):
    if isinstance(shared, dict) and isinstance(front, dict):
        mine = {
            key: merge_frontmatter(shared[key], value) if key in shared else value
            for key, value in front.items()
        }
        return {**shared, **mine}
    if isinstance(shared, list) and isinstance(front, list):
        return shared + [item for item in front if item not in shared]
    return front


def load_resolved_workflow(name):
    front, prompt = read_workflow_source(name)
    bodies = []
    for entry in front.get("imports", []):
        path, given = (entry, {}) if isinstance(entry, str) else (entry["uses"], entry["with"])
        text = (SHEPHERD / "workflows" / path).read_text()
        for key, value in given.items():
            text = text.replace("${{ github.aw.import-inputs.%s }}" % key, value)
        assert "import-inputs" not in text, path
        shared, _, body = text.removeprefix("---\n").partition("\n---")
        shared = yaml.safe_load(shared)
        shared.pop("import-schema", None)
        front = merge_frontmatter(shared, front)
        bodies.append(body.lstrip("\n"))
    return front, "".join(bodies) + prompt


def load_compiled_lock(name):
    return yaml.safe_load((LOCKS / f"{name}.lock.yml").read_text())


def leaf_paths(mapping, prefix=()):
    paths = set()
    for key, value in mapping.items():
        paths |= leaf_paths(value, (*prefix, key)) if isinstance(value, dict) else {(*prefix, key)}
    return paths


def written_steps(front):
    for key in ("steps", "pre-steps", "pre-agent-steps", "post-steps"):
        for step in front.get(key) or []:
            yield key, step
    for step in (front.get("safe-outputs") or {}).get("steps") or []:
        yield "safe-outputs.steps", step
    custom = {f"jobs.{name}": job for name, job in (front.get("jobs") or {}).items()}
    outputs = (front.get("safe-outputs") or {}).get("jobs") or {}
    custom |= {f"safe-outputs.jobs.{name}": job for name, job in outputs.items()}
    for where, job in custom.items():
        for key in ("steps", "pre-steps", "setup-steps"):
            for step in job.get(key) or []:
                yield f"{where}.{key}", step


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_every_requirements_file_a_step_installs_from_exists(path):
    front, _ = load_resolved_workflow(path.stem)
    for where, step in written_steps(front):
        for named in re.findall(r"requirements[\w./-]*\.txt", step.get("run", "")):
            assert (REPOSITORY / named).is_file(), (where, step.get("name"), named)


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_step_that_pipes_fails_when_the_command_before_the_pipe_fails(path):
    front, _ = load_resolved_workflow(path.stem)
    piped = [
        (where, step)
        for where, step in written_steps(front)
        if re.search(r"(?<!\|)\|(?!\|)", re.sub(r"'[^']*'", "''", step.get("run", "")))
    ]
    assert not [(where, step.get("name")) for where, step in piped if step.get("shell") != "bash"]
    if path.stem == RELEASE:
        assert {where for where, _ in piped} == {
            "jobs.report.steps",
            "jobs.draft.steps",
            "jobs.publish.steps",
        }


def test_a_workflow_and_its_imports_set_nothing_twice_but_the_network_allow_list():
    for path in SOURCES:
        front, _ = read_workflow_source(path.stem)
        seen = leaf_paths({key: value for key, value in front.items() if key != "imports"})
        for entry in front["imports"]:
            shared = (
                SHEPHERD / "workflows" / (entry if isinstance(entry, str) else entry["uses"])
            ).read_text()
            shared = yaml.safe_load(shared.removeprefix("---\n").partition("\n---")[0])
            shared.pop("import-schema", None)
            mine = leaf_paths(shared)
            twice = {
                one
                for one in mine
                for other in seen
                if one[: len(other)] == other or other[: len(one)] == one
            }
            assert twice <= {("network", "allowed"), ("steps",)}, (path.stem, entry, twice)
            seen |= mine


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert [path.stem for path in SOURCES] == sorted(
        [FOREMAN, PLAYBOOK, DOCTOR, MAINTAIN, RELEASE, UPGRADE, BOOK]
    )
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]
    for path in SOURCES:
        assert load_resolved_workflow(path.stem)[0]["name"] == path.stem
    assert sorted(path.name for path in LOCKS.glob("fortnightly*")) == [
        f"{name}.lock.yml" for name in (RELEASE, UPGRADE)
    ]
    assert [path.name for path in LOCKS.glob("shepherd*")] == ["shepherd-spur.yml"]
    assert not (SHEPHERD.parent / ".github").exists()


def test_no_workflow_has_the_name_of_a_skill():
    skills = {path.parent.name for path in (REPOSITORY / "harness/skills").glob("*/SKILL.md")}
    files = [path for path in LOCKS.iterdir() if path.suffix in (".yml", ".yaml")]
    workflows = {path.name.split(".")[0] for path in files}
    workflows |= {re.search(r'^name: "?([^"\n]+)', path.read_text(), re.M)[1] for path in files}
    assert {RELEASE, UPGRADE} <= workflows
    assert set(SKILLS.values()) <= skills and not workflows & skills


def test_every_document_a_prompt_or_a_page_names_exists():
    pages = [*SOURCES, *SHEPHERD.glob("*.md"), SHEPHERD / "scripts/campaign-runner/campaign.md"]
    named = {
        name
        for page in pages
        for name in re.findall(r"harness/automations/shepherd/([A-Z]+\.md)", page.read_text())
    } | {
        name for page in SHEPHERD.glob("*.md") for name in re.findall(r"\]\(([A-Z]+\.md)\)", page.read_text())
    }
    assert named and all((SHEPHERD / name).exists() for name in named)
    assert sorted(page.name for page in SHEPHERD.glob("*.md")) == ["README.md", "RESOURCES.md"]


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(path):
    front, _ = load_resolved_workflow(path.stem)
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert front["name"] == path.stem
    assert ".github/workflows/" + path.name not in (LOCKS / f"{path.stem}.lock.yml").read_text()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_model_gateway_is_declared_to_gh_aws_api_proxy(path):
    front, _ = load_resolved_workflow(path.stem)
    app_email = f"360608838+{APP}@users.noreply.github.com"
    git_identity = {
        "GIT_AUTHOR_NAME": APP,
        "GIT_AUTHOR_EMAIL": app_email,
        "GIT_COMMITTER_NAME": APP,
        "GIT_COMMITTER_EMAIL": app_email,
    }
    assert front["engine"]["env"] == {
        "ANTHROPIC_API_KEY": "${{ secrets.SHEPHERD_LLM_API_KEY }}",
        "ANTHROPIC_BASE_URL": "https://llm-api.amd.com/Anthropic",
        **git_identity,
    }
    assert front["sandbox"]["agent"]["targets"] == {"anthropic": {"auth-header": "Ocp-Apim-Subscription-Key"}}
    jobs = load_compiled_lock(path.stem)["jobs"]
    engine_steps = [step for step in jobs["agent"]["steps"] if "GIT_AUTHOR_NAME" in step.get("env", {})]
    assert len(engine_steps) == 1
    assert {name: engine_steps[0]["env"][name] for name in git_identity} == git_identity
    assert "github-actions[bot]" not in json.dumps(engine_steps[0]["env"])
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
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    pins = {}
    for action, sha in re.findall(r"uses: (\S+)@([0-9a-f]{40})", lock):
        pins.setdefault(action, set()).add(sha)
    assert pins and not {action: shas for action, shas in pins.items() if len(shas) > 1}
    for source_path in (path, *(SHEPHERD / "workflows/shared").glob("*.md")):
        assert not re.findall(r"uses: \S+@[0-9a-f]{40}", source_path.read_text())


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_no_job_on_the_shepherds_runner_runs_what_an_agent_left_in_its_checkout(path):
    for name, job in load_compiled_lock(path.stem)["jobs"].items():
        checkouts = [
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        ]
        if job["runs-on"] == "aklr-shepherd" and checkouts:
            names = [step.get("name") for step in job["steps"]]
            assert names.index("Start from an empty workspace") < min(checkouts), name


def test_spurs_key_is_the_nodes_job_alone_and_no_script_is_handed_the_models():
    for path in SOURCES:
        front, _ = load_resolved_workflow(path.stem)
        assert "mcp-servers" not in front
        assert "SPUR" not in json.dumps(front["network"])
        assert "state" not in json.dumps(front["sandbox"]["agent"].get("mounts", []))
        for name, job in load_compiled_lock(path.stem)["jobs"].items():
            assert "SPUR" not in json.dumps(job), (path.stem, name)
    assert "LLM" not in json.dumps(NODE_WORKFLOW) and "gh-aw" not in json.dumps(NODE_WORKFLOW["jobs"])
    assert "SPUR" not in json.dumps(NODE_WORKFLOW["jobs"]["after"]) and "SPUR" not in json.dumps(
        NODE_WORKFLOW.get("env")
    )
    holds = [step for step in NODE_WORKFLOW["jobs"]["node"]["steps"] if "SPUR" in json.dumps(step)]
    assert [step["run"] for step in holds] == [
        'python3 -I "$SHEPHERD" node --config "$POLICY" --issue "$ISSUE"'
    ]
    assert {name: value for name, value in holds[0]["env"].items() if "SPUR" in name} == {
        "SHEPHERD_SPUR_SSH_KEY": "${{ secrets.SHEPHERD_SPUR_SSH_KEY }}",
        "SHEPHERD_SPUR_HOST": "${{ vars.SHEPHERD_SPUR_HOST }}",
        "SHEPHERD_SPUR_KNOWN_HOSTS": "${{ vars.SHEPHERD_SPUR_KNOWN_HOSTS }}",
    }
    jobs = load_compiled_lock(PLAYBOOK)["jobs"]
    scripted = [jobs[name] for name in ("gate", "answer_request", "progress")]
    scripted += [load_compiled_lock(FOREMAN)["jobs"][name] for name in ("gate", "answer_request", "progress")]
    assert "SHEPHERD_LLM_API_KEY" not in json.dumps(scripted)


def test_the_foreman_starts_the_workflows_it_lists_and_does_an_ordinary_task_itself():
    front, prompt = load_resolved_workflow(FOREMAN)
    outputs = front["safe-outputs"]
    assert set(outputs) - {"github-app", "threat-detection", "report-failure-as-issue"} == {
        "dispatch-workflow",
        "create-pull-request",
        "jobs",
    }
    assert {"bash", "edit", "github"} == set(front["tools"]) and front["tools"]["bash"] == [":*"]
    assert front["tools"]["github"]["min-integrity"] == "approved"
    assert set(front["permissions"].values()) == {"read"}
    assert set(front["permissions"]) == {"contents", "issues", "pull-requests", "actions"}
    pull = outputs["create-pull-request"]
    assert (pull["draft"], pull["base-branch"], pull["auto-close-issue"]) == (True, "main", False)
    assert not {"allowed-files", "protected-files", "allow-workflows", "auto-merge"} & set(pull)
    assert list(outputs["jobs"]) == ["answer-request"]
    answer = outputs["jobs"]["answer-request"]
    assert set(answer["inputs"]) == {"issue", "rev", "message", "status"}
    assert all(field["required"] for field in answer["inputs"].values())
    assert answer["inputs"]["status"]["options"] == ["done", "needs-owner", "idle"]
    assert answer["max"] == outputs["dispatch-workflow"]["max"] == pull["max"]
    assert "needs.agent.result == 'success'" in answer["if"] and "detection_success == 'true'" in answer["if"]
    assert "`answer_request`" in prompt and "An ordinary task" in prompt
    started = outputs["dispatch-workflow"]["workflows"]
    assert sorted(started) == sorted(
        path.stem for path in SOURCES if path.stem not in (FOREMAN, RELEASE, UPGRADE, BOOK)
    )
    lock = (LOCKS / f"{FOREMAN}.lock.yml").read_text()
    for name in started:
        on = load_resolved_workflow(name)[0][True]
        tool = name.replace("-", "_")
        assert f'"name": "{tool}"' in lock and f"`{tool}`" in prompt and f"`{name}`" in prompt
        assert on["bots"] == [APP]
        if name == MAINTAIN:
            pr = on["workflow_dispatch"]["inputs"]["pr"]
            comment = on["workflow_dispatch"]["inputs"]["comment_id"]
            assert on["workflow_dispatch"]["inputs"] == {"pr": pr, "comment_id": comment}
            assert (pr["type"], pr["required"]) == ("string", True)
            assert (comment["type"], comment.get("required", False)) == ("string", False)
            continue
        issue = on["workflow_dispatch"]["inputs"]["issue"]
        assert issue["type"] == "string" and issue.get("required", False) is (name == PLAYBOOK)
        assert set(on["workflow_dispatch"]["inputs"]) - {"issue"} == ({"run"} if name == DOCTOR else set())
    assert outputs["dispatch-workflow"]["target-ref"] == "main"
    handlers = load_compiled_lock(FOREMAN)["jobs"]["safe_outputs"]["steps"]
    config = next(
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in handlers
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    )
    assert json.loads(config)["dispatch_workflow"]["target-ref"] == "main"
    on = front[True]
    assert on["issues"] == {"types": ["labeled", "closed"], "names": ["shepherd"]}
    assert on["issue_comment"] == {"types": ["created"]}
    assert on["workflow_dispatch"]["inputs"]["pr"]["type"] == "string"
    assert set(on) == {"issues", "issue_comment", "workflow_dispatch", "bots", "stale-check"}
    assert on["bots"] == [APP]
    assert front["checkout"] == {"pull-request": False}
    assert (
        PR_COMMAND in front["if"] and "contains(github.event.issue.labels.*.name, 'shepherd')" in front["if"]
    )
    jobs = load_compiled_lock(FOREMAN)
    assert jobs["concurrency"].get("cancel-in-progress") is not True and jobs["concurrency"]["queue"] == "max"
    assert "github.event.issue.number" in jobs["concurrency"]["group"]
    jobs = jobs["jobs"]
    assert "contains(github.event.issue.labels.*.name, 'shepherd')" in jobs["pre_activation"]["if"]
    assert jobs["gate"]["needs"] == "pre_activation"
    assert " ".join(jobs["gate"]["if"].split()) == GATE and PR_COMMAND in jobs["pre_activation"]["if"]
    gate_names = [step.get("name") or step.get("uses", "") for step in jobs["gate"]["steps"]]
    assert gate_names.index("Start from an empty workspace") < next(
        index for index, name in enumerate(gate_names) if "create-github-app-token" in name
    )
    assert "github.event.label.name == 'shepherd'" in jobs["pre_activation"]["if"]
    assert "github.event_name != 'issues'" in jobs["pre_activation"]["if"]
    assert not [step for step in jobs["agent"]["steps"] if step.get("name") == "Checkout PR branch"]
    enter = next(step for step in jobs["gate"]["steps"] if step.get("id") == "enter")
    assert enter["env"]["MEMBERS"] == "${{ vars.SHEPHERD_ALLOWED_USERS }}"
    assert enter["env"]["PR"] == "${{ inputs.pr }}" and '${PR:+--pr "$PR"}' in enter["run"]
    assert '"$SHEPHERD" enter' in enter["run"] and '--actor "$GITHUB_TRIGGERING_ACTOR"' in enter["run"]
    assert (
        'jq -r ".pr // empty"' in enter["run"]
        and jobs["gate"]["outputs"]["pr"] == "${{ steps.enter.outputs.pr }}"
        and jobs["gate"]["outputs"]["comment_id"] == "${{ steps.enter.outputs.comment_id }}"
    )
    gate_progress = next(
        step for step in jobs["gate"]["steps"] if '"$SHEPHERD" progress' in step.get("run", "")
    )
    assert gate_progress["if"] == ISSUE_PASS
    gate_checkout = next(step for step in jobs["gate"]["steps"] if "actions/checkout" in step.get("uses", ""))
    assert gate_checkout["with"] == {"persist-credentials": False}
    assert "gate" in jobs["agent"]["needs"] and "needs.gate.outputs.due == 'true'" in jobs["agent"]["if"]
    hand = front["steps"][0]
    assert hand["if"] == "needs.gate.outputs.pr == ''"
    assert "The pull request: `${{ needs.gate.outputs.pr }}`" in prompt
    assert "`${{ needs.gate.outputs.comment_id }}`" in prompt
    assert "shepherd.py handover" in hand["run"] and "--playbook" not in hand["run"]
    assert front["safe-outputs"]["report-failure-as-issue"] is False
    record = jobs["answer_request"]
    assert {"agent", "detection"} <= set(record["needs"]) and answer["if"] in record["if"]
    assert '"$SHEPHERD" record' in record["steps"][-1]["run"] and "SHEPHERD_ALLOWED_USERS" not in json.dumps(
        record
    )
    assert {"agent", "answer_request"} <= set(jobs["progress"]["needs"])
    assert any('"$SHEPHERD" progress' in step.get("run", "") for step in jobs["progress"]["steps"])
    assert jobs["agent"]["timeout-minutes"] >= front["timeout-minutes"] + 15
    assert jobs["agent"]["permissions"] == {name: "read" for name in sorted(front["permissions"])}
    assert starts(FOREMAN, ran="needs.gate.result == 'success'", guard=ISSUE_PASS) == [
        "start=()",
        '[[ "$FAILED" != true ]] || start+=(--doctor-run "$GITHUB_RUN_ID")',
        """left=$(jq -ce . "$RUNNER_TEMP/shepherd-left.json" 2> /dev/null) || left='{"nodes":[],"foreman":false}'""",
        'for issue in $(jq -r ".nodes[]" <<< "$left"); do',
        '  start+=(--node "$issue")',
        "done",
        '! jq -e ".foreman" <<< "$left" > /dev/null || start+=(--foreman)',
        START,
    ]
    assert load_compiled_lock(PLAYBOOK)["run-name"] == "optimize-and-deliver-kernels #${{ inputs.issue }}"
    ran = [step.get("run", "") for step in load_compiled_lock(FOREMAN)["jobs"]["progress"]["steps"]]
    left = next(index for index, run in enumerate(ran) if '"$SHEPHERD" leftovers' in run)
    assert load_compiled_lock(FOREMAN)["jobs"]["progress"]["steps"][left]["shell"] == "bash"
    assert left < next(index for index, run in enumerate(ran) if '"$SHEPHERD" progress' in run)


DOCTOR_LOCK, FOREMAN_LOCK, NODE_FILE = "diagnose-stops.lock.yml", "foreman.lock.yml", "shepherd-spur.yml"


START = 'python3 -I "$SHEPHERD" start --config "$POLICY" "${start[@]}"'


def starts(name, env=(), ran="needs.agent.result != 'skipped'", guard=None):
    jobs = load_compiled_lock(name)["jobs"]
    progress, last = jobs["progress"], jobs["progress"]["steps"][-1]
    assert set(jobs) - {"progress", "conclusion", "pre_activation"} == set(progress["needs"])
    condition = " && ".join(
        filter(None, ["always()", guard, f"({ran} || contains(needs.*.result, 'failure'))"])
    )
    assert progress["if"].strip() == condition
    assert last["if"] == "always()" and last["env"] == {
        "GH_TOKEN": "${{ steps.app.outputs.token }}",
        "FAILED": "${{ contains(needs.*.result, 'failure') || job.status == 'failure' }}",
        **dict(env),
    }
    token = next(step for step in progress["steps"] if step.get("id") == "app")
    assert token["with"]["permission-actions"] == "write"
    assert not re.search(r"SPUR|LLM|ALLOWED_USERS", json.dumps(progress))
    return last["run"].splitlines()


def test_the_playbooks_agent_answers_through_a_safe_output_and_no_job_of_its_run_waits_for_a_batch():
    front, _ = load_resolved_workflow(PLAYBOOK)
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == ["aklr/plugins/aiter/provider/**", "harness/skills/kernel-optimization-book/**"]
    assert front["safe-outputs"]["create-pull-request"]["allow-full-history-fetch"] is True
    handlers = load_compiled_lock(PLAYBOOK)["jobs"]["safe_outputs"]["steps"]
    config = next(
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in handlers
        if "env" in step and "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step["env"]
    )
    assert json.loads(config)["create_pull_request"]["allow_full_history_fetch"] is True
    assert set(front[True]) == {"workflow_dispatch", "bots", "stale-check"}
    assert "github.run_id" in front["concurrency"]["group"] and "concurrency" not in front["engine"]
    assert front["tools"]["github"] is False and front["permissions"] == {"contents": "read"}
    assert front["tools"]["cli-proxy"] is True
    assert "mounts" not in front["sandbox"]["agent"]
    answer = front["safe-outputs"]["jobs"]["answer-request"]
    assert {name for name, field in answer["inputs"].items() if field.get("required")} == {
        "issue",
        "rev",
        "message",
    }
    assert {"batch", "outcomes"} <= set(answer["inputs"]) and "batches" not in answer["inputs"]
    assert "max" not in answer and "detection_success == 'true'" in answer["if"]
    assert "needs.agent.result == 'success'" in answer["if"]
    jobs = load_compiled_lock(PLAYBOOK)["jobs"]
    record = jobs["answer_request"]
    assert {"agent", "detection"} <= set(record["needs"]) and answer["if"] in record["if"]
    assert record["steps"][-1]["timeout-minutes"] <= 15 and '"$SHEPHERD" record' in record["steps"][-1]["run"]
    observe = next(step for step in jobs["gate"]["steps"] if step.get("id") == "observe")
    assert '--issue "$ISSUE"' in observe["run"] and observe["env"]["ISSUE"] == "${{ inputs.issue }}"
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(jobs)
    assert set(jobs) == {
        "pre_activation", "activation", "gate", "agent", "detection", "answer_request", "safe_outputs",
        "progress", "conclusion",
    }  # fmt: skip
    assert "shepherd-inbox" not in json.dumps(jobs)
    manual = (SHEPHERD / "RESOURCES.md").read_text().split("\n---\n")[0]
    work = yaml.safe_load(manual)["execution"]["work_dir"]
    assert work.startswith("/var/tmp/") and "upload-artifact" not in json.dumps(jobs["gate"])
    hand = front["steps"][0]["run"]
    assert "shepherd.py handover" in hand and "--to /tmp/gh-aw/agent/shepherd" in hand
    assert f"--playbook {PLAYBOOK}" in hand and '"type":"noop"' in hand
    assert "answer_request" in jobs["progress"]["needs"]
    assert jobs["agent"]["timeout-minutes"] >= front["timeout-minutes"] + 15
    assert jobs["agent"]["permissions"] == {"contents": "read"}
    assert jobs["detection"]["timeout-minutes"] >= 20
    assert front["safe-outputs"]["report-failure-as-issue"] is False
    assert 'GH_AW_FAILURE_REPORT_AS_ISSUE: "false"' in (LOCKS / f"{PLAYBOOK}.lock.yml").read_text()
    assert "python" not in front["network"]["allowed"]
    assert starts(PLAYBOOK, {"ISSUE": "${{ inputs.issue }}"}.items()) == [
        "start=(--foreman) code=0",
        '[[ "$FAILED" != true ]] || start+=(--doctor-run "$GITHUB_RUN_ID")',
        'if after=$(python3 -I "$SHEPHERD" after --config "$POLICY" --issue "$ISSUE"); then',
        '  echo "$after"',
        '  ! jq -e .doctor <<< "$after" > /dev/null || start+=(--doctor "$ISSUE")',
        '  ! jq -e .node <<< "$after" > /dev/null || start+=(--node "$ISSUE")',
        "else",
        "  code=1",
        "fi",
        f"{START} || code=1",
        'exit "$code"',
    ]


def test_the_nodes_workflow_holds_one_requests_node_and_starts_what_comes_next():
    assert set(NODE_WORKFLOW[True]) == {"workflow_dispatch"}
    assert NODE_WORKFLOW[True]["workflow_dispatch"]["inputs"]["issue"]["required"] is True
    assert NODE_WORKFLOW["concurrency"] == {
        "group": "shepherd-spur-${{ inputs.issue }}",
        "cancel-in-progress": False,
    }
    assert NODE_WORKFLOW["permissions"] == {"contents": "read"} and set(NODE_WORKFLOW["jobs"]) == {
        "node",
        "after",
    }
    node, after = NODE_WORKFLOW["jobs"]["node"], NODE_WORKFLOW["jobs"]["after"]
    for job in (node, after):
        names = [step.get("name") for step in job["steps"]]
        checkout = next(
            i for i, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        )
        assert job["runs-on"] == "aklr-shepherd" and names.index("Start from an empty workspace") < checkout
    lock = (LOCKS / f"{PLAYBOOK}.lock.yml").read_text()
    pinned = dict(re.findall(r"uses: (\S+)@[0-9a-f]{40} # (\S+)", lock))
    used = re.findall(r"uses: (\S+)@(\S+)", (LOCKS / NODE_FILE).read_text())
    assert used and all(pinned[action] == version for action, version in used)
    assert after["needs"] == ["node"] and after["if"] == "always()"
    said = next(step for step in after["steps"] if step.get("id") == "next")
    assert said["env"]["FAILED"] == "${{ needs.node.result != 'success' }}"
    assert 'after --config "$POLICY" --issue "$ISSUE" --node "${failed[@]}"' in said["run"]
    token = next(step for step in after["steps"] if step.get("id") == "app")
    assert token["with"]["permission-actions"] == "write"
    last = after["steps"][-1]
    assert last["if"] == "always()" and last["run"].splitlines() == [
        "start=()",
        '[[ "$NODE" != true ]] || start+=(--node "$ISSUE")',
        '[[ -n "$NODE" ]] || start+=(--doctor-run "$GITHUB_RUN_ID")',
        '[[ "$DOCTOR" != true ]] || start+=(--doctor "$ISSUE")',
        '[[ "$FOREMAN" != true ]] || start+=(--foreman)',
        START,
    ]


def test_the_doctors_verdict_is_recorded_by_a_script_and_a_doctor_that_says_nothing_leaves_the_owner():
    front, prompt = load_resolved_workflow(DOCTOR)
    verdict = front["safe-outputs"]["jobs"]["doctor-verdict"]
    assert set(verdict["inputs"]) == {"verdict", "message"}
    assert verdict["inputs"]["verdict"]["options"] == ["retry", "needs-owner"]
    assert (
        "needs.agent.result == 'success'" in verdict["if"] and "detection_success == 'true'" in verdict["if"]
    )
    assert "`doctor_verdict`" in prompt and "needs-doctor" in prompt
    jobs = load_compiled_lock(DOCTOR)["jobs"]
    record = jobs["doctor_verdict"]
    assert {"agent", "detection"} <= set(record["needs"]) and record["steps"][-1]["env"][
        "ISSUE"
    ] == "${{ inputs.issue }}"
    run = record["steps"][-1]["run"]
    assert '"$SHEPHERD" verdict --config "$POLICY" --issue "$ISSUE"' in run
    assert 'start+=(--node "$ISSUE")' in run and "start+=(--foreman)" in run and run.endswith(START + "\n")
    assert '--message="$(jq -r .message' in run
    settle = jobs["settle"]
    assert "doctor_verdict" in settle["needs"]
    assert settle["if"] == "always() && inputs.issue != '' && needs.doctor_verdict.result != 'success'"
    assert (
        '"$SHEPHERD" verdict --config "$POLICY" --issue "$ISSUE" --verdict default'
        in settle["steps"][-1]["run"]
    )
    assert not re.search(r"SPUR|LLM_API_KEY", json.dumps([record, settle]))
    (logs,) = [step for step in jobs["agent"]["steps"] if "shepherd.py logs" in step.get("run", "")]
    assert (
        logs["env"]["GH_TOKEN"] == "${{ github.token }}"
        and "--to /tmp/gh-aw/agent/failed-logs || true" in logs["run"]
    )
    assert jobs["agent"]["permissions"]["actions"] == "read"
    assert "/tmp/gh-aw/agent/failed-logs/<run>-<job>.log" in prompt


def release_script():
    spec = importlib.util.spec_from_file_location("release", SHEPHERD / "scripts/release.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


FORTNIGHTLY_TRIGGERS = {"schedule", "workflow_run", "workflow_dispatch", "bots", "stale-check"}
BUILT_IN_OUTPUTS = {"github-app", "threat-detection", "report-failure-as-issue", "mentions"}
WORKFLOW_RUN_CONCLUSIONS = ["success", "failure", "timed_out"]
UPGRADE_UNPROTECTED = ["README.md", "pyproject.toml", "requirements.txt"]


ANY_FAILURE = "always() && contains(needs.*.result, 'failure')"


def assert_fortnightly_frame(
    name, script, branches, timeouts=(120, 140), doctor_if=ANY_FAILURE, imports=("shared/shepherd.md",)
):
    front, prompt = load_resolved_workflow(name)
    mine, _ = read_workflow_source(name)
    assert mine["imports"] == list(imports)
    assert (front["max-ai-credits"], front["max-daily-ai-credits"]) == (-1, -1)
    on = front[True]
    assert set(on) == FORTNIGHTLY_TRIGGERS
    assert script.BEIJING_TZ.utcoffset(None).total_seconds() == 8 * 3600
    assert on["workflow_run"] == {
        "workflows": [yaml.safe_load((LOCKS / script.CI_WORKFLOW).read_text())["name"]],
        "types": ["completed"],
        "branches": branches,
        "conclusion": WORKFLOW_RUN_CONCLUSIONS,
    }
    assert on["bots"] == [APP]
    inputs = (on["workflow_dispatch"] or {}).get("inputs", {})
    assert all((field["type"], field["default"]) == ("boolean", False) for field in inputs.values())
    assert set(front["permissions"].values()) == {"read"}
    assert front["tools"]["github"] is False and front["tools"]["cli-proxy"] is True
    assert front["safe-outputs"]["mentions"] == {"allowed-collaborators": True}

    jobs = load_compiled_lock(name)["jobs"]
    gate, agent, doctor = (jobs[job_name] for job_name in ("gate", "agent", "doctor"))
    assert "needs" not in gate and gate["runs-on"] == "aklr-shepherd"
    assert not [step for step in gate["steps"] if "create-github-app-token" in step.get("uses", "")]
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert "${{" not in decide_step["run"]
    assert "gate" in agent["needs"] and "gate" in jobs["safe_outputs"]["needs"]
    assert (front["timeout-minutes"], agent["timeout-minutes"]) == timeouts
    assert agent["permissions"] == {job_name: "read" for job_name in sorted(front["permissions"])}
    handover_name = next(step["name"] for step in front["steps"] if "LINT_ENV" not in step.get("env", {}))
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == handover_name]
    assert handover_step["env"]["PHASE_JSON"] == "${{ needs.gate.outputs.decided }}"
    assert handover_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert handover_step["env"]["GH_REPO"] == "${{ github.repository }}"
    assert handover_step["env"]["STATE_DIR"] == f"/tmp/gh-aw/agent/{SKILLS[name]}"
    assert "| while" not in handover_step["run"] and "|| true" not in handover_step["run"]
    assert not re.search(r"release\.py\"? (draft|publish|report)", handover_step["run"])
    assert '"$RELEASE_SCRIPT" stack' not in handover_step["run"]
    assert not [step["uses"] for step in agent["steps"] if re.search("python|haskell", step.get("uses", ""))]
    assert "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps(agent)

    assert doctor["runs-on"] == "aklr-shepherd"
    assert doctor["if"] == doctor_if
    token = next(step for step in doctor["steps"] if step.get("id") == "app")
    assert {key: value for key, value in token["with"].items() if key.startswith("permission-")} == {
        "permission-actions": "write"
    }
    assert doctor["steps"][-1]["run"] == START.replace('"${start[@]}"', '--doctor-run "$GITHUB_RUN_ID"')
    assert not re.search(r"SPUR|LLM|ALLOWED_USERS", json.dumps([gate, doctor]))

    assert f"`harness/skills/{SKILLS[name]}/SKILL.md`" in prompt
    assert (REPOSITORY / f"harness/skills/{SKILLS[name]}/SKILL.md").exists()
    prompt = " ".join(prompt.split())
    assert "`gh` has no token here" in prompt
    assert "shell and `gh`" not in prompt and "`gh api`" not in prompt
    return front, on, jobs, handover_step


def test_the_stack_upgrade_is_its_own_pull_request_with_its_own_label():
    script = release_script()
    label, prefix = script.UPGRADE_LABEL, script.UPGRADE_BRANCH_PREFIX
    assert prefix == label + "/" and SKILLS[UPGRADE] == label
    front, on, jobs, handover_step = assert_fortnightly_frame(
        UPGRADE,
        script,
        [prefix + "**"],
        imports=("shared/shepherd.md", "shared/code-lint.md"),
    )
    assert len(front["steps"]) == 2
    assert [entry["cron"] for entry in on["schedule"]] == ["0 16 * * 6"]
    assert on["workflow_dispatch"] is None
    assert front["max-turns"] == 100000
    assert front["checkout"] == {"fetch-depth": 0, "fetch": [prefix + "*"]}

    outputs = front["safe-outputs"]
    assert set(outputs) - BUILT_IN_OUTPUTS == {
        "create-pull-request",
        "push-to-pull-request-branch",
        "update-pull-request",
        "close-pull-request",
        "add-comment",
        "mark-pull-request-as-ready-for-review",
    }
    pull, push = outputs["create-pull-request"], outputs["push-to-pull-request-branch"]
    resources_config = yaml.safe_load((SHEPHERD / "RESOURCES.md").read_text().split("\n---\n")[0])
    assert pull["labels"] == [label, resources_config["publication"]["ci_gpu_label"]]
    assert (pull["max"], pull["base-branch"]) == (1, "main")
    assert pull["preserve-branch-name"] is True and pull["recreate-ref"] is True
    assert pull["branch-prefix"] == prefix
    assert pull["fallback-as-issue"] is False and push["fallback-as-pull-request"] is False
    target = "${{ needs.gate.outputs.pr }}"
    assert push["target"] == target and push["required-labels"] == [label]
    for output in (pull, push):
        assert (output["signed-commits"], output["allow-workflows"]) == (False, True)
        assert output["protected-files"] == {"policy": "blocked", "exclude": UPGRADE_UNPROTECTED}
        assert not {"allowed-files", "excluded-files", "auto-merge"} & set(output)
    assert push["allow-merged-base-baseline"] is True and "allow-merged-base-baseline" not in pull
    assert outputs["update-pull-request"] == {"target": target, "title": False, "body": True}
    assert outputs["close-pull-request"] == {"max": 3, "target": "*", "required-labels": [label]}
    assert outputs["add-comment"] == {"max": 1, "target": "*", "required-labels": [label]}

    assert set(jobs) == {
        "pre_activation", "activation", "gate", "agent", "detection", "safe_outputs", "push_refused",
        "incomplete", "doctor", "conclusion",
    }  # fmt: skip
    for job_name, job in jobs.items():
        if job_name not in ("safe_outputs", "conclusion"):
            assert set((job.get("permissions") or {}).values()) <= {"read"}, job_name
    ran = [step.get("run", "") for job in jobs.values() for step in job.get("steps", [])]
    assert ran and not [run for run in ran if re.search(r"release\.py\"? (draft|publish|report)", run)]
    gate, agent, doctor = (jobs[job_name] for job_name in ("gate", "agent", "doctor"))
    assert gate["if"] == (
        "github.event_name != 'workflow_run' || "
        "github.event.workflow_run.head_repository.full_name == github.repository"
    )
    assert gate["permissions"] == {"actions": "read", "contents": "read", "pull-requests": "read"}
    assert set(gate["outputs"]) == {"decided", "phase", "pr"}
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert decide_step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "BRANCH": "${{ github.event.workflow_run.head_branch }}",
    }
    assert '[[ "$GITHUB_EVENT_NAME" != workflow_run ]] || given+=(--branch "$BRANCH")' in decide_step["run"]
    assert '"$RELEASE_SCRIPT" upgrade-phase --event "$GITHUB_EVENT_NAME" "${given[@]}")' in decide_step["run"]
    assert "needs.gate.outputs.phase == 'open' || needs.gate.outputs.phase == 'update'" in agent["if"]
    assert set(doctor["needs"]) == set(jobs) - {"doctor", "conclusion", "pre_activation"}
    assert '"$RELEASE_SCRIPT" status --pr "$pr")' in handover_step["run"]
    assert "`harness/skills/open-pr/SKILL.md`" in load_resolved_workflow(UPGRADE)[1]


def test_the_release_validates_main_on_its_weekly_timer_or_when_asked():
    script = release_script()
    front, on, jobs, handover_step = assert_fortnightly_frame(
        RELEASE, script, ["main"], doctor_if=ANY_FAILURE + " && needs.approve.result != 'failure'"
    )
    assert len(front["steps"]) == 1
    assert [entry["cron"] for entry in on["schedule"]] == ["0 16 * * 4"]
    for path in (
        SHEPHERD / "README.md",
        SHEPHERD / f"workflows/{RELEASE}.md",
        SHEPHERD / f"workflows/{UPGRADE}.md",
    ):
        text = path.read_text()
        assert str(script.ANCHOR_FRIDAY) not in text, path
    assert set(on["workflow_dispatch"]["inputs"]) == {"now", "trial"}
    assert front["permissions"] == {"contents": "read", "actions": "read"}
    assert front["checkout"] == {"fetch-depth": 0, "fetch": ["main", "site-data"]}
    assert set(jobs) == {
        "pre_activation", "activation", "gate", "validate", "report", "draft", "agent", "detection",
        "safe_outputs", "approve", "publish", "doctor", "conclusion",
    }  # fmt: skip

    gate, validate, report = (jobs[job_name] for job_name in ("gate", "validate", "report"))
    assert " ".join(gate["if"].split()) == (
        "github.event_name != 'workflow_run' || ( "
        "github.event.workflow_run.head_repository.full_name == github.repository && "
        "github.event.workflow_run.event == 'workflow_dispatch' )"
    )
    assert gate["permissions"] == {"actions": "read", "contents": "read"}
    assert set(gate["outputs"]) == {"decided", "phase", "version", "commit", "previous", "ci_run"}
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert decide_step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "RUN": "${{ github.event.workflow_run.id }}",
        "RELEASE_NOW": "${{ inputs.now }}",
    }
    assert '[[ "$GITHUB_EVENT_NAME" != workflow_run ]] || given+=(--run "$RUN")' in decide_step["run"]
    assert '[[ "$RELEASE_NOW" != true ]] || given+=(--now)' in decide_step["run"]
    assert '"$RELEASE_SCRIPT" release-phase --event "$GITHUB_EVENT_NAME" "${given[@]}")' in decide_step["run"]
    assert '"previous=\\(.previous // "")"' in decide_step["run"]

    assert validate["if"] == "needs.gate.outputs.phase == 'validate' && inputs.trial != true"
    assert validate["needs"] == "gate" and validate["permissions"] == {"contents": "read"}
    token, start = validate["steps"][-2:]
    assert not [step for step in validate["steps"] if "actions/checkout" in step.get("uses", "")]
    assert {key: value for key, value in token["with"].items() if key.startswith("permission-")} == {
        "permission-actions": "write"
    }
    assert start["env"] == {
        "GH_TOKEN": "${{ steps.app.outputs.token }}",
        "BRANCH": "${{ github.event.repository.default_branch }}",
    }
    assert start["run"] == (
        f'gh workflow run {script.CI_WORKFLOW} --repo "$GITHUB_REPOSITORY" --ref "$BRANCH" -f gpu_priority=high'
    )
    ci = yaml.safe_load((LOCKS / script.CI_WORKFLOW).read_text())
    assert "high" in ci[True]["workflow_dispatch"]["inputs"]["gpu_priority"]["options"]
    assert script.SHEPHERD_APP_LOGIN == APP

    assert report["if"] == "needs.gate.outputs.phase == 'report'" and report["needs"] == "gate"
    assert report["permissions"] == {"actions": "read", "contents": "read", "issues": "write"}
    assert report["steps"][-1]["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "RUN": "${{ needs.gate.outputs.ci_run }}",
    }
    assert 'release.py report --run "$RUN"' in report["steps"][-1]["run"]
    assert "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps([gate, report])


def test_a_green_validation_is_drafted_and_published_only_when_a_reviewer_approves():
    script = release_script()
    front, prompt = load_resolved_workflow(RELEASE)
    jobs = load_compiled_lock(RELEASE)["jobs"]
    draft, agent, approve, publish = (jobs[job_name] for job_name in ("draft", "agent", "approve", "publish"))

    assert draft["if"] == "needs.gate.outputs.phase == 'draft'" and draft["needs"] == "gate"
    assert draft["runs-on"] == "ubuntu-latest"
    assert draft["permissions"] == {"attestations": "write", "contents": "write", "id-token": "write"}
    (checkout,) = [step for step in draft["steps"] if "actions/checkout" in step.get("uses", "")]
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}
    assert any(step.get("run") == "python3 -m pip install build" for step in draft["steps"])
    built, attested, drafted, uploaded = draft["steps"][-4:]
    commit_and_version = {
        "GH_TOKEN": "${{ github.token }}",
        "COMMIT": "${{ needs.gate.outputs.commit }}",
        "VERSION": "${{ needs.gate.outputs.version }}",
    }
    assert built["id"] == "build" and built["env"] == commit_and_version
    assert 'release.py build \\\n  --commit "$COMMIT" --version "$VERSION")' in built["run"]
    assert 'echo "dist=$(jq -r \'.dist // ""\' <<< "$built")" >> "$GITHUB_OUTPUT"' in built["run"]
    assert attested["uses"].startswith("actions/attest-build-provenance@")
    assert attested["if"] == "steps.build.outputs.dist != ''"
    assert attested["with"]["subject-path"].splitlines() == [
        "${{ steps.build.outputs.dist }}/*.whl",
        "${{ steps.build.outputs.dist }}/*.tar.gz",
    ]
    assert not [step["uses"] for step in draft["steps"] if "sbom" in step.get("uses", "")]
    assert drafted["id"] == "draft" and drafted["env"] == commit_and_version | {
        "PREVIOUS": "${{ needs.gate.outputs.previous }}",
        "DIST": "${{ steps.build.outputs.dist }}",
    }
    assert '[[ -z "$PREVIOUS" ]] || given+=(--previous "$PREVIOUS")' in drafted["run"]
    assert '[[ -z "$DIST" ]] || given+=(--dist "$DIST")' in drafted["run"]
    assert 'release.py draft \\\n  --commit "$COMMIT" --version "$VERSION" "${given[@]}")' in drafted["run"]
    assert 'jq -r .generated_notes <<< "$drafted" > "$RUNNER_TEMP/generated-notes.md"' in drafted["run"]
    assert "${{" not in built["run"] + drafted["run"]
    assert uploaded["uses"].startswith("actions/upload-artifact@")
    assert {key: value for key, value in uploaded["with"].items() if key != "retention-days"} == {
        "name": "release-generated-notes",
        "path": "${{ runner.temp }}/generated-notes.md",
        "if-no-files-found": "error",
        "overwrite": True,
    }
    assert draft["outputs"] == {"release": "${{ steps.draft.outputs.release }}"}

    assert {"validate", "report", "draft"} <= set(agent["needs"])
    assert "!cancelled() && needs.draft.result == 'success'" in agent["if"]
    assert "needs.activation.result == 'success'" in agent["if"]
    assert set(front["safe-outputs"]) - BUILT_IN_OUTPUTS == {"update-release", "steps"}
    assert front["safe-outputs"]["update-release"] == {"max": 1, "footer": False}
    (config,) = {
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in jobs["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    }
    writes = {
        name for name in json.loads(config) if not re.match("noop|mentions|report_|create_report_", name)
    }
    assert writes == {"update_release"}
    for given in ("`update_release`", "`phase.json`", "`artifacts/`", "`draft`"):
        assert given in prompt, given
    assert "`harness/skills/release/references/release-notes.md`" in prompt

    environments = {name: job["environment"] for name, job in jobs.items() if "environment" in job}
    assert environments.pop("approve") == "release-approval" == script.RELEASE_ENVIRONMENT
    assert environments and all(
        environment == {"name": "shepherd", "deployment": False} for environment in environments.values()
    )
    assert {"gate", "draft", "safe_outputs"} <= set(approve["needs"])
    assert not approve.get("permissions") and "env" not in approve
    assert [step.get("run") for step in approve["steps"] if "ghes-host-config" != step.get("id")] == [
        'echo "A required reviewer approved this release."'
    ]
    assert {"gate", "draft", "detection", "approve"} <= set(publish["needs"])
    for waits in (approve, publish):
        assert "needs.gate.outputs.phase == 'draft' && inputs.trial != true" in waits["if"]
        assert "always()" not in waits["if"] and "cancelled()" not in waits["if"]
        assert waits["runs-on"] == "ubuntu-latest"
    doctor = jobs["doctor"]
    assert {"approve", "publish"} <= set(doctor["needs"])
    assert set(doctor["needs"]) == set(jobs) - {"doctor", "conclusion", "pre_activation"}
    assert publish["permissions"] == {"actions": "read", "contents": "write"}
    published = publish["steps"][-1]
    assert published["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "RELEASE": "${{ needs.draft.outputs.release }}",
        "COMMIT": "${{ needs.gate.outputs.commit }}",
        "VERSION": "${{ needs.gate.outputs.version }}",
    }
    assert (
        'release.py publish --release "$RELEASE" --commit "$COMMIT" --version "$VERSION"' in published["run"]
    )
    assert published["shell"] == "bash"
    ran = {name: " ".join(step.get("run", "") for step in job.get("steps", [])) for name, job in jobs.items()}
    assert [name for name, run in ran.items() if "release.py publish" in run] == ["publish"]
    assert [name for name, run in ran.items() if "release.py draft" in run] == ["draft"]
    assert [name for name, run in ran.items() if "release.py build" in run] == ["draft"]
    signers = {name for name, job in jobs.items() if "id-token" in (job.get("permissions") or {})}
    assert signers == {"draft"}
    assert not re.search(r"SPUR|LLM|APP_PRIVATE_KEY", json.dumps([draft, publish]))
    writers = {name for name, job in jobs.items() if "write" in (job.get("permissions") or {}).values()}
    assert writers == {"report", "draft", "publish", "safe_outputs", "conclusion"}
    assert not re.search(r"SPUR|LLM|APP_PRIVATE_KEY", json.dumps(approve))

    readme = " ".join((SHEPHERD / "README.md").read_text().split())
    assert "`release-approval`, with Required reviewers, before the first release" in readme
    assert "Required reviewers" in readme
    assert "approves `approve` in `release-approval`" in readme
    assert "Rejecting the approval publishes nothing and starts no doctor" in readme
    assert "later runs of `fortnightly-release` wait behind it" in readme


def test_the_agents_notes_reach_the_draft_of_this_runs_version_and_no_other_release(tmp_path):
    front, _ = load_resolved_workflow(RELEASE)
    (guard,) = front["safe-outputs"]["steps"]
    assert guard["shell"] == "bash" and "${{" not in guard["run"]
    assert guard["env"] == {
        "VERSION": "${{ needs.gate.outputs.version }}",
        "AGENT_OUTPUT": "${{ steps.setup-agent-output-env.outputs.GH_AW_AGENT_OUTPUT }}",
    }
    steps = load_compiled_lock(RELEASE)["jobs"]["safe_outputs"]["steps"]
    order = [step.get("id") or step.get("name") for step in steps]
    assert (
        order.index("setup-agent-output-env")
        < order.index(guard["name"])
        < order.index("process_safe_outputs")
    )
    compiled = steps[order.index(guard["name"])]
    assert "if" not in compiled and "continue-on-error" not in compiled

    def refused(items, version="v26.12.1"):
        output = tmp_path / "agent_output.json"
        output.write_text(json.dumps({"items": items}))
        given = {"PATH": os.environ["PATH"], "VERSION": version, "AGENT_OUTPUT": str(output)}
        ran = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", guard["run"]], env=given, capture_output=True, text=True
        )
        assert ran.returncode in (0, 1), ran.stderr
        return ran.returncode == 1 and ran.stdout

    notes = {"type": "update_release", "operation": "replace", "body": "The notes."}
    assert not refused([{**notes, "tag": "v26.12.1"}])
    assert not refused([{"type": "noop", "message": "Nothing to write."}])
    assert not refused([])
    said = refused([{**notes, "tag": "v26.12.0"}])
    assert "v26.12.0" in said and "v26.12.1" in said and said.startswith("::error::")
    assert refused([{**notes, "tag": "v26.12.1"}, {**notes, "tag": "v26.12.0"}])
    assert refused([{**notes, "type": "update-release", "tag": "v26.12.0"}])
    assert refused([notes])
    assert refused([{**notes, "tag": ""}])
    assert refused([{**notes, "tag": " v26.12.1"}])
    missing = {"PATH": os.environ["PATH"], "VERSION": "v26.12.1", "AGENT_OUTPUT": ""}
    assert subprocess.run(["bash", "-e", "-o", "pipefail", "-c", guard["run"]], env=missing).returncode == 0


def test_the_stack_upgrade_opens_a_draft_and_only_its_safe_output_makes_it_ready():
    script = release_script()
    ready = "mark-pull-request-as-ready-for-review"
    front, prompt = load_resolved_workflow(UPGRADE)
    mine, _ = read_workflow_source(UPGRADE)
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert mine["safe-outputs"][ready] == {
        "target": "${{ needs.gate.outputs.pr }}",
        "required-labels": [script.UPGRADE_LABEL],
    }
    assert "`mark_pull_request_as_ready_for_review`" in prompt
    assert "mcp-scripts" not in front and "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps(
        load_compiled_lock(UPGRADE)["jobs"]["agent"]
    )

    (config,) = {
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in load_compiled_lock(UPGRADE)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    }
    upgrade = json.loads(config)
    made_ready = upgrade["mark_pull_request_as_ready_for_review"]
    assert made_ready["target"] == "${{ needs.gate.outputs.pr }}"
    assert made_ready["required_labels"] == [script.UPGRADE_LABEL]
    assert upgrade["create_pull_request"]["draft"] is True
    ci = yaml.safe_load((LOCKS / script.CI_WORKFLOW).read_text())
    assert "ready_for_review" not in ci[True]["pull_request"]["types"]


def test_the_stack_upgrade_is_one_piece_of_work_and_what_its_skill_names_exists():
    prompt = " ".join(load_resolved_workflow(UPGRADE)[1].split())
    skill = (REPOSITORY / "harness/skills/upgrade-stack/SKILL.md").read_text()
    sections = {line.removeprefix("## ") for line in skill.splitlines() if line.startswith("## ")}
    assert {"Open", "Repair", "Finish", "Evidence", "Ready for Review"} <= sections
    for section in ("Open", "Repair", "Finish"):
        assert f"The skill's {section}" in prompt, section
    completeness_checks = {
        "tests/plugins/sglang/test_hook.py": "test_every_route_was_tested_on_the_installed_sglang",
        "tests/plugins/sglang/test_monokernels.py": "test_every_spec_was_tested_on_the_installed_sglang",
        "tests/plugins/vllm/test_hook.py": "test_every_route_was_tested_on_the_installed_vllm",
    }
    for path, name in completeness_checks.items():
        assert f"`{name}`" in skill and f"`{path}`" in skill
        assert f"def {name}(" in (REPOSITORY / path).read_text()


def test_the_upgrades_agent_writes_nothing_under_dot_github():
    (config,) = {
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in load_compiled_lock(UPGRADE)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    }
    handlers = json.loads(config)
    for handler in (handlers["create_pull_request"], handlers["push_to_pull_request_branch"]):
        assert handler["protected_files_policy"] == "blocked"
        assert handler["protect_top_level_dot_folders"] is True
        excludes = {"protected_dot_folder_excludes", "protected_files_path_exclude", "allowed_files"}
        assert not excludes & set(handler)
        assert not set(UPGRADE_UNPROTECTED) & set(handler["protected_files"])
        assert {"AGENTS.md", "CODEOWNERS"} <= set(handler["protected_files"])
    assert handlers["push_to_pull_request_branch"]["allow_merged_base_baseline"] is True

    jobs = load_compiled_lock(UPGRADE)["jobs"]
    refused = jobs["push_refused"]
    assert set(refused["needs"]) == {"agent", "detection", "safe_outputs"}
    written = read_workflow_source(UPGRADE)[0]["jobs"]["push_refused"]
    assert " ".join(written["if"].split()) == (
        "contains(needs.agent.outputs.output_types, 'push_to_pull_request_branch') && "
        "needs.safe_outputs.outputs.push_commit_sha == ''"
    )
    assert " ".join(written["if"].split()) in refused["if"]
    assert refused["permissions"] == {}
    (step,) = written["steps"]
    assert refused["steps"][-1]["name"] == step["name"]
    assert refused["steps"][-1]["run"].rstrip() == step["run"].rstrip()
    assert "uses" not in step and step["run"].rstrip().endswith("exit 1")
    assert "push_refused" in jobs["doctor"]["needs"]

    prompt = " ".join(load_resolved_workflow(UPGRADE)[1].split())
    assert "`update_branch`: true" in prompt
    assert "that changes one is refused whole" in prompt
    assert "- Change a file under `.github/`." in prompt and "but `.github/README.md`" not in prompt


def test_a_stack_upgrade_whose_agent_left_its_task_incomplete_fails_and_starts_the_doctor():
    jobs = load_compiled_lock(UPGRADE)["jobs"]
    incomplete = jobs["incomplete"]
    assert set(incomplete["needs"]) == {"agent", "detection"}
    written = read_workflow_source(UPGRADE)[0]["jobs"]["incomplete"]
    assert written["if"] == "contains(needs.agent.outputs.output_types, 'report_incomplete')"
    assert written["if"] in incomplete["if"]
    assert "output_types" in jobs["agent"]["outputs"]
    assert incomplete["permissions"] == {}
    (step,) = written["steps"]
    assert incomplete["steps"][-1]["name"] == step["name"]
    assert incomplete["steps"][-1]["run"].rstrip() == step["run"].rstrip()
    assert "uses" not in step and step["run"].rstrip().endswith("exit 1")
    assert "incomplete" in jobs["doctor"]["needs"]


def test_a_stack_upgrade_of_any_size_fits_its_pull_request():
    (config,) = {
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in load_compiled_lock(UPGRADE)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    }
    handlers = json.loads(config)
    opened, pushed = handlers["create_pull_request"], handlers["push_to_pull_request_branch"]
    assert opened["max_patch_files"] == 100000
    assert opened["max_patch_size"] == pushed["max_patch_size"] == 10240


def test_a_stack_upgrade_changes_none_of_cis_files_and_hands_what_ci_needs_to_main():
    skill = (REPOSITORY / "harness/skills/upgrade-stack/SKILL.md").read_text()
    boundary = skill.split("\n## Boundary\n")[1].split("\n## ")[0]
    assert "Do not change anything under `.github/`." in boundary
    assert "but `.github/README.md`" not in skill
    versions = skill.split("1. **Fix the versions.**")[1].split("\n2. **")[0]
    assert "The image table in `.github/README.md` is not this PR's to change" in " ".join(versions.split())
    procedure = skill.split("\n## Procedure\n")[1].split("\n## ")[0]
    assert "**Leave CI's files to `main`.**" in procedure
    open_pr = (REPOSITORY / "harness/skills/open-pr/SKILL.md").read_text()
    assert "It changes nothing under `.github/`." in " ".join(open_pr.split())
    readme = " ".join((SHEPHERD / "README.md").read_text().split())
    assert "a merge of `main` into its pull request's branch can carry CI's files" in readme
    assert "cannot change anything under `.github/`:" in readme


def test_the_fortnightly_prompts_name_the_phases_the_script_hands_their_agents():
    script = (SHEPHERD / "scripts/release.py").read_text()
    phases = {
        RELEASE: ({"off", "validate", "report", "draft"}, {"draft"}),
        UPGRADE: ({"off", "open", "update"}, {"open", "update"}),
    }
    given = set(re.findall(r'"phase": "(\w+)"', script))
    assert given == {phase for named, _ in phases.values() for phase in named}
    for name, (named, acted_on) in phases.items():
        prompt = load_resolved_workflow(name)[1]
        assert all(f"`{phase}`" in prompt for phase in acted_on), name
        agent_condition = load_compiled_lock(name)["jobs"]["agent"]["if"]
        assert not [phase for phase in named - acted_on if f"'{phase}'" in agent_condition], name


def test_the_release_and_upgrade_skills_name_nothing_of_the_workflows_that_call_them():
    callers_own = (
        "fortnightly-",
        "/tmp/gh-aw/",
        "safeoutputs",
        "safe output",
        "release-approval",
        "upgrade-phase",
        "release-phase",
        "phase.json",
        "status.json",
    )
    for skill in SKILLS.values():
        files = [
            path for path in sorted((REPOSITORY / "harness/skills" / skill).rglob("*")) if path.is_file()
        ]
        assert files, skill
        for path in files:
            text = path.read_text().lower()
            assert not [name for name in callers_own if name in text], path


def test_the_upgrades_prompt_holds_the_green_notification_the_script_finds():
    script = release_script()
    prompt = " ".join(load_resolved_workflow(UPGRADE)[1].split())
    line = script.UPGRADE_GREEN_LINE.format(head="<first 12 characters of the head commit>")
    assert f"`{line}`" in prompt
    for given in (
        "`announce_green`",
        "`draft`",
        "`reviewers`",
        "`mark_pull_request_as_ready_for_review`",
        "`add_comment`",
    ):
        assert given in prompt, given


def test_the_upgrades_agent_is_handed_its_pull_request_and_the_red_run_of_its_head():
    front, prompt = load_resolved_workflow(UPGRADE)
    agent = load_compiled_lock(UPGRADE)["jobs"]["agent"]
    assert agent["permissions"]["actions"] == "read"
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == "Hand the run's state over"]
    handed = handover_step["run"]
    assert 'gh pr view "$pr" --json body --jq .body > "$STATE_DIR/body.md"' in handed
    assert 'select(.green == false and .run.status == "completed") | .run.id' in handed
    assert 'gh run view "$run" --log-failed > "$STATE_DIR/failed-steps.log"' in handed
    assert 'gh run download "$run" --name "$artifact" --dir "$STATE_DIR/artifacts/$artifact"' in handed
    assert 'select(test("^(unittest-.+-logs|validation-(report|check)-.+)$"))' in handed
    ci = (LOCKS / release_script().CI_WORKFLOW).read_text()
    for artifact in ("unittest-${{ github.job }}-logs", "validation-report-${{", "validation-check-${{"):
        assert f"name: {artifact}" in ci, artifact
    for given in (
        "`/tmp/gh-aw/agent/upgrade-stack/`",
        "`phase.json`",
        "`status.json`",
        "`body.md`",
        "`failed-steps.log`",
        "`artifacts/`",
        "`superseded`",
        "`candidate`",
        "`green`",
        "`conflict`",
        "`behind`",
    ):
        assert given in prompt, given


def test_the_upgrades_agent_can_run_what_code_lint_runs_before_it_opens_or_pushes():
    front, prompt = load_resolved_workflow(UPGRADE)
    prompt = " ".join(prompt.split())
    agent = load_compiled_lock(UPGRADE)["jobs"]["agent"]
    lint_env = "/tmp/gh-aw/agent/lint-env"
    (install_step,) = [
        step for step in agent["steps"] if step.get("name") == "Install what code-lint checks with"
    ]
    assert install_step["env"] == {"LINT_ENV": lint_env, "PRE_COMMIT_HOME": f"{lint_env}/pre-commit"}
    code_lint = yaml.safe_load((LOCKS / release_script().CI_WORKFLOW).read_text())["jobs"]["code-lint"]
    lint_steps = {step["name"]: step for step in code_lint["steps"]}
    installs = lint_steps["Install pydantic, CPU torch and ruff"]["run"].splitlines()
    assert len(installs) == 2
    for install in installs:
        assert install.replace("python -m pip", '"$LINT_ENV/bin/python" -m pip') in install_step["run"]
    assert '"$LINT_ENV/bin/pre-commit" install-hooks' in install_step["run"]
    assert lint_steps["Run pre-commit"]["uses"].startswith("pre-commit/action@")
    assert lint_steps["Check exported files"]["run"] == "python -m aklr export check"
    assert "python -m aklr validate" in lint_steps["Audit gate"]["run"]
    assert "--validators audit" in lint_steps["Audit gate"]["run"]
    checks = (
        "pre-commit run --from-ref origin/main --to-ref HEAD",
        "python -m aklr export check",
        "python -m aklr validate --base origin/main --validators audit",
    )
    skill = (REPOSITORY / "harness/skills/upgrade-stack/SKILL.md").read_text()
    assert "\n## Checks Before a Push\n" in skill
    section = " ".join(skill.split("\n## Checks Before a Push\n")[1].split("\n## ")[0].split())
    for check in checks:
        assert f"`{check}" in section, check
    assert " ".join(skill.split()).count("(Checks Before a Push)") == 2
    assert f"`{lint_env}/bin`" in prompt and f"`PRE_COMMIT_HOME={lint_env}/pre-commit`" in prompt
    assert "the skill's Checks Before a Push" in prompt
    assert front["tools"]["timeout"] == 600
    (engine_step,) = [step for step in agent["steps"] if "BASH_MAX_TIMEOUT_MS" in step.get("env", {})]
    assert engine_step["env"]["BASH_MAX_TIMEOUT_MS"] == 600000
    assert engine_step["env"]["BASH_DEFAULT_TIMEOUT_MS"] == 600000


def test_the_releases_agent_is_handed_the_phase_and_the_green_runs_validation_reports():
    front, prompt = load_resolved_workflow(RELEASE)
    agent = load_compiled_lock(RELEASE)["jobs"]["agent"]
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == front["steps"][0]["name"]]
    handed = handover_step["run"]
    assert handover_step["env"]["RUN"] == "${{ needs.gate.outputs.ci_run }}"
    assert handover_step["env"]["COMMIT"] == "${{ needs.gate.outputs.commit }}"
    assert "PREVIOUS" not in handover_step["env"]
    assert 'printf \'%s\\n\' "$PHASE_JSON" > "$STATE_DIR/phase.json"' in handed
    assert 'select(test("^validation-(report|check)-.+$"))' in handed
    assert 'gh run download "$RUN" --name "$artifact" --dir "$STATE_DIR/artifacts/$artifact"' in handed
    assert 'gh run download "$GITHUB_RUN_ID" --name release-generated-notes --dir "$STATE_DIR"' in handed
    assert (
        'python3 -I harness/automations/shepherd/scripts/release.py perf --commit "$COMMIT" \\\n'
        '  --artifacts "$STATE_DIR/artifacts" > "$STATE_DIR/perf.json"'
    ) in handed
    assert "${{" not in handed and "--previous" not in handed and "perf-diff" not in handed
    ci = (LOCKS / release_script().CI_WORKFLOW).read_text()
    for artifact in ("validation-report-${{", "validation-check-${{"):
        assert f"name: {artifact}" in ci, artifact
    for given in (
        "`/tmp/gh-aw/agent/release/`",
        "`phase.json`",
        "`artifacts/`",
        "`generated-notes.md`",
        "`perf.json`",
        "`version`",
        "`commit`",
        "`previous`",
        "`run`",
        "`jobs`",
        "`models`",
        "`kernels`",
        "`validation`",
        "`totals`",
        "`areas`",
        "`contracts`",
        "`exact`",
    ):
        assert given in prompt, given
    assert "release.py build" in prompt and "`release.py perf`" in prompt
    for retired in ("perf-diff", "same_run", "image_changed", "enabled_tput_change", "`matched`"):
        assert retired not in prompt, retired


def test_the_notes_show_the_performance_measured_for_the_release_and_who_is_new():
    script = release_script()
    notes = (REPOSITORY / "harness/skills/release/references/release-notes.md").read_text()
    headings = re.findall(r"^\d+\. \*\*`(### [^`]+)`\*\*", notes, re.M)
    assert headings == [
        "### Highlights",
        "### Breaking changes and upgrading",
        "### Model performance",
        "### Kernels",
        "### Fixes",
        "### Known issues",
        "### Pull requests and thanks",
        "### New Contributors",
    ]
    template = notes.split("```markdown\n")[1].split("```")[0]
    assert [line for line in template.splitlines() if line.startswith("### ")] == headings
    assert template.index("### New Contributors") < template.index("**Full Changelog**")
    assert "@<login> made their first contribution in #<PR>" in template
    table = "| Model | Engine | Throughput | Interactivity | Total throughput (tok/s/GPU), off → on | Measured by |"
    assert table in template
    assert "| added |" in template and "| withdrawn |" in template
    flat = " ".join(notes.split())
    for field in ("models", "kernels", "validation", "totals", "areas", "contracts", "exact"):
        assert f"`{field}`" in flat, field
    assert "`release.py perf`" in flat and script.SITE_DATA_REF.split("/")[-1] in flat
    assert "<previous>..<commit>" in flat
    skill = " ".join((REPOSITORY / "harness/skills/release/SKILL.md").read_text().split())
    for named in ("`SHA256SUMS`", "source distribution", "`python -m build`", "release.py perf --commit"):
        assert named in skill, named
    for text in (notes, skill, flat, (SHEPHERD / "README.md").read_text()):
        for retired in ("perf-diff", "same_run", "image_changed", "against the previous release"):
            assert retired not in text, retired
    assert f"gh release create <version> <wheel> <sdist> {script.CHECKSUMS_FILE}" in skill
    assert "gh attestation verify" in skill
    readme = " ".join((SHEPHERD / "README.md").read_text().split())
    assert "`SHA256SUMS`" in readme and "gh attestation verify" in readme


def test_the_release_and_the_stack_upgrade_name_one_model_and_read_no_variable_for_it():
    for name in (RELEASE, UPGRADE):
        front, _ = load_resolved_workflow(name)
        assert front["model"] == MODEL, name
        lock = (LOCKS / f"{name}.lock.yml").read_text()
        assert "SHEPHERD_LLM_MODEL" not in lock, name
        assert set(re.findall(r"^\s+ANTHROPIC_MODEL: (.+)$", lock, re.M)) == {MODEL}, name


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run(
        [SHEPHERD / "scripts/compile_workflows.sh", "--check"], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr[-2000:]


def test_a_job_names_only_steps_and_jobs_it_has():
    for path in (
        LOCKS / NODE_FILE,
        *(
            LOCKS / f"{name}.lock.yml"
            for name in (FOREMAN, PLAYBOOK, DOCTOR, MAINTAIN, RELEASE, UPGRADE, BOOK)
        ),
    ):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            text = json.dumps(job)
            steps = {step["id"] for step in job.get("steps", []) if step.get("id")}
            needs = job.get("needs") or []
            needs = {needs} if isinstance(needs, str) else set(needs)
            where = f"{path.name}: {name}"
            assert set(re.findall(r"steps\.([A-Za-z0-9_-]+)\.", text)) <= steps, where
            assert set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.", text)) <= needs, where


def book_week_script():
    spec = importlib.util.spec_from_file_location("book_week", SHEPHERD / "scripts/book_week.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BOOK_DIR = "harness/skills/kernel-optimization-book"


def test_the_book_change_is_one_draft_pull_request_that_changes_the_book_alone():
    script = book_week_script()
    front, prompt = load_resolved_workflow(BOOK)
    mine, _ = read_workflow_source(BOOK)
    assert mine["imports"] == ["shared/shepherd.md"] and front["model"] == MODEL
    on = front[True]
    assert set(on) == {"schedule", "workflow_run", "workflow_dispatch", "bots", "stale-check"}
    assert [entry["cron"] for entry in on["schedule"]] == ["13 13 * * 0"]
    # a GPU check cancelled after its fallback wrote results still hands them on
    assert on["workflow_run"] == {
        "workflows": [VERIFY],
        "types": ["completed"],
        "branches": ["main"],
        "conclusion": [*WORKFLOW_RUN_CONCLUSIONS, "cancelled"],
    }
    assert list(on["workflow_dispatch"]["inputs"]) == ["since", "verify_run"]
    assert set(front["permissions"].values()) == {"read"}
    assert front["tools"]["github"] is False
    assert front["max-turns"] == 600 and 0 < front["max-ai-credits"] <= 5000
    assert front["timeout-minutes"] == 180 and front["jobs"]["agent"]["timeout-minutes"] == 200

    outputs = front["safe-outputs"]
    assert set(outputs) - BUILT_IN_OUTPUTS == {
        "create-pull-request",
        "push-to-pull-request-branch",
        "update-pull-request",
        "mark-pull-request-as-ready-for-review",
    }
    pull, push = outputs["create-pull-request"], outputs["push-to-pull-request-branch"]
    assert pull["labels"] == [script.LABEL] and pull["branch-prefix"] == script.BRANCH_PREFIX
    assert (pull["max"], pull["base-branch"], pull["draft"]) == (1, "main", True)
    allowed = pull["allowed-files"]
    assert allowed[:2] == [f"{BOOK_DIR}/SKILL.md", f"{BOOK_DIR}/profile.md"]
    assert allowed[-2:] == [
        "harness/scripts/kernel_book/cases/*.json",
        "harness/scripts/kernel_book/points.jsonl",
    ]
    topics = {path.name for path in (REPOSITORY / BOOK_DIR).iterdir() if path.is_dir()}
    assert {entry.split("/")[-2] for entry in allowed[2:-2]} == topics - {"maintenance", "analysis"}
    spec = importlib.util.spec_from_file_location("book_verify", SHEPHERD / "scripts/book_verify.py")
    verify_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify_script)
    assert list(verify_script.ALLOWED) == allowed  # the residue step refuses what the safe outputs would
    assert all(entry.endswith("/**") for entry in allowed[2:-2])
    target = "${{ needs.gate.outputs.pr }}"
    assert push["allowed-files"] == allowed and push["target"] == target
    assert push["required-labels"] == [script.LABEL] and push["fallback-as-pull-request"] is False
    for output in (pull, push):
        assert output["protected-files"] == {"policy": "blocked"} and "allow-workflows" not in output
        assert not {"reviewers", "assignees"} & set(output)
    assert pull["fallback-as-issue"] is False
    assert outputs["update-pull-request"] == {"target": target, "title": False, "body": True}
    assert outputs["mark-pull-request-as-ready-for-review"] == {
        "target": target,
        "required-labels": [script.LABEL],
    }

    jobs = load_compiled_lock(BOOK)["jobs"]
    assert set(jobs) == {
        "pre_activation", "activation", "gate", "agent", "detection", "residue", "safe_outputs", "push_refused",
        "incomplete", "doctor", "conclusion",
    }  # fmt: skip
    (config,) = {
        step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"]
        for step in jobs["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    }
    handlers = json.loads(config)
    assert set(handlers) - {"noop", "report_incomplete", "report_missing_data", "report_missing_tool"} == {
        "create_pull_request",
        "push_to_pull_request_branch",
        "update_pull_request",
        "mark_pull_request_as_ready_for_review",
        "create_report_incomplete_issue",
    }
    for name in ("create_pull_request", "push_to_pull_request_branch"):
        assert (
            handlers[name]["allowed_files"] == allowed
            and handlers[name]["protected_files_policy"] == "blocked"
        )
    for job_name, job in jobs.items():
        if job_name not in ("safe_outputs", "conclusion"):
            assert set((job.get("permissions") or {}).values()) <= {"read"}, job_name

    gate, agent, doctor, residue = (jobs[job_name] for job_name in ("gate", "agent", "doctor", "residue"))
    assert "needs" not in gate and gate["runs-on"] == "aklr-shepherd"
    assert set(gate["outputs"]) == {"decided", "phase", "since", "until", "branch", "pr", "round", "final"}
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert "${{" not in decide_step["run"]
    assert '"$BOOK_WEEK" phase "${given[@]}")' in decide_step["run"]
    assert 'gh run download "$VERIFY_RUN" -n book-verify-results' in decide_step["run"]
    assert '"$BOOK_WEEK" phase --results "$RUNNER_TEMP/results/results.json")' in decide_step["run"]
    # the update follows a workflow_run's GPU check, or one a person names on any ref
    relay = "${{ github.event.workflow_run.id || inputs.verify_run }}"
    assert decide_step["env"]["VERIFY_RUN"] == relay and "if [[ -n $VERIFY_RUN ]]; then" in decide_step["run"]
    for step in (*agent["steps"], *residue["steps"]):
        assert step.get("env", {}).get("VERIFY_RUN", relay) == relay, step.get("name")
    named = subprocess.run(
        ["bash", "-c", decide_step["run"]],
        env={**os.environ, "VERIFY_RUN": "1; true"},
        capture_output=True,
        text=True,
    )
    assert named.returncode == 1 and "verify_run is a run's number" in named.stdout
    assert "needs.gate.outputs.phase == 'open' || needs.gate.outputs.phase == 'update'" in agent["if"]
    assert set(jobs["safe_outputs"]["needs"]) >= {"gate", "residue"}
    assert set(doctor["needs"]) == set(jobs) - {"doctor", "conclusion", "pre_activation"}
    assert "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps(agent)
    residue_run = "\n".join(step.get("run", "") for step in residue["steps"])
    assert '"$VERIFY" residue --manifest "$RUNNER_TEMP/results/manifest.json"' in residue_run
    assert 'base=$(git merge-base "$before" origin/main)' in residue_run and "|| true" not in residue_run
    assert '"$VERIFY" forbidden --base "$base"' in residue_run
    assert '"$VERIFY" outside --base "$before"' in residue_run
    assert '"$VERIFY" uncovered --base "$base"' in residue_run
    # in the opening phase a measured number a page gains is one of the run's claims, or no pull request opens
    assert '"$VERIFY" unclaimed --manifest "$RUNNER_TEMP/claims/manifest.json" --base "$base"' in residue_run
    (claims,) = [step for step in residue["steps"] if step.get("name") == "Take the opening run's claims"]
    assert claims["with"]["name"] == "book-verify" and claims["if"] == "needs.gate.outputs.phase == 'open'"
    (phase_step,) = [
        step for step in residue["steps"] if step.get("name") == "Write only what this phase writes"
    ]
    assert phase_step["env"]["TYPES"] == "${{ needs.agent.outputs.output_types }}"
    for phase, types, refused in (
        ("update", "push_to_pull_request_branch,create_pull_request", True),
        ("update", "push_to_pull_request_branch,update_pull_request", False),
        ("open", "create_pull_request", False),
        ("open", "create_pull_request,mark_pull_request_as_ready_for_review", True),
        # an agent that reported its task incomplete writes nothing, in either phase: the incomplete job fails the
        # run, and safe_outputs, which needs this job, publishes nothing
        ("open", "create_pull_request,report_incomplete", True),
        ("update", "report_incomplete,push_to_pull_request_branch", True),
        ("update", "update_pull_request,report_incomplete", True),
        ("open", "report_incomplete", False),
    ):
        done = subprocess.run(
            ["bash", "-c", phase_step["run"]],
            env={**os.environ, "PHASE": phase, "TYPES": types},
            capture_output=True,
        )
        assert (done.returncode != 0) is refused, (phase, types)
    refused = jobs["push_refused"]
    assert set(refused["needs"]) == {"agent", "detection", "safe_outputs"} and refused["permissions"] == {}
    assert "needs.safe_outputs.outputs.push_commit_sha == ''" in refused["if"]
    (checkout,) = [step for step in residue["steps"] if "actions/checkout" in step.get("uses", "")]
    assert (
        checkout["with"]["ref"]
        == "${{ needs.gate.outputs.phase == 'update' && needs.gate.outputs.branch || github.sha }}"
    )
    assert residue["runs-on"] == "ubuntu-latest" and set(residue["needs"]) == {"gate", "agent", "detection"}

    (handover,) = [step for step in agent["steps"] if step.get("name") == "Hand the week over"]
    assert handover["env"]["PHASE_JSON"] == "${{ needs.gate.outputs.decided }}"
    assert handover["env"]["STATE_DIR"] == "/tmp/gh-aw/agent/book-weekly"
    assert '"$TOOLS/book_weekly.py" prs --since "$since" --until "$until"' in handover["run"]
    assert "--under aklr/plugins/ --out" in handover["run"] and "gh --version" in handover["run"]
    # the drifted case pages are the refresh's work, and what main stores for each is handed with them
    assert '"$KERNEL_BOOK/book_case_kernels.py" > "$STATE_DIR/drift.txt" || [[ $? == 1 ]]' in handover["run"]
    assert '"$TOOLS/book_weekly.py" drift "$STATE_DIR/drift.txt"' in handover["run"]
    # the last opening run's decisions: a page it found nothing to refresh on, the same drift, is taken last
    assert (
        "artifacts?name=book-weekly-decisions" in handover["run"]
        and '.workflow_run.head_branch == "main"' in handover["run"]
    )
    assert '--reviewed "$STATE_DIR/earlier"' in handover["run"]
    assert '--stored "$page" > "$stored" || [[ -s $stored ]]' in handover["run"]
    assert '"$TOOLS/book_weekly.py" digest "$STATE_DIR" --since "$since" --until "$until"' in handover["run"]
    assert (REPOSITORY / handover["env"]["KERNEL_BOOK"] / "book_case_kernels.py").is_file()
    assert (REPOSITORY / handover["env"]["KERNEL_BOOK"] / "cases").is_dir() and (
        REPOSITORY / "stack.json"
    ).is_file()
    assert '"$TOOLS/book_budget.py" > "$STATE_DIR/budget.txt"' in handover["run"]
    assert 'gh run download "$VERIFY_RUN" -n book-verify-results -D "$STATE_DIR/results"' in handover["run"]
    assert "|| true" not in handover["run"]
    for name in ("book_weekly.py", "book_budget.py", "book_redirect.py", "book_lint.py", "book_index.py"):
        assert (REPOSITORY / BOOK_DIR / "maintenance" / name).exists(), name
    (upload,) = [step for step in agent["steps"] if step.get("name") == "Upload the claims"]
    assert upload["with"]["name"] == "book-verify" and upload["if"] == "steps.claims.outputs.upload == 'true'"

    prompt = " ".join(prompt.split())
    assert "${{ needs.gate.outputs.since }}" in prompt and "${{ needs.gate.outputs.branch }}" in prompt
    assert "book_budget.py --check <base> --corrections" in prompt and "--check origin/main" not in prompt
    assert "--weekly" not in prompt and "book_weekly.py decisions /tmp/gh-aw/agent/book-weekly" in prompt
    assert "--base origin/main" not in prompt
    assert "`<base>` is `git merge-base HEAD origin/main`, the `main` your branch started from" in prompt
    # the candidates are the work, and the budget only bounds it: the book does not grow, and need not shrink
    assert "The budget bounds the change; it is not the change." in prompt
    for gone in ("Subtract first", "smaller than it found it", "a little is enough", "a few pages a week"):
        assert gone not in prompt, gone
    assert "Refresh drifted numbers, five pages a run" in prompt
    assert "until five are refreshed or none is left" in prompt
    # the opening run's claims are its output, and what the script cannot see is said
    assert "In `open` the claims are this run's output, not an option" in prompt
    assert "It reads numbers alone: a speed order or a correct or wrong result with no number" in prompt
    assert (
        "book_verify.py unclaimed --manifest /tmp/gh-aw/agent/book-weekly/verify/manifest.json --base <base>"
        in prompt
    )
    assert "At most one candidate in five is deferred, and each deferral gives its own reason" in prompt
    assert "Call `report_incomplete` saying what is wrong, and change nothing." in prompt
    # a phase's own files, `corrections.tsv` optional, and the report's summary line, which another line follows
    assert "a file the table above names is missing" not in prompt and "summary line at its end" not in prompt
    assert "`corrections.tsv` only when the opening run wrote one" in prompt
    assert (
        "in `update` `phase.json`, `results/manifest.json`, `results/results.json`, `body.md` and `budget.txt`"
        in prompt
    )
    assert "`drift.txt` has no summary line (`<n> case pages listed, ...`, another line follows it)" in prompt
    assert "Run the book's tools with `/tmp/gh-aw/agent/lint-env/bin/python`" in prompt
    assert "one page and 2%" not in prompt and "target size" not in prompt
    assert "`maintenance/`, `CONTRIBUTING.md` and the scripts are not this run's to change" in prompt
    assert "it belongs under `## Unverified records`" not in prompt
    assert (
        "book_verify.py check --manifest /tmp/gh-aw/agent/book-weekly/verify/manifest.json --base <base>"
        in prompt
    )
    assert (
        "| `NOT_RUN` | Take the change and its copies back to `old`; when the two GPUs ran and only disagreed"
        in prompt
    )
    assert "the check could not tell the old text from the new" in prompt and "`old_expect`" in prompt
    assert (
        "(a validate claim's `ruler`, a script's from the script; never a command or a tool's name)" in prompt
    )
    assert "with none, write no manifest and skip `book_verify.py check`" in prompt
    assert "- Merge or approve; make the pull request ready for review except as The update says." in prompt
    assert "- Commit a test, or name one in a page." in prompt
    assert "- Name a defect of a kernel serving today, in a page or in the body." in prompt
    assert "Defects of kernels serving today" not in prompt and "serving kernels' defects" not in prompt
    assert "book_redirect.py --table /tmp/gh-aw/agent/book-weekly/redirects.tsv" in prompt
    assert "Write `check:`, a test case's or a script's path, or a run into an evidence line" in prompt
    assert (
        "- Write a kernel definition's file name, its hash or a delivered kernel's content hash anywhere."
        in prompt
    )
    assert "A page names a kernel by what it computes" in prompt and "withdrawn, not carried" not in prompt
    for lesson in (
        "A page removed with what only it carried.",
        "A reason nobody counted.",
        "A number its evidence line does not record.",
        "Other people's failures in the body.",
    ):
        assert lesson in prompt
    assert "A move under 8%, twice the 4% a check allows at each end, is one two GPUs cannot tell" in prompt
    assert "the new run is an evidence line of its own" in prompt
    assert "what `main` keeps for the kernel now, since the GPUs time `main` as it is" in prompt
    assert "An evidence line is kept with its values or removed whole" in prompt
    assert "a claim's `ties` lists those of 1.0 and 1.05 alone. Write what the results hold" in prompt
    assert "search the book for every page, index row, title and front matter field that says it" in prompt


def test_the_gpu_check_runs_the_claims_on_cis_gpu_nodes_and_hands_only_results_on():
    workflow = yaml.safe_load((LOCKS / f"{VERIFY}.yaml").read_text())
    assert workflow["name"] == VERIFY and workflow["permissions"] == {"contents": "read"}
    assert workflow[True] == {
        "workflow_run": {"workflows": [BOOK], "types": ["completed"], "branches": ["main"]},
        # a person hands on a run of another ref, which workflow_run does not follow
        "workflow_dispatch": {
            "inputs": {
                "claims_run": {
                    "description": "A run of weekly-book-update whose claims (the artifact book-verify) to run on "
                    "the GPUs; none with probe",
                    "required": False,
                    "type": "string",
                },
                "probe": {
                    "description": "Run no claim, print what the runner's SaFE key sees of the development "
                    "workspaces and the CI one",
                    "required": False,
                    "type": "boolean",
                    "default": False,
                },
            }
        },
    }
    plan, gpu, report, probe = (workflow["jobs"][name] for name in ("plan", "gpu", "report", "probe"))
    assert plan["if"] == (
        "github.event.workflow_run.conclusion == 'success' || "
        "(github.event_name == 'workflow_dispatch' && !inputs.probe)"
    )
    # a dispatch that names no run to verify and is no probe stops at the first step, not as a run of nothing
    refuse = plan["steps"][0]
    assert refuse["if"] == "github.event_name == 'workflow_dispatch' && inputs.claims_run == ''"
    assert "claims_run names the run" in refuse["run"]
    # the probe reads, on a runner that reaches SaFE, and nothing else: no GPU job's steps, no pod
    assert probe["if"] == "github.event_name == 'workflow_dispatch' && inputs.probe"
    assert probe["runs-on"] == "aklr-safe" and "needs" not in probe
    assert [step.get("run") for step in probe["steps"] if "run" in step] == [
        "python3 .github/scripts/safe_gpu_job.py probe"
    ]
    # every download of the claims takes the run that ended, or the one a person names
    text = (LOCKS / f"{VERIFY}.yaml").read_text()
    assert text.count("run-id: ${{ github.event.workflow_run.id || inputs.claims_run }}") == 3
    assert "run-id: ${{ github.event.workflow_run.id }}" not in text
    assert gpu["runs-on"] == "aklr-safe" and gpu["needs"] == "plan"
    assert gpu["env"]["AKLR_GPU_PRIORITY"] == "medium"
    assert (
        gpu["env"]["TIMEOUT_MINUTES"] >= 120
        and gpu["env"]["SAFE_TIMEOUT_MINUTES"] > gpu["env"]["TIMEOUT_MINUTES"]
    )
    (run,) = [step for step in gpu["steps"] if step.get("shell") == "bash .github/scripts/gpu_job.sh {0}"]
    assert run["env"]["PASS_ENV"] == "GITHUB_JOB AKLR_BASELINE_AITER VERIFY BOOK_HEAD BOOK_CLAIMS SAFE_GPUS"
    # SaFE is asked for the pairs the claims run on, not the node: an even number, and the same GPUs the run is told
    assert gpu["env"]["SAFE_GPUS"] in (2, 4, 6, 8)
    # the pair goes to a development workspace that has it free now: the job looks, never queues there for long, and
    # the pod lives under the 3 hours a development workspace allows
    assert workflow["env"]["SAFE_WORKSPACES"] == "crusoe-hyperloom-dev,crusoe-primus-turbo-dev"
    assert 0 <= gpu["env"]["SAFE_FREE_WAIT_MINUTES"] <= 15 and 0 < gpu["env"]["SAFE_PENDING_MINUTES"] <= 10
    assert gpu["env"]["SAFE_TIMEOUT_MINUTES"] <= 180 and gpu["timeout-minutes"] <= 240
    mark = next(step for step in gpu["steps"] if step.get("name", "").startswith("Mark the results"))
    assert 'head -n 1 "$RUNNER_TEMP/gpu-reports/NOT_RUN"' in mark["run"] and '--arg why "$why"' in mark["run"]
    pack = next(
        step for step in gpu["steps"] if step.get("name", "").startswith("Pack the pull request's head")
    )
    assert pack["env"]["HEAD_SHA"] == "${{ needs.plan.outputs.head }}" and '>> "$GITHUB_ENV"' in pack["run"]
    assert 'python3 "$VERIFY" check --manifest .book-verify/manifest.json' in run["run"]
    assert "left=$(( TIMEOUT_MINUTES - SECONDS / 60 - 10 ))" in run["run"]
    assert (
        '--out "$REPORTS/book-verify" --gpus "0-$((SAFE_GPUS - 1))" --minutes "$left" --run-minutes 30'
        in run["run"]
    )
    assert "secrets." not in (LOCKS / f"{VERIFY}.yaml").read_text()
    fallback = workflow["jobs"]["fallback"]
    assert fallback["needs"] == ["plan", "gpu"] and "needs.gpu.result != 'success'" in fallback["if"]
    fallback_run = "\n".join(step.get("run", "") for step in fallback["steps"])
    assert "the GPU job ended $GPU_RESULT before it wrote results" in fallback_run
    assert report["needs"] == ["plan", "gpu", "fallback"]
    uploads = [
        step
        for job in (plan, gpu, fallback)
        for step in job["steps"]
        if "upload-artifact" in step.get("uses", "")
    ]
    assert {step["with"]["name"] for step in uploads} == {"book-verify-results"}
    assert report["permissions"] == {"actions": "read", "pull-requests": "write"}
    plan_run = next(step for step in plan["steps"] if step.get("id") == "plan")["run"]
    assert "MAX_ROUNDS" in plan_run and workflow["env"]["MAX_ROUNDS"] == str(book_week_script().MAX_ROUNDS)


def test_the_opening_runs_corrections_table_reaches_the_update_through_every_path():
    front = read_workflow_source(BOOK)[0]
    handed = next(step for step in front["post-steps"] if step.get("id") == "claims")["run"]
    assert '[[ ! -f $STATE_DIR/corrections.tsv ]] || cp "$STATE_DIR/corrections.tsv" "$verify/"' in handed
    taken = front["steps"][0]["run"]
    assert 'mv "$STATE_DIR/results/corrections.tsv" "$STATE_DIR/"' in taken
    jobs = yaml.safe_load((LOCKS / f"{VERIFY}.yaml").read_text())["jobs"]
    for job in ("plan", "gpu", "fallback"):
        runs = "\n".join(step.get("run", "") for step in jobs[job]["steps"])
        assert "corrections.tsv" in runs, job


def test_on_a_safe_node_the_gpu_check_takes_the_pull_requests_head_and_its_claims(tmp_path):
    """A SaFE pod checks out the run's commit, main's, with no claims: the step body takes the head and the claims
    BOOK_HEAD and BOOK_CLAIMS hand it, and leaves a workspace that has both as it is."""
    gpu = yaml.safe_load((LOCKS / f"{VERIFY}.yaml").read_text())["jobs"]["gpu"]
    (run,) = [step for step in gpu["steps"] if step.get("shell") == "bash .github/scripts/gpu_job.sh {0}"]
    body = run["run"]
    start = body.index('if [[ $(git rev-parse HEAD) != "$BOOK_HEAD" ]]')
    preamble = body[start : body.index("echo '::group::Install")]

    def git(*args, cwd):
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()

    origin = tmp_path / "origin"
    origin.mkdir()
    git("init", "-q", cwd=origin)
    (origin / "page.md").write_text("main\n")
    git("add", ".", cwd=origin)
    git("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-m", "main", cwd=origin)
    main = git("rev-parse", "HEAD", cwd=origin)
    (origin / "page.md").write_text("the book pull request\n")
    git("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-am", "head", cwd=origin)
    head = git("rev-parse", "HEAD", cwd=origin)
    claims = tmp_path / "claims"
    claims.mkdir()
    (claims / "manifest.json").write_text('{"claims": []}')
    packed = subprocess.run(["tar", "-czC", str(claims), "."], check=True, capture_output=True).stdout
    env = {
        **os.environ,
        "AKLR_REPO": str(origin),
        "BOOK_HEAD": head,
        "BOOK_CLAIMS": base64.b64encode(packed).decode(),
    }
    pod = tmp_path / "pod"  # as safe_gpu_job.py leaves it: main's commit, fetched alone
    pod.mkdir()
    git("init", "-q", cwd=pod)
    git("fetch", "-q", str(origin), main, cwd=pod)
    git("checkout", "-q", "--detach", main, cwd=pod)
    subprocess.run(["bash", "-euo", "pipefail", "-c", preamble], cwd=pod, env=env, check=True)
    assert git("rev-parse", "HEAD", cwd=pod) == head and (pod / ".book-verify/manifest.json").is_file()
    # a runner's own GPUs: the workspace is the head, with its claims, and needs no repository
    (pod / ".book-verify/manifest.json").write_text('{"claims": [1]}')
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", preamble], cwd=pod, env={**env, "AKLR_REPO": ""}, check=True
    )
    assert (pod / ".book-verify/manifest.json").read_text() == '{"claims": [1]}'


@pytest.mark.parametrize(
    ("case", "types", "decided", "tampered", "fails"),
    [
        ("every candidate decided and a pull request opened", "create_pull_request", 2, False, False),
        ("a candidate left with no decision", "create_pull_request", 1, False, True),
        ("decisions that change the book and no pull request", "noop", 2, False, True),
        ("decisions that leave the book as it is, and no pull request", "noop", -1, False, False),
        ("the list handed over changed under the agent", "create_pull_request", 2, True, True),
        (
            "an agent that reported its task incomplete: the incomplete job fails the run",
            "report_incomplete",
            0,
            False,
            False,
        ),
    ],
)
def test_an_opening_run_opens_no_pull_request_before_every_candidate_is_decided(
    tmp_path, case, types, decided, tampered, fails
):
    front = read_workflow_source(BOOK)[0]
    (handover,) = [step for step in front["steps"] if step.get("name") == "Hand the week over"]
    (check,) = [
        step
        for step in front["post-steps"]
        if step.get("name") == "Check that every candidate has a decision"
    ]
    assert handover["id"] == "week" and check["env"]["HANDED"] == "${{ steps.week.outputs.handed }}"
    assert check["if"] == "needs.gate.outputs.phase == 'open'" and check["shell"] == "bash"
    # the agent job's own record of what the agent wrote, ingested before the post-steps run
    assert check["env"]["TYPES"] == "${{ steps.collect_output.outputs.output_types }}"
    steps = load_compiled_lock(BOOK)["jobs"]["agent"]["steps"]
    names = [step.get("id") or step.get("name") for step in steps]
    assert names.index("collect_output") < names.index("Check that every candidate has a decision")
    assert names.index("Check that every candidate has a decision") < names.index("claims")
    (kept,) = [step for step in front["post-steps"] if step.get("name") == "Keep the decisions"]
    assert kept["if"].startswith("always()") and "decisions.tsv" in kept["with"]["path"]
    assert "verify/manifest.json" in kept["with"]["path"]
    assert '--manifest "$STATE_DIR/verify/manifest.json" --cases "$KERNEL_BOOK/cases"' in check["run"]

    # the tool the check runs is the run's commit's: a checkout of it, beside a state folder the agent wrote
    tools = check["env"]["TOOLS"]
    repo = tmp_path / "repo"
    (repo / tools).mkdir(parents=True)
    for name in ("book_weekly.py", "book_gaps.py"):
        shutil.copy(REPOSITORY / tools / name, repo / tools / name)
    git = ["git", "-C", str(repo), "-c", "user.name=a", "-c", "user.email=a@b"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "tools"], check=True)
    state = tmp_path / "state"
    state.mkdir()
    (state / "todo.tsv").write_text(
        "id\tpr\tkind\tstate\tsummary\na1\t5\tfix-commit\t-\tfix: x\nb2\t6\treview-thread\taccepted\ty\n"
    )
    (state / "drift.tsv").write_text("id\tpage\tstack\tlines\tpairs\tfolders\tchanged\n")
    handed = subprocess.run(
        f"cat {state}/todo.tsv {state}/drift.tsv | sha256sum | cut -d ' ' -f 1",
        shell=True,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    lines = [
        ("a1", "changed", "gemm/fold.md", "the wait is bounded"),
        ("b2", "not-kernel-knowledge", "-", "a CI nit"),
    ]
    if decided < 0:  # both decided, neither changes the book
        lines, decided = [("a1", "already-in-book", "gemm/fold.md", "its third paragraph"), lines[1]], 2
    (state / "decisions.tsv").write_text("".join("\t".join(line) + "\n" for line in lines[:decided]))
    if tampered:
        (state / "todo.tsv").write_text("id\tpr\tkind\tstate\tsummary\na1\t5\tfix-commit\t-\tfix: x\n")
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    env = {
        **os.environ,
        **check["env"],
        "STATE_DIR": str(state),
        "HANDED": handed,
        "TYPES": types,
        "GITHUB_SHA": head,
        "RUNNER_TEMP": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", check["run"]], cwd=repo, env=env, capture_output=True, text=True
    )
    assert (done.returncode != 0) is fails, (case, done.stdout, done.stderr)


@pytest.mark.parametrize(
    ("case", "listed", "downloaded", "taken"),
    [
        ("the newest of main's opening runs, a branch's and an expired one passed over", 0, 0, "42"),
        ("no record of main's yet", None, 0, ""),
        ("the list cannot be read: a warning, no record", 1, 0, ""),
        ("the record cannot be downloaded: a warning, no record", 0, 1, ""),
    ],
)
def test_the_last_opening_runs_decisions_on_main_are_an_optional_record(
    tmp_path, case, listed, downloaded, taken
):
    front = read_workflow_source(BOOK)[0]
    (handover,) = [step for step in front["steps"] if step.get("name") == "Hand the week over"]
    run = handover["run"]
    start = run.index("# the drifted pages the last opening run on main")
    snippet = run[start : run.index('python3 "$TOOLS/book_weekly.py" drift', start)]
    artifacts = [
        {
            "expired": False,
            "workflow_run": {"id": 7, "head_branch": "kyle/acceptance"},
        },  # a dispatch on a branch
        {"expired": True, "workflow_run": {"id": 6, "head_branch": "main"}},
        {"expired": False, "workflow_run": {"id": 42, "head_branch": "main"}},
        {"expired": False, "workflow_run": {"id": 41, "head_branch": "main"}},
    ]
    if listed is None:
        artifacts = artifacts[:2]
    (tmp_path / "artifacts.json").write_text(json.dumps({"artifacts": artifacts}))
    fake = tmp_path / "bin"
    fake.mkdir()
    # gh's own --jq, run by jq; a download that writes the record or fails
    (fake / "gh").write_text(
        "#!/bin/bash\n"
        'if [[ $1 == api ]]; then (( LISTED == 0 )) || exit 1; jq -r "$4" "$ARTIFACTS"; exit; fi\n'
        '(( DOWNLOADED == 0 )) || exit 1; echo "$3" > "$TAKEN"; mkdir -p "$7"; touch "$7/decisions.tsv"\n'
    )
    (fake / "gh").chmod(0o755)
    state = tmp_path / "state"
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ['PATH']}",
        "GH_REPO": "o/r",
        "STATE_DIR": str(state),
        "ARTIFACTS": str(tmp_path / "artifacts.json"),
        "LISTED": str(listed or 0),
        "DOWNLOADED": str(downloaded),
        "TAKEN": str(tmp_path / "taken"),
    }
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", snippet], env=env, capture_output=True, text=True)
    assert done.returncode == 0, (case, done.stderr)
    if taken:
        assert (tmp_path / "taken").read_text().strip() == taken and (
            state / "earlier/decisions.tsv"
        ).is_file()
    else:
        assert not (state / "earlier").exists(), case
    assert ("::warning::" in done.stdout) is bool(listed or downloaded), case


@pytest.mark.parametrize(
    ("types", "finished"),
    [
        ("noop", True),
        ("", True),
        ("create_pull_request", False),
        ("report_incomplete", False),
        ("noop,report_incomplete", False),
    ],
)
def test_an_opening_run_that_decided_every_candidate_and_changed_nothing_finishes_its_window(
    tmp_path, types, finished
):
    front = read_workflow_source(BOOK)[0]
    steps = {step["name"]: step for step in front["post-steps"]}
    names = list(steps)
    step, upload = steps["Finish the window that changed nothing"], steps["Keep the finished window"]
    # after the decisions' check, which it needs to have passed: no status function in its condition
    assert names.index("Check that every candidate has a decision") < names.index(step["name"])
    assert step["if"] == "needs.gate.outputs.phase == 'open'" and step["id"] == "finished"
    # the window is the gate's, not a file the agent could write
    assert step["env"]["PHASE_JSON"] == "${{ needs.gate.outputs.decided }}"
    assert step["env"]["TYPES"] == "${{ steps.collect_output.outputs.output_types }}"
    assert upload["if"] == "steps.finished.outputs.window != ''"
    assert upload["with"]["name"] == book_week_script().FINISHED and upload["with"]["retention-days"] == 90
    assert upload["with"]["path"] == "${{ steps.finished.outputs.window }}"
    lock = [step.get("name") for step in load_compiled_lock(BOOK)["jobs"]["agent"]["steps"]]
    assert lock.index("Check that every candidate has a decision") < lock.index(step["name"])
    assert lock.index(step["name"]) < lock.index(upload["name"])

    output = tmp_path / "output"
    decided = {
        "phase": "open",
        "since": "2027-01-10",
        "until": "2027-01-16",
        "branch": "book-weekly/x",
        "round": 1,
    }
    env = {
        **os.environ,
        "PHASE_JSON": json.dumps(decided),
        "TYPES": types,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
    }
    subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, check=True)
    written = output.read_text() if output.exists() else ""
    if finished:
        (path,) = re.findall(r"^window=(.+)$", written, re.MULTILINE)
        assert json.loads(Path(path).read_text()) == {"since": "2027-01-10", "until": "2027-01-16"}
    else:
        assert written == ""


def test_a_book_change_whose_agent_left_its_task_incomplete_fails_and_starts_the_doctor():
    jobs = load_compiled_lock(BOOK)["jobs"]
    written = read_workflow_source(BOOK)[0]["jobs"]["incomplete"]
    assert written == read_workflow_source(UPGRADE)[0]["jobs"]["incomplete"]
    assert written["if"] in jobs["incomplete"]["if"] and "incomplete" in jobs["doctor"]["needs"]


STATUS_FUNCTIONS = re.compile(r"\b(?:always|success|failure|cancelled)\(\)")


def job_runs(job, results, outputs):
    """Whether GitHub Actions starts `job` given its needs' results and outputs: an `if` with no status function
    holds only when every need succeeded."""
    needs = job.get("needs") or []
    needs = [needs] if isinstance(needs, str) else needs
    expression = str(job.get("if") or "").strip().removeprefix("${{").removesuffix("}}")
    if not STATUS_FUNCTIONS.search(expression) and any(results[name] != "success" for name in needs):
        return False
    if not expression:
        return True
    python = re.sub(r"needs\.\*\.result", "ALL", expression)
    python = re.sub(r"needs\.(\w+)\.result", r"R('\1')", python)
    python = re.sub(r"needs\.(\w+)\.outputs\.(\w+)", r"O('\1', '\2')", python)
    python = python.replace("!cancelled()", "True").replace("always()", "True")
    python = python.replace("&&", " and ").replace("||", " or ")
    scope = {
        "R": lambda name: results[name],
        "O": lambda name, key: outputs.get(name, {}).get(key, ""),
        "ALL": [results[name] for name in needs],
        "contains": lambda haystack, needle: needle in haystack,
        "True": True,
    }
    return bool(eval(python, {"__builtins__": {}}, scope))  # noqa: S307 - the lock's own expressions


@pytest.mark.parametrize(
    ("case", "agent", "residue", "types", "writes", "doctor"),
    [
        ("a whole opening run", "success", "success", "create_pull_request", True, False),
        (
            "an opening run cut off by max-turns or max-ai-credits",
            "failure",
            None,
            "create_pull_request",
            False,
            True,
        ),
        ("an update cut off after its push", "failure", None, "push_to_pull_request_branch", False, True),
        ("a run whose residue step refuses it", "success", "failure", "create_pull_request", False, True),
    ],
)
def test_a_run_cut_off_or_refused_writes_nothing_and_starts_the_doctor(
    case, agent, residue, types, writes, doctor
):
    jobs = yaml.safe_load((LOCKS / f"{BOOK}.lock.yml").read_text())["jobs"]
    results = {"pre_activation": "success", "activation": "success", "gate": "success", "agent": agent}
    outputs = {
        "gate": {"phase": "open"},
        "agent": {"output_types": types},
        "detection": {"detection_success": "true"},
    }
    for name in ("detection", "residue", "safe_outputs", "push_refused", "incomplete", "doctor"):
        if not job_runs(jobs[name], results, outputs):
            results[name] = "skipped"
        elif name == "residue" and residue:
            results[name] = residue
        elif name == "push_refused":
            results[name] = "failure"  # it fails whenever it runs
        else:
            results[name] = "success"
    assert (results["safe_outputs"] == "success") is writes, case
    assert (results["doctor"] != "skipped") is doctor, case
    hand_over = next(
        step for step in jobs["agent"]["steps"] if step.get("name") == "Hand the claims to the GPU check"
    )
    assert "always()" not in str(hand_over.get("if", "")), "a cut-off run hands no claims to the GPU check"
