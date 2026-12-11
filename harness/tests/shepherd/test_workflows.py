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
AGENT, DOCTOR = "shepherd", "diagnose-stops"
RELEASE, UPGRADE = "fortnightly-release", "fortnightly-stack-upgrade"
REQUESTS = [path for path in SOURCES if path.stem in (AGENT, DOCTOR)]
SKILLS = {RELEASE: "release", UPGRADE: "upgrade-stack"}
MODEL = "Claude-Opus-5.5"
PLAYBOOKS = SHEPHERD / "playbooks"
PLAYBOOK = "optimize-and-deliver-kernels"
ROUTE = f"harness/automations/shepherd/playbooks/{PLAYBOOK}.md"
APP = "aklr-shepherd[bot]"
CAMPAIGN = "shepherd-campaign"
RESULTS = "Fetch what the campaigns returned"
BASE, STYLE = "shared/agent-base.md", "shared/output-style.md"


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
        fronted = text.startswith("---\n")
        shared, _, body = text.removeprefix("---\n").partition("\n---") if fronted else ("", "", text)
        shared = yaml.safe_load(shared) or {}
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


def resources():
    """The pod a GPU job runs in, which the scripts and the runner autoscaler read."""
    return {"runner": json.loads((SHEPHERD / "gpu-runner.json").read_text())}


def limits(name=PLAYBOOK):
    """A playbook's own limits: the json block of its section "Task configuration"."""
    section = page(name).split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    return json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])["limits"]


def page(name=PLAYBOOK):
    """A playbook's page, which the shepherd's agent reads when a request is routed to it."""
    return (PLAYBOOKS / f"{name}.md").read_text()


def source(name):
    front, prompt = (SHEPHERD / f"workflows/{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
    front = yaml.safe_load(front)
    for path in front.get("imports", []):
        text = (SHEPHERD / "workflows" / path).read_text()
        shared = text.removeprefix("---\n").split("\n---", 1)[0] if text.startswith("---\n") else ""
        for key, value in (yaml.safe_load(shared) or {}).items():
            front[key] = (
                {**value, **front[key]} if isinstance(front.get(key), dict) else front.get(key, value)
            )
    return front, prompt


def compiled(name):
    return yaml.safe_load((LOCKS / f"{name}.lock.yml").read_text())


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
            fronted = shared.startswith("---\n")
            shared = yaml.safe_load(shared.removeprefix("---\n").partition("\n---")[0]) if fronted else {}
            shared.pop("import-schema", None)
            mine = leaf_paths(shared)
            twice = {
                one
                for one in mine
                for other in seen
                if one[: len(other)] == other or other[: len(one)] == one
            }
            assert twice <= {("network", "allowed")}, (path.stem, entry, twice)
            seen |= mine


def test_no_workflow_has_the_name_of_a_skill():
    skills = {path.parent.name for path in (REPOSITORY / "harness/skills").glob("*/SKILL.md")}
    files = [path for path in LOCKS.iterdir() if path.suffix in (".yml", ".yaml")]
    workflows = {path.name.split(".")[0] for path in files}
    workflows |= {re.search(r'^name: "?([^"\n]+)', path.read_text(), re.M)[1] for path in files}
    assert {RELEASE, UPGRADE} <= workflows
    assert set(SKILLS.values()) <= skills and not workflows & skills


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert [path.stem for path in SOURCES] == sorted([AGENT, DOCTOR, RELEASE, UPGRADE])
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]
    assert [path.name for path in LOCKS.glob("shepherd-*")] == [f"{CAMPAIGN}.yml"]
    assert not list(LOCKS.glob("foreman*")) and not list(LOCKS.glob(f"{PLAYBOOK}*"))
    assert not (SHEPHERD.parent / ".github").exists()


def test_every_document_a_prompt_or_a_page_names_exists():
    pages = [*SOURCES, *SHEPHERD.glob("*.md"), *PLAYBOOKS.glob("*.md")]
    pages += [SHEPHERD / "optimize-and-deliver-kernels/campaign/campaign.md"]
    pages += [SHEPHERD / "optimize-and-deliver-kernels/README.md"]
    named = {
        (SHEPHERD / name, page.name)
        for page in pages
        for name in re.findall(r"harness/automations/shepherd/([\w./-]+\.md)", page.read_text())
    } | {
        (page.parent / name, page.name)
        for page in pages
        for name in re.findall(r"\]\(([\w./-]+\.md)\)", page.read_text())
    }
    assert named and not sorted(f"{page}: {path}" for path, page in named if not path.exists())
    assert sorted(page.name for page in SHEPHERD.glob("*.md")) == ["README.md"]
    assert not any("RESOURCES.md" in page.read_text() for page in pages)


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(path):
    front, _ = source(path.stem)
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert front["name"] == path.stem
    assert ".github/workflows/" + path.name not in (LOCKS / f"{path.stem}.lock.yml").read_text()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_model_gateway_is_declared_to_gh_aws_api_proxy(path):
    front, _ = source(path.stem)
    assert (
        front["engine"]["env"].items()
        >= {
            "ANTHROPIC_API_KEY": "${{ secrets.SHEPHERD_LLM_API_KEY }}",
            "ANTHROPIC_BASE_URL": "https://llm-api.amd.com/Anthropic",
        }.items()
    )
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
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    pins = {}
    for action, sha in re.findall(r"uses: (\S+)@([0-9a-f]{40})", lock):
        pins.setdefault(action, set()).add(sha)
    assert pins and not {action: shas for action, shas in pins.items() if len(shas) > 1}
    for written in (path, *(SHEPHERD / "workflows/shared").glob("*.md")):
        assert not re.findall(r"uses: \S+@[0-9a-f]{40}", written.read_text())


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_no_job_on_the_shepherds_runner_runs_what_an_agent_left_in_its_checkout(path):
    for name, job in compiled(path.stem)["jobs"].items():
        checkouts = [
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        ]
        if job["runs-on"] == "aklr-shepherd" and checkouts:
            names = [step.get("name") for step in job["steps"]]
            assert names.index("Start from an empty workspace") < min(checkouts), name


def test_the_shepherds_own_code_is_the_campaign_and_its_runner_autoscaler():
    code = sorted(
        str(path.relative_to(SHEPHERD))
        for path in SHEPHERD.rglob("*")
        if path.is_file() and path.suffix in (".py", ".sh", ".go") and "__pycache__" not in path.parts
    )
    assert code == [
        "compile_workflows.sh",
        "optimize-and-deliver-kernels/campaign.py",
        "optimize-and-deliver-kernels/campaign/bootstrap.sh",
        "optimize-and-deliver-kernels/campaign/campaign_io.py",
        "optimize-and-deliver-kernels/campaign/entrypoint.sh",
        "optimize-and-deliver-kernels/campaign/retry.sh",
        "optimize-and-deliver-kernels/campaign/run_campaign.sh",
        "optimize-and-deliver-kernels/runner-autoscaler/main.go",
        "optimize-and-deliver-kernels/runner-autoscaler/run-runner.sh",
        "optimize-and-deliver-kernels/runner-autoscaler/safe.go",
        "optimize-and-deliver-kernels/runner-autoscaler/safe_test.go",
        "optimize-and-deliver-kernels/runner-autoscaler/scaler.go",
        "optimize-and-deliver-kernels/runner-autoscaler/scaler_test.go",
        "scripts/release.py",
    ]


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_agent_writes_nothing_itself_and_holds_no_key_of_the_runners(path):
    jobs = compiled(path.stem)["jobs"]
    assert set(jobs["agent"]["permissions"].values()) == {"read"}
    assert "SHEPHERD_SAFE" not in json.dumps(jobs) and "SPUR" not in json.dumps(jobs) and "node" not in jobs
    for step in jobs["agent"]["steps"]:
        if step.get("name") == RESULTS:
            assert path.stem == AGENT
            assert step["env"]["GH_TOKEN"] == "${{ github.token }}" and "campaign.py results" in step["run"]
    front, _ = source(path.stem)
    assert "mcp-servers" not in front and "SAFE" not in json.dumps(front)
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(front)
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    assert "SHEPHERD_SAFE" not in lock and "shepherd.py" not in lock
    assert path.stem in (RELEASE, UPGRADE) or "scripts/" not in lock
    assert "DEPLOY_KEY" not in lock and "GIT_SSH_COMMAND" not in lock and "shepherd-push" not in lock


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_locks_workflow_dispatch_holds_its_inputs_only(path):
    dispatch = compiled(path.stem)[True]["workflow_dispatch"]
    assert dispatch is None or set(dispatch) <= {"inputs"}, dispatch


def test_the_output_style_is_one_shared_fragment_and_every_commenting_agent_has_its_own_format():
    text = (SHEPHERD / "workflows/shared/output-style.md").read_text()
    assert text.startswith("## Output style\n") and "## Output format" in text
    assert "inline as `[label](url)`" in text and "`[label][id]`" in text and "raw HTML `<table>`" in text
    assert not (SHEPHERD / "workflows/shared/comments-style.md").exists()
    commenting = [path.stem for path in REQUESTS if "add-comment" in source(path.stem)[0]["safe-outputs"]]
    assert set(commenting) == {AGENT, DOCTOR}
    for name in commenting:
        front, prompt = source(name)
        assert STYLE in front["imports"], "whoever comments has the style"
        assert front["safe-outputs"]["add-comment"]["footer"] is False
        assert front["safe-outputs"]["add-comment"].get("replace-older-comments", False) is (name == AGENT)
        assert prompt.count("\n## Output format\n") == 1
        assert prompt.index("\n## Output format\n") < prompt.index("\n## Never\n")
        assert "Comment style" not in prompt
        assert "## Output style" in json.dumps(compiled(name))
    # A playbook's page says the layout of its request's comment, whose first sentence names it.
    assert page().index("\n## Output format\n") < page().index("\n## Never\n")
    assert 'its page\'s "Output format"' in source(AGENT)[1] and f"that `{PLAYBOOK}`\nstarted" in page()
    assert "always with inline `[label](url)` links" in page()
    readme = (SHEPHERD / "README.md").read_text()
    assert "comments-style" not in readme and "## Output style" not in readme


def test_a_playbook_is_a_page_the_agent_reads_and_a_row_of_its_routing_table():
    _, prompt = source(AGENT)
    table = prompt.split("\n## Route a request\n", 1)[1].split("\n## ", 1)[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines()]
    rows = [row for row in rows if len(row) == 4 and row[0].startswith("`")]
    assert [row[0].strip("`") for row in rows] == [PLAYBOOK, DOCTOR, "ordinary task"]
    routed = {row[0].strip("`"): row[3].strip("`") for row in rows if "playbooks/" in row[3]}
    pages = {path.stem for path in PLAYBOOKS.glob("*.md")} - {"example"}
    assert set(routed) == pages and routed == {PLAYBOOK: ROUTE}
    assert all(row[1] for row in rows) and all(row[2] for row in rows[:-1])
    assert (
        "1. The text asks for a playbook's work" in table and "2. It asks why the shepherd stopped" in table
    )
    # A page is a document: no front matter, nothing gh-aw fills in, and what every playbook has.
    for name in sorted(pages | {"example"}):
        text = page(name)
        assert text.startswith("# ") and "${{" not in text and "\n---\n" not in text, name
        for section in ("Task configuration", "Output format", "Never"):
            assert text.count(f"\n## {section}\n") == 1, f"{name}: {section}"
        assert "\n## Who instructs you\n" not in text, "the shepherd's prompt says it once"
        assert text.index("\n## Task configuration\n") < text.index("\n## Output format\n")
        configuration = text.split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
        assert "limits" in json.loads(configuration.split("```json\n", 1)[1].split("\n```", 1)[0])
    # The agent routes once, writes the route down, and reads the page in the same run.
    assert "Write `Playbook: <name>`" in prompt and "in this same run" in prompt
    assert "read the line and classify nothing" in prompt and "Read no other playbook's page" in prompt
    assert "the line `Playbook: <name>`" in prompt
    assert (
        not list((SHEPHERD / "workflows").glob("*playbook*"))
        and not (SHEPHERD / "playbook.example.md").exists()
    )


def test_the_shepherd_is_the_members_entry_and_the_one_agent_of_a_request():
    front, prompt = source(AGENT)
    on = front[True]
    assert on["label_command"] == {"name": "shepherd", "events": ["issues"], "remove_label": False}
    assert "roles" not in on and on["bots"] == [APP] and on["workflow_dispatch"] is None
    assert on["github-app"] == {
        "client-id": "${{ vars.SHEPHERD_APP_ID }}",
        "private-key": "${{ secrets.SHEPHERD_APP_PRIVATE_KEY }}",
    }
    outputs = front["safe-outputs"]
    assert outputs["dispatch-workflow"] == {"workflows": [CAMPAIGN], "max": 32} and "jobs" not in outputs
    assert outputs["add-comment"]["target"] == "*" and outputs["replace-label"]["target"] == "*"
    assert outputs["add-comment"]["max-links"] == 256
    transitions = outputs["replace-label"]["allowed-transitions"]
    statuses = {"shepherd:running", "shepherd:done", "shepherd:needs-diagnose", "shepherd:idle"}
    assert {t["to"] for t in transitions if t["from"] == "shepherd"} == statuses
    assert {t["from"] for t in transitions} == statuses | {"shepherd", "shepherd:needs-owner"}
    assert {t["to"] for t in transitions} == statuses and "queued" not in str(transitions)
    assert set(outputs) - {
        "report-failure-as-issue",
        "github-app",
        "threat-detection",
        "allowed-domains",
    } == {
        "add-comment",
        "replace-label",
        "dispatch-workflow",
        "create-pull-request",
        "push-to-pull-request-branch",
        "add-labels",
    }
    lock = compiled(AGENT)
    assert lock[True]["issues"] == {"types": ["labeled"]}
    assert set(lock[True]["workflow_dispatch"]["inputs"]) == {"aw_context", "item_number"}
    assert lock["run-name"] == "shepherd ${{ github.event.issue.number || inputs.item_number }}"
    assert "GH_AW_REQUIRED_ROLES: admin,maintainer,write" in yaml.safe_dump(lock["jobs"]["pre_activation"])
    assert "replace_label" in prompt and "dispatch_workflow" not in prompt
    assert "Request that status before you start a campaign" in prompt
    assert "From `shepherd`, on a pass a label started. Always" in prompt
    assert "Remove trigger label" not in (LOCKS / f"{AGENT}.lock.yml").read_text()
    assert '\\"max_links\\":256' in (LOCKS / f"{AGENT}.lock.yml").read_text()
    # No second workflow is started for a request: the foreman and the playbook's own workflow are gone.
    assert "foreman" not in prompt and "foreman" not in (SHEPHERD / "README.md").read_text()


def test_the_only_comments_on_a_request_are_the_ones_the_shepherds_app_writes():
    front, _ = source(AGENT)
    assert front[True]["status-comment"] is False
    for path in SOURCES:
        assert "Add comment with workflow run link" not in (LOCKS / f"{path.stem}.lock.yml").read_text()


def test_a_timed_or_woken_pass_starts_its_agent_only_while_a_request_runs():
    front, _ = source(AGENT)
    on = front[True]
    assert on["schedule"] == "hourly" and "skip-if-no-match" not in on, "that would stop a new request too"
    assert on["permissions"] == {"issues": "read"}
    (find,) = on["steps"]
    script = find["with"]["script"]
    assert find["id"] == "running" and "labels: 'shepherd:running'" in script and "state: 'all'" in script
    assert "${{" not in script
    assert front["jobs"]["pre-activation"]["outputs"] == {
        "has_running": "${{ steps.running.outputs.has_running }}"
    }
    assert front["if"].split(" || ") == [
        "github.event_name == 'issues'",
        "github.event.inputs.item_number != ''",
        "needs.pre_activation.outputs.has_running == 'true'",
    ]
    jobs = compiled(AGENT)["jobs"]
    assert jobs["pre_activation"]["permissions"] == {"issues": "read"}
    assert "has_running" in jobs["activation"]["if"] and "has_running" not in jobs["pre_activation"].get(
        "if", ""
    )
    assert [entry["cron"].split()[1] for entry in compiled(AGENT)[True]["schedule"]] == ["*/1"]
    # What the campaigns returned is fetched for those passes, not for one a label started.
    steps = {step.get("name"): step for step in jobs["agent"]["steps"]}
    names = list(steps)
    assert names.index(RESULTS) < names.index("Execute Claude Code CLI")
    assert steps[RESULTS]["if"] == "github.event_name != 'issues'" and ROUTE in steps[RESULTS]["run"]
    assert "A pass a label started has no such folder." in page()


def test_the_kernel_playbook_starts_campaigns_and_delivers_through_the_shepherds_safe_outputs():
    front, prompt = source(AGENT)[0], page()
    outputs = front["safe-outputs"]
    assert outputs["create-pull-request"]["draft"] is True
    # An ordinary task may change any file, so only a push to a kernel's pull request has a list.
    assert "allowed-files" not in outputs["create-pull-request"]
    assert outputs["create-pull-request"]["preserve-branch-name"] is True
    assert outputs["create-pull-request"]["labels"] == ["shepherd-pr"]
    push = outputs["push-to-pull-request-branch"]
    assert push["target"] == "*" and push["required-labels"] == ["shepherd-pr"]
    assert push["fallback-as-pull-request"] is False
    assert push["allowed-files"] == ["aklr/**", "tests/**", "harness/skills/kernel-optimization-book/**"]
    assert "Every file it\n   changes must be under the paths above" in prompt
    assert outputs["add-labels"]["allowed"] == ["ci:gpu"]
    assert front["checkout"]["fetch"] == ["shepherd/*"]
    assert "agentic-workflows" in front["tools"]
    assert "/tmp/gh-aw/agent/shepherd-campaigns" in prompt and "shepherd_campaign" in prompt
    assert "shepherd/<issue>-<slug>" in prompt and "push_to_pull_request_branch" in prompt
    assert "workload" not in prompt.replace("`workloads[].axes`", "") and "[pod](<pod>)" in prompt
    # A pod's link is on SaFE: the comment keeps it only when the output's URLs may be of that host.
    safe = resources()["runner"]["url"].removeprefix("https://")
    assert front["safe-outputs"]["allowed-domains"] == [safe]
    allowed = [
        step["env"]["GH_AW_ALLOWED_DOMAINS"].split(",")
        for step in compiled(AGENT)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_ALLOWED_DOMAINS" in step.get("env", {})
    ]
    assert allowed and all(safe in domains for domains in allowed)
    # Campaigns share a pod by default, and the request may name another number: one call has a group's targets.
    assert "`campaigns_per_gpu`, at most\n  `limits.campaigns_per_gpu.max`" in prompt
    assert "`limits.campaigns_per_gpu.default`, unless the text names a number" in prompt
    assert "campaigns_per_pod" not in prompt
    assert "with `issue`, `model` and `targets`, and none of the\n   other arguments" in prompt
    assert "`<run id>/<n>/`" in prompt


def test_every_pass_queues_behind_the_running_one_so_one_run_at_a_time_writes_the_requests_files():
    front, _ = source(AGENT)
    assert front["concurrency"]["group"] == AGENT and front["concurrency"]["queue"] == "max"
    assert front["concurrency"]["cancel-in-progress"] is False
    assert compiled(AGENT)["concurrency"] == {
        "group": AGENT,
        "cancel-in-progress": False,
        "queue": "max",
    }


def test_a_campaign_runs_in_a_container_without_privileges_or_in_its_runners_pod_and_wakes_the_playbook():
    text = (LOCKS / f"{CAMPAIGN}.yml").read_text()
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {}
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {
        "issue",
        "schema",
        "points",
        "mode",
        "backend",
        "loop_hours",
        "model",
        "start_from",
        "targets",
    }
    assert {
        name for name, value in workflow[True]["workflow_dispatch"]["inputs"].items() if value["required"]
    } == {
        "issue",
        "model",
    }
    # What has few values is a choice: gh-aw gives the agent's tool the enum, and takes no other input.
    mode = workflow[True]["workflow_dispatch"]["inputs"]["mode"]
    assert (mode["type"], mode["options"]) == ("choice", ["new", "reoptimize"]) and "default" not in mode
    tools = (LOCKS / f"{AGENT}.lock.yml").read_text().split('"_workflow_name": "shepherd-campaign"', 1)[1]
    schema = tools.split('"inputSchema": ', 1)[1]
    assert schema.index('"additionalProperties": false') < schema.index('"enum": [') < schema.index('"model"')
    assert re.search(r'"mode": \{[^}]*"enum": \[\s*"new",\s*"reoptimize"\s*\]', schema)
    # The title is what the limit counts a run's campaigns from: it holds as many as a pod may have.
    most = limits()["campaigns_per_gpu"]["max"]
    title = workflow["run-name"]
    assert f"fromJSON(inputs.targets)[{most - 1}] && {most} ||" in title and f"[{most}]" not in title
    assert title.startswith("campaign #${{ inputs.issue }} ${{ inputs.targets && format('{0} x{1}',")
    assert title.endswith("|| inputs.schema }}")
    campaign, wake = workflow["jobs"]["campaign"], workflow["jobs"]["wake"]
    assert campaign["runs-on"] == CAMPAIGN and set(campaign["permissions"].values()) == {"read"}
    names = [step.get("name") for step in campaign["steps"]]
    assert names.index("Check the campaign") < names.index("Run it without privileges")
    check, container = (
        campaign["steps"][names.index(name)] for name in ("Check the campaign", "Run it without privileges")
    )
    assert names[1:3] == ["Find the runner's pod", "Pod ${{ steps.pod.outputs.workload }}"]
    assert 'campaign.py" check' in check["run"] and check["env"]["SHEPHERD_INPUTS"] == "${{ toJSON(inputs) }}"
    assert "inputs." not in json.dumps([step.get("run") for step in campaign["steps"]])
    run = container["run"]
    assert "--cap-drop ALL" in run and "--security-opt no-new-privileges" in run
    assert not re.search(
        r"--privileged|docker\.sock|seccomp=unconfined|\s-v\s|--volume|--mount|--network",
        run.replace("command -v docker", ""),
    )
    assert "-e ANTHROPIC_API_KEY " in run and "SHEPHERD_LLM_API_KEY" not in run
    assert 'docker cp -q "$NAME:/out/." "$left"' in run and "[[ -f $file && ! -L $file ]]" in run
    pod = run.split("else\n", 1)[1].split("\nfi\n", 1)[0]
    assert "if command -v docker > /dev/null; then" in run and "docker" not in pod
    assert "work=$(mktemp -d /tmp/shepherd-campaign.XXXXXX)" in pod and "RUNNER_TEMP" not in pod
    assert 'chown -R 65534:65534 "$work"' in pod and "(( gpus == 1 ))" in pod
    assert (
        "HOME=$own INPUT=$own/campaign OUTPUT=$own/out B=$own/b setpriv --reuid 65534 --regid 65534" in pod
        and "--bounding-set -all --inh-caps -all --no-new-privs" in pod
    )
    # One campaign has the pod's directory; several have one each, one runtime and the GPU's lock.
    assert 'specs=("$dir/spec.json") owns=("$work") keeps=("$dir/out")' in pod
    assert (
        'specs=("$dir"/[0-9]/spec.json)' in pod and 'owns+=("$work/$place") keeps+=("$dir/out/$place")' in pod
    )
    assert "export RUNTIME=$work/runtime SHEPHERD_GPU_LOCK=$work/gpu.lock" in pod
    assert pod.index("export RUNTIME=") < pod.index("chown -R") < pod.index("setpriv")
    assert 'wait "$pid" || code=$?' in pod and 'mv "$file" "${keeps[place]}/$name"' in run
    assert "a runner with Docker runs one campaign" in run.split("else\n", 1)[0]
    assert 'done < "$dir/container.env"' in pod
    assert run.index("\nfi\n") < run.index("[[ -f $file && ! -L $file ]]")
    assert "SHEPHERD_APP" not in json.dumps(campaign) and "SPUR" not in text and "SAFE" not in text
    assert campaign["steps"][-1]["with"]["name"] == "campaign" and campaign["steps"][-1]["if"] == "always()"
    assert wake["needs"] == ["campaign"] and wake["if"] == "always()" and wake["runs-on"] == "aklr-shepherd"
    assert wake["steps"][0]["with"]["permission-actions"] == "write"
    assert "workflow_id: 'shepherd.lock.yml'" in wake["steps"][1]["with"]["script"]
    assert "=== 'shepherd'" in wake["steps"][1]["with"]["script"], "a pass over every request has no number"
    assert f"--playbook {ROUTE}" in check["run"]
    lock = (LOCKS / f"{AGENT}.lock.yml").read_text()
    versions = dict(re.findall(r"uses: (\S+)@[0-9a-f]{40} # (v[\d.]+)", lock))
    used = re.findall(r"uses: (\S+)@(\S+)", text)
    assert len(used) == 6
    for action, version in used:
        assert versions[action] == version, action


def test_a_campaign_puts_its_run_into_the_playbooks_comment_as_soon_as_it_is_dispatched():
    workflow = yaml.safe_load((LOCKS / f"{CAMPAIGN}.yml").read_text())
    job = workflow["jobs"]["track"]
    assert "needs" not in job and job["runs-on"] == "aklr-shepherd" and job["permissions"] == {}
    assert job["concurrency"] == {"group": "shepherd-track", "cancel-in-progress": False, "queue": "max"}
    token, link = job["steps"]
    assert {key for key in token["with"] if key.startswith("permission-")} == {"permission-issues"}
    assert link["env"] == {
        "ISSUE": "${{ inputs.issue }}",
        "SCHEMA": "${{ inputs.schema }}",
        "TARGETS": "${{ inputs.targets }}",
    }
    script = link["with"]["script"]
    assert "${{" not in script and "updateComment" in script and "createComment" not in script
    placeholder = f"/actions/workflows/{CAMPAIGN}.yml#"
    assert placeholder + "${schema})" in script and placeholder + "<schema>)" in page()
    assert (
        "JSON.parse(TARGETS).map(target => target.schema)" in script
        and "while ((end = body.indexOf(from)) >= 0)" in script
        and "await github.rest.issues.updateComment({ ...context.repo, comment_id: found.id, body });\nreturn;"
        in "\n".join(line.strip() for line in script.splitlines())
    )
    assert "`/${context.repo.repo}/shepherd `" in script


def test_the_doctor_looks_for_failed_shepherd_runs_on_a_timer_and_starts_its_agent_only_when_it_finds_one():
    front, prompt = source(DOCTOR)
    on = front[True]
    assert "workflow_run" not in on and on["schedule"] == "every 15 minutes"
    assert on["workflow_dispatch"]["inputs"]["issue"]["required"] is False
    assert on["bots"] == ["aklr-shepherd[bot]"] and on["permissions"] == {"actions": "read"}
    (find,) = on["steps"]
    script = find["with"]["script"]
    assert find["id"] == "failures" and "'failure', 'timed_out'" in script
    assert f"{AGENT}.lock" not in script and PLAYBOOK not in script and ".lock.yml" in script
    assert f".github/workflows/{CAMPAIGN}.yml" in script and "${{" not in script
    outputs = front["jobs"]["pre-activation"]["outputs"]
    assert outputs == {
        "has_failure": "${{ steps.failures.outputs.has_failure }}",
        "failed_runs": "${{ steps.failures.outputs.failed_runs }}",
    }
    assert front["if"].split(" || ")[1:] == [
        "github.event.inputs.issue != ''",
        "needs.pre_activation.outputs.has_failure == 'true'",
    ]
    assert "${{ needs.pre_activation.outputs.failed_runs }}" in prompt
    jobs = compiled(DOCTOR)["jobs"]
    assert jobs["pre_activation"]["permissions"] == {"actions": "read"}
    assert "has_failure" in jobs["activation"]["if"] and "has_failure" not in jobs["pre_activation"].get(
        "if", ""
    )
    assert [entry["cron"].split()[0].split("/")[1] for entry in compiled(DOCTOR)[True]["schedule"]] == ["15"]
    assert "agentic-workflows" in front["tools"] and front["permissions"]["actions"] == "read"
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert allowed == ["harness/automations/shepherd/**", "harness/tests/shepherd/**"]
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert "jobs" not in front["safe-outputs"]
    assert "mcp-servers" not in front
    assert "agenticworkflows" in (LOCKS / f"{DOCTOR}.lock.yml").read_text()


def test_a_request_that_cannot_go_on_goes_to_the_doctor_and_only_the_doctor_asks_its_owner():
    asks = {
        path.stem: {
            (t["from"], t["to"])
            for t in source(path.stem)[0]["safe-outputs"]["replace-label"]["allowed-transitions"]
        }
        for path in REQUESTS
    }
    owner, diagnose = "shepherd:needs-owner", "shepherd:needs-diagnose"
    assert {name for name, pairs in asks.items() if any(to == owner for _, to in pairs)} == {DOCTOR}
    assert ("shepherd:running", diagnose) in asks[AGENT] and ("shepherd", diagnose) in asks[AGENT]
    assert asks[DOCTOR] == {
        (diagnose, owner),
        (diagnose, "shepherd:running"),
        ("shepherd:running", owner),
        ("shepherd", owner),
    }
    front, prompt = source(DOCTOR)
    assert front[True]["issues"] == {"types": ["labeled"], "names": [diagnose]}
    assert front["if"].startswith("github.event_name == 'issues' || ")
    assert front["safe-outputs"]["replace-label"]["max"] == 1
    assert "${{ github.event.issue.number }}" in prompt
    for text in (source(AGENT)[1], page()):
        assert owner not in (
            text.replace("only it asks the owner (`shepherd:needs-owner`)", "")
            .replace("`shepherd:needs-owner` is the doctor's alone", "")
            .replace("- Set `shepherd:needs-owner`, or ask a question on an issue: that is the doctor's.", "")
            .replace(
                "| `shepherd:needs-owner` | the doctor's question to its owner is on the issue; only the", ""
            )
        )
    assert diagnose in compiled(DOCTOR)["jobs"]["activation"]["if"]


def test_every_job_that_reads_a_secret_or_a_variable_of_the_shepherds_is_in_its_environment():
    environment = {"name": "shepherd", "deployment": False}
    workflows = [compiled(path.stem) for path in SOURCES]
    workflows.append(yaml.safe_load((LOCKS / f"{CAMPAIGN}.yml").read_text()))
    for path in SOURCES:
        assert source(path.stem)[0]["environment"] == environment
    for workflow in workflows:
        assert "SHEPHERD_" not in json.dumps({key: value for key, value in workflow.items() if key != "jobs"})
        for name, job in workflow["jobs"].items():
            reads = "secrets.SHEPHERD_" in json.dumps(job) or "vars.SHEPHERD_" in json.dumps(job)
            assert not reads or job.get("environment") == environment, name
    campaign = workflows[-1]["jobs"]
    assert all(job["environment"] == environment for job in campaign.values()) and len(campaign) == 3


@pytest.mark.parametrize("path", REQUESTS, ids=lambda path: path.stem)
def test_every_request_has_one_file_in_the_shared_repo_memory_and_detection_runs_on_the_shepherds_runner(
    path,
):
    front, _ = source(path.stem)
    assert front["tools"]["repo-memory"]["branch-name"] == "memory/shepherd"
    assert front["tools"]["repo-memory"]["max-patch-size"] >= 65536
    jobs = compiled(path.stem)["jobs"]
    assert "push_repo_memory" in jobs and jobs["detection"]["runs-on"] == "aklr-shepherd"
    assert "/tmp/gh-aw/repo-memory/default/<issue>.md" in json.dumps(compiled(path.stem))


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run([SHEPHERD / "compile_workflows.sh", "--check"], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr[-2000:]


def test_a_job_names_only_steps_and_jobs_it_has():
    for name in (AGENT, DOCTOR, RELEASE, UPGRADE):
        for job_name, job in compiled(name)["jobs"].items():
            text = json.dumps(job)
            steps = {step["id"] for step in job.get("steps", []) if step.get("id")}
            needs = job.get("needs") or []
            needs = {needs} if isinstance(needs, str) else set(needs)
            where = f"{name}: {job_name}"
            assert set(re.findall(r"steps\.([A-Za-z0-9_-]+)\.", text)) <= steps, where
            assert set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.", text)) <= needs, where


def test_every_playbook_has_the_shared_resources_and_says_how_it_derives_its_tasks_configuration():
    # The pod is a file of its own, in no prompt; a playbook's limits are its own, the image the stack's.
    assert "image" not in resources()["runner"] and "harness/automations/shepherd/gpu-runner.json" in page()
    own = limits()
    assert own["campaigns_per_gpu"]["default"] <= own["campaigns_per_gpu"]["max"]
    assert own["loop_hours"]["min"] <= own["loop_hours"]["default"] <= own["loop_hours"]["max"]
    for name in (AGENT, DOCTOR):
        _, prompt = source(name)
        for section in ("Who instructs you", "Output format", "Never"):
            assert prompt.count(f"\n## {section}\n") == 1, f"{name}: {section}"
        assert "max_concurrent" not in (LOCKS / f"{name}.lock.yml").read_text(), "the pod is read when needed"
    prompt = page()
    configuration = prompt.split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    returned = prompt.split("\n## What the campaigns returned\n", 1)[1].split("\n## ", 1)[0]
    assert "again once" not in returned and "limits" not in returned, "what to do about it is said once"
    for value in ("loop_hours", "campaigns_per_gpu", "mode", "backend", "points", "model"):
        assert f"| `{value}` |" in configuration, value
    decision = prompt.split("\n### Go on or stop\n", 1)[1].split("\n## ", 1)[0]
    for ended in ("hours", "plateau", "crashed"):
        assert f"ended `{ended}`" in decision, ended
    assert "`start_from`" in decision and "the gap to the gate and why it stopped" in decision


def test_the_playbook_example_is_a_template_and_never_a_route():
    example, (_, prompt) = page("example"), source(AGENT)
    assert not (LOCKS / "playbook-example.lock.yml").exists()
    assert "`playbooks/example.md` is a template, never a route" in prompt
    assert "playbooks/example.md" not in prompt.split("\n## Route a request\n", 1)[1].split("\n## ", 1)[0]
    assert 'a row of the table in "Route a request" of `workflows/shepherd.md`' in example
    sections = re.findall(r"^## (.+)$", example, re.M)
    assert sections == ["Task configuration", "The pass", "Output format", "Never"]


def test_what_is_shared_is_what_every_agent_has_and_each_workflow_declares_the_rest():
    shared = SHEPHERD / "workflows/shared"
    assert sorted(path.name for path in shared.glob("*.md")) == ["agent-base.md", "output-style.md"]
    base = (shared / "agent-base.md").read_text()
    assert base.startswith("---\n") and base.endswith("\n---\n"), "front matter alone"
    base = yaml.safe_load(base.strip("-\n"))
    assert set(base) == {
        "engine",
        "max-daily-ai-credits",
        "pre-steps",
        "ambient-folders",
        "network",
        "safe-outputs",
        "jobs",
    }
    assert set(base["jobs"]) == {"detection"}
    assert set(base["safe-outputs"]) == {"report-failure-as-issue", "github-app", "threat-detection"}
    assert not (shared / "output-style.md").read_text().startswith("---"), "words alone"
    assert (
        not (SHEPHERD / "workflows/shared/resources.md").exists() and (SHEPHERD / "gpu-runner.json").exists()
    )
    for path in SOURCES:
        own = yaml.safe_load(path.read_text().removeprefix("---\n").split("\n---\n", 1)[0])
        assert own["imports"][0] == BASE and set(own["imports"]) <= {BASE, STYLE}, path.stem
        assert ("github-app" in own[True]) == (path.stem == AGENT), path.stem
        # Who comments on a request has the style; the stack upgrade's one comment is its skill's.
        assert (path in REQUESTS and "add-comment" in own["safe-outputs"]) == (STYLE in own["imports"])
        # What gh-aw does not merge from an import, and the tools, least for each, are the workflow's own.
        for key in ("environment", "runs-on", "timeout-minutes", "model", "sandbox", "tools"):
            assert key in own and key not in base, f"{path.stem}: {key}"
        assert {"bash", "edit"} <= set(own["tools"])
        for key in ("engine", "ambient-folders", "pre-steps"):
            assert key not in own, f"{path.stem}: {key} is the base's"
        assert "detection" not in own.get("jobs", {})
        memory = own["tools"].get("repo-memory")
        assert memory is None or memory["branch-name"] == "memory/shepherd", path.stem
        jobs = compiled(path.stem)["jobs"]
        assert jobs["detection"]["timeout-minutes"] == 20 and "llm-api.amd.com" in json.dumps(jobs["agent"])
    assert all("repo-memory" in source(name)[0]["tools"] for name in (AGENT, DOCTOR))


def test_the_shepherds_prompt_says_what_a_request_is_and_the_doctor_only_what_it_needs_of_it():
    _, prompt = source(AGENT)
    request = prompt.split("\n## The request\n", 1)[1].split("\n## ", 1)[0]
    for label in ("running", "idle", "needs-diagnose", "needs-owner", "done"):
        assert f"| `shepherd:{label}` |" in request, label
    assert "\n### Its file\n" in request and "/tmp/gh-aw/repo-memory/default/<issue>.md" in request
    for own in ("## Gate", "## Plan", "## Campaigns", "## Pull requests"):
        assert own not in request, f"{own} is the kernel playbook's"
    kept = page().split("\n## The request's file\n", 1)[1].split("\n## ", 1)[0]
    assert all(f"`## {name}`" in kept for name in ("Gate", "Plan", "Campaigns", "Pull requests"))
    _, doctor = source(DOCTOR)
    file = doctor.split("\n## The request's file\n", 1)[1].split("\n## ", 1)[0]
    assert (
        "/tmp/gh-aw/repo-memory/default/<issue>.md" in file and "only add a dated line under `## Log`" in file
    )
    assert "| `shepherd:idle` |" not in doctor


def release_script():
    spec = importlib.util.spec_from_file_location("release", SHEPHERD / "scripts/release.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


FORTNIGHTLY_TRIGGERS = {"schedule", "workflow_run", "workflow_dispatch", "bots", "stale-check"}
BUILT_IN_OUTPUTS = {"github-app", "threat-detection", "report-failure-as-issue", "mentions"}
WORKFLOW_RUN_CONCLUSIONS = ["success", "failure", "timed_out"]
UPGRADE_UNPROTECTED = ["README.md", "pyproject.toml", "requirements.txt"]


def assert_fortnightly_frame(name, script, branches, timeouts=(120, 140)):
    front, prompt = load_resolved_workflow(name)
    mine, _ = read_workflow_source(name)
    assert mine["imports"] == [BASE]
    assert (front["max-ai-credits"], front["max-daily-ai-credits"]) == (-1, -1)
    on = front[True]
    assert set(mine[True]) == FORTNIGHTLY_TRIGGERS and set(on) == set(mine[True])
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
    # No job starts the doctor: its timed pass finds a run of this workflow that failed.
    assert "doctor" not in jobs and "shepherd.py" not in json.dumps(jobs)
    gate, agent = jobs["gate"], jobs["agent"]
    assert "needs" not in gate and gate["runs-on"] == "aklr-shepherd"
    assert not [step for step in gate["steps"] if "create-github-app-token" in step.get("uses", "")]
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert "${{" not in decide_step["run"]
    assert "gate" in agent["needs"] and "gate" in jobs["safe_outputs"]["needs"]
    assert (front["timeout-minutes"], agent["timeout-minutes"]) == timeouts
    assert agent["permissions"] == {job_name: "read" for job_name in sorted(front["permissions"])}
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == front["steps"][0]["name"]]
    assert handover_step["env"]["PHASE_JSON"] == "${{ needs.gate.outputs.decided }}"
    assert handover_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert handover_step["env"]["GH_REPO"] == "${{ github.repository }}"
    assert handover_step["env"]["STATE_DIR"] == f"/tmp/gh-aw/agent/{SKILLS[name]}"
    assert "| while" not in handover_step["run"] and "|| true" not in handover_step["run"]
    assert not re.search(r"release\.py\"? (draft|publish|report)", handover_step["run"])
    assert '"$RELEASE_SCRIPT" stack' not in handover_step["run"]
    assert not [step["uses"] for step in agent["steps"] if re.search("python|haskell", step.get("uses", ""))]
    assert "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps(agent)

    assert not re.search(r"SPUR|LLM|ALLOWED_USERS", json.dumps(gate))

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
    front, on, jobs, handover_step = assert_fortnightly_frame(UPGRADE, script, [prefix + "**"])
    assert len(front["steps"]) == 2
    assert [entry["cron"] for entry in on["schedule"]] == ["0 1 * * 1"]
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
    assert pull["labels"] == [label, "ci:gpu"]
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
    assert outputs["add-comment"] == {"footer": False, "max": 1, "target": "*", "required-labels": [label]}

    assert set(jobs) == {
        "pre_activation", "activation", "gate", "agent", "detection", "safe_outputs", "push_refused",
        "incomplete", "conclusion",
    }  # fmt: skip
    for job_name, job in jobs.items():
        if job_name not in ("safe_outputs", "conclusion"):
            assert set((job.get("permissions") or {}).values()) <= {"read"}, job_name
    ran = [step.get("run", "") for job in jobs.values() for step in job.get("steps", [])]
    assert ran and not [run for run in ran if re.search(r"release\.py\"? (draft|publish|report)", run)]
    gate, agent = jobs["gate"], jobs["agent"]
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
    assert '"$RELEASE_SCRIPT" status --pr "$pr")' in handover_step["run"]
    assert "`harness/skills/open-pr/SKILL.md`" in load_resolved_workflow(UPGRADE)[1]


def test_the_release_validates_main_on_its_weekly_timer_or_when_asked():
    script = release_script()
    front, on, jobs, handover_step = assert_fortnightly_frame(RELEASE, script, ["main"])
    assert len(front["steps"]) == 1
    assert [entry["cron"] for entry in on["schedule"]] == ["0 2 * * 4"]
    assert set(on["workflow_dispatch"]["inputs"]) == {"now", "trial"}
    assert front["permissions"] == {"contents": "read", "actions": "read"}
    assert front["checkout"] == {"fetch-depth": 0, "fetch": ["main", "site-data"]}
    assert set(jobs) == {
        "pre_activation", "activation", "gate", "validate", "report", "draft", "agent", "detection",
        "safe_outputs", "approve", "publish", "conclusion",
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

    # The jobs that read a secret of the shepherd's are in its environment; only `approve` waits for a person.
    ours = {"name": "shepherd", "deployment": False}
    held = {name: job["environment"] for name, job in jobs.items() if "environment" in job}
    environments = {name: value for name, value in held.items() if value != ours}
    assert environments == {"approve": "release-approval"} == {"approve": script.RELEASE_ENVIRONMENT}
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
    # A rejected approval fails `approve` alone, which the doctor's timed pass does not take for a stop.
    assert (
        "broke.every(job => job.name === 'approve')"
        in read_workflow_source(DOCTOR)[0][True]["steps"][0]["with"]["script"]
    )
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
    assert "creates the environment `release-approval` under Settings → Environments" in readme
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
    assert refused["steps"][-1] == step
    assert "uses" not in step and step["run"].rstrip().endswith("exit 1")

    prompt = " ".join(load_resolved_workflow(UPGRADE)[1].split())
    assert "`update_branch`: true" in prompt
    assert "that changes one is refused whole" in prompt
    assert "- Change a file under `.github/`." in prompt and "but `.github/README.md`" not in prompt


def test_a_stack_upgrade_whose_agent_left_its_task_incomplete_fails():
    jobs = load_compiled_lock(UPGRADE)["jobs"]
    incomplete = jobs["incomplete"]
    assert set(incomplete["needs"]) == {"agent", "detection"}
    written = read_workflow_source(UPGRADE)[0]["jobs"]["incomplete"]
    assert written["if"] == "contains(needs.agent.outputs.output_types, 'report_incomplete')"
    assert written["if"] in incomplete["if"]
    assert "output_types" in jobs["agent"]["outputs"]
    assert incomplete["permissions"] == {}
    (step,) = written["steps"]
    assert incomplete["steps"][-1] == step
    assert "uses" not in step and step["run"].rstrip().endswith("exit 1")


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
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == front["steps"][0]["name"]]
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
    (install_step,) = [step for step in agent["steps"] if step.get("name") == front["steps"][1]["name"]]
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
    table = "| Model | Engine | Throughput | Interactivity | Throughput per GPU, off → on | Measured by |"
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
