import base64
import fnmatch
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
WORKFLOWS_DIR = REPOSITORY / ".github/workflows"
SOURCE_DIR = SHEPHERD / "workflows"
SOURCES = sorted(SOURCE_DIR.glob("*.md"))
NATIVE = ("run-on-safe.yml", "shepherd-wake.yml", "book-gpu-verify.yaml")
AGENT, DIAGNOSE_STOPS = "shepherd", "diagnose-stops"
MAINTAIN = "maintain-pull-requests"
RELEASE, UPGRADE = "fortnightly-release", "fortnightly-stack-upgrade"
BOOK, VERIFY = "weekly-book-update", "book-gpu-verify"
REQUESTS = [path for path in SOURCES if path.stem in (AGENT, DIAGNOSE_STOPS)]
PR_COMMAND = (
    "github.event_name != 'issue_comment' || (github.event.action == 'created' && "
    "github.event.issue.pull_request && contains(github.event.comment.body, '@aklr-shepherd') && "
    "github.event.comment.user.type == 'User')"
)
MAINTENANCE_CLI = "harness/automations/shepherd/scripts/pr_maintenance.py"
PR_PLAYBOOK = "maintain-pull-requests"
ROUTE_JOB = "route_request"
SKILLS = {RELEASE: "release", UPGRADE: "upgrade-stack"}
MODEL = "Claude-Opus-5.5"
PLAYBOOKS = SHEPHERD / "playbooks"
PLAYBOOK = "optimize-and-deliver-kernels"
ROUTE = f"harness/automations/shepherd/playbooks/{PLAYBOOK}.md"
ORDINARY = "ordinary-task"
APP = "aklr-shepherd[bot]"
RUN_ON_SAFE_WORKFLOW = "run-on-safe"
WAKE_WORKFLOW = "shepherd-wake"
PASSED_SECRETS = (
    "SHEPHERD_APP_PRIVATE_KEY",
    "SHEPHERD_SAFE_API_KEY",
    "SHEPHERD_SAFE_CA",
    "SHEPHERD_LLM_API_KEY",
)
RESULTS = "Download campaign artifacts"
BASE, STYLE, SAFE_MCP = "shared/agent-base.md", "shared/output-style.md", "shared/safe-mcp.md"
RUN_ON_SAFE_IMPORT = "shared/run-on-safe.md"
CODE_LINT = "shared/code-lint.md"
RESUME_INPUTS = ("resume_issue", "resume_run_id", "resume_attempt")
WAKE_STEP = "Hand the agent the wake it resumes"
WAKE_FILE = "/tmp/gh-aw/agent/shepherd-wake.json"
SAFE_READS = [
    "workspace_list",
    "workspace_get",
    "flavor_list",
    "flavor_avail",
    "node_list",
    "node_status",
    "workload_list",
    "workload_events",
    "workload_logs",
    "workload_pod_containers",
    "workload_pod_logs",
]
RETIRED_OUTPUTS = (
    "launch-safe-campaign",
    "launch_safe_campaign",
    "cancel-safe-workload",
    "cancel_safe_workload",
)
SAFE_CONFIG = f"harness/automations/shepherd/workflows/{SAFE_MCP}"
RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
ISSUE = "github.event.issue.number || inputs.item_number || inputs.running_issue || inputs.resume_issue"


def read_workflow_source(name):
    front, prompt = (SOURCE_DIR / f"{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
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
        text = (SOURCE_DIR / path).read_text()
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
    return yaml.safe_load((WORKFLOWS_DIR / f"{name}.lock.yml").read_text())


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
    text = (SOURCE_DIR / SAFE_MCP).read_text()
    front, body = text.removeprefix("---\n").split("\n---\n", 1)
    url = urlsplit(yaml.safe_load(front)["mcp-servers"]["primus-safe"]["url"])
    section = body.split("\n## Resource configuration\n", 1)[1].split("\n## ", 1)[0]
    runner = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    return {"runner": {**runner, "url": f"{url.scheme}://{url.netloc}"}}


def limits(name=PLAYBOOK):
    section = page(name).split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    return json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])["limits"]


def page(name=PLAYBOOK):
    return (PLAYBOOKS / f"{name}.md").read_text()


def source(name):
    front, prompt = (SOURCE_DIR / f"{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
    front = yaml.safe_load(front)
    for path in front.get("imports", []):
        text = (SOURCE_DIR / path).read_text()
        shared = text.removeprefix("---\n").split("\n---", 1)[0] if text.startswith("---\n") else ""
        for key, value in (yaml.safe_load(shared) or {}).items():
            front[key] = (
                {**value, **front[key]} if isinstance(front.get(key), dict) else front.get(key, value)
            )
    return front, prompt


def compiled(name):
    return yaml.safe_load((WORKFLOWS_DIR / f"{name}.lock.yml").read_text())


def runtime_reads(lock):
    imports = re.findall(r"\{\{#runtime-import (\S+)\}\}", lock)
    return imports + re.findall(r'\\"author_file\\":\\"([^\\"]+)\\"', lock)


def prompt_of(name):
    lock = (WORKFLOWS_DIR / f"{name}.lock.yml").read_text()
    return "\n".join([lock, *((REPOSITORY / path).read_text() for path in runtime_reads(lock))])


def shepherd_wake():
    return yaml.safe_load((WORKFLOWS_DIR / f"{WAKE_WORKFLOW}.yml").read_text())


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


def test_a_workflow_and_its_imports_set_nothing_twice_but_the_network_lists_and_steps():
    for path in SOURCES:
        front, _ = read_workflow_source(path.stem)
        seen = leaf_paths({key: value for key, value in front.items() if key != "imports"})
        for entry in front["imports"]:
            shared = (SOURCE_DIR / (entry if isinstance(entry, str) else entry["uses"])).read_text()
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
            assert twice <= {("network", "allowed"), ("network", "blocked"), ("steps",)}, (
                path.stem,
                entry,
                twice,
            )
            seen |= mine


def test_no_workflow_has_the_name_of_a_skill():
    skills = {path.parent.name for path in (REPOSITORY / "harness/skills").glob("*/SKILL.md")}
    files = [path for path in WORKFLOWS_DIR.iterdir() if path.suffix in (".yml", ".yaml")]
    workflows = {path.name.split(".")[0] for path in files}
    workflows |= {re.search(r'^name: "?([^"\n]+)', path.read_text(), re.M)[1] for path in files}
    assert {RELEASE, UPGRADE} <= workflows
    assert set(SKILLS.values()) <= skills and not workflows & skills


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert [path.stem for path in SOURCES] == sorted(
        [AGENT, DIAGNOSE_STOPS, MAINTAIN, RELEASE, UPGRADE, BOOK]
    )
    assert not list(SOURCE_DIR.glob("*.yml"))
    assert (SHEPHERD / "compile_workflows.sh").is_file()
    assert sorted(path.name for path in WORKFLOWS_DIR.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]
    assert not list(WORKFLOWS_DIR.glob("*.md")) and not (WORKFLOWS_DIR / "shared").exists()
    for path in SOURCES:
        assert load_resolved_workflow(path.stem)[0]["name"] == path.stem
    for name in NATIVE:
        assert not (SOURCE_DIR / name).exists(), name
        assert yaml.safe_load((WORKFLOWS_DIR / name).read_text())["name"] == Path(name).stem, name
    assert sorted(path.name for path in WORKFLOWS_DIR.glob("fortnightly*")) == sorted(
        f"{name}.lock.yml" for name in (RELEASE, UPGRADE)
    )
    assert (WORKFLOWS_DIR / f"{RUN_ON_SAFE_WORKFLOW}.yml").exists()
    assert sorted(path.name for path in WORKFLOWS_DIR.glob("shepherd-*")) == [f"{WAKE_WORKFLOW}.yml"]
    assert not list(WORKFLOWS_DIR.glob("foreman*")) and not list(WORKFLOWS_DIR.glob(f"{PLAYBOOK}*"))
    assert not (SHEPHERD.parent / ".github").exists() and not (SHEPHERD / ".github").exists()


def test_the_compiler_reads_run_on_safe_as_a_dispatch_target_and_publishes_only_locks():
    script = (SHEPHERD / "compile_workflows.sh").read_text()
    assert "$dst/run-on-safe.yml" in script and "shepherd-wake" not in script and VERIFY not in script
    assert "-name '*.lock.yml'" in script and "copies" not in script


def test_every_document_a_prompt_or_a_page_names_exists():
    pages = [*SOURCES, *SHEPHERD.glob("*.md"), *PLAYBOOKS.glob("*.md")]
    pages += [*SOURCE_DIR.glob("shared/*.md"), SHEPHERD / "scripts/campaign/runtime/campaign.md"]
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
def test_every_lock_carries_its_whole_prompt_and_reads_no_source_when_it_runs(path):
    front, _ = source(path.stem)
    assert front[True]["stale-check"] is False and front["name"] == path.stem
    assert front["inlined-imports"] is True
    lock = (WORKFLOWS_DIR / f"{path.stem}.lock.yml").read_text()
    assert runtime_reads(lock) == [] and ".github/workflows/shared" not in lock
    assert all(
        use.endswith(("|| github.repository }}", "|| github.event.repository.name }}"))
        for use in re.findall(r"\$\{\{ needs\.activation\.outputs\.target_repo[^}]*\}\}", lock)
    )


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
    lock = (WORKFLOWS_DIR / f"{path.stem}.lock.yml").read_text()
    pins = {}
    for action, sha in re.findall(r"uses: (\S+)@([0-9a-f]{40})", lock):
        pins.setdefault(action, set()).add(sha)
    assert pins and not {action: shas for action, shas in pins.items() if len(shas) > 1}
    for written in (path, *(SOURCE_DIR / "shared").glob("*.md")):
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


def test_the_shepherds_own_code_is_the_campaign_and_its_safe_scripts():
    code = sorted(
        str(path.relative_to(SHEPHERD))
        for path in SHEPHERD.rglob("*")
        if path.is_file() and path.suffix in (".py", ".sh", ".go") and "__pycache__" not in path.parts
    )
    assert code == [
        "compile_workflows.sh",
        "scripts/book_verify.py",
        "scripts/book_week.py",
        "scripts/campaign/execute.py",
        "scripts/campaign/manager.py",
        "scripts/campaign/pod/collect_outputs.py",
        "scripts/campaign/pod/read_output.py",
        "scripts/campaign/pod/reap.py",
        "scripts/campaign/pod/result.py",
        "scripts/campaign/pod/run.sh",
        "scripts/campaign/runtime/bootstrap.sh",
        "scripts/campaign/runtime/campaign_io.py",
        "scripts/campaign/runtime/entrypoint.sh",
        "scripts/campaign/runtime/retry.sh",
        "scripts/campaign/runtime/run_campaign.sh",
        "scripts/campaign/track.py",
        "scripts/github/__init__.py",
        "scripts/github/api.py",
        "scripts/github/run_on_safe.py",
        "scripts/http_transport.py",
        "scripts/pr_maintenance.py",
        "scripts/release.py",
        "scripts/safe/__init__.py",
        "scripts/safe/client.py",
        "scripts/safe/config.py",
        "scripts/safe/ssh.py",
        "scripts/safe/workload.py",
        "scripts/wake_preflight.py",
    ]
    assert sorted(
        path.name for path in (SHEPHERD / "scripts/safe").iterdir() if path.name != "__pycache__"
    ) == [
        "__init__.py",
        "client.py",
        "config.py",
        "ssh.py",
        "workload.py",
    ]
    assert not (SHEPHERD / "runner-autoscaler").exists()
    assert not [
        path
        for path in (SHEPHERD / "optimize-and-deliver-kernels").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    assert not (SHEPHERD / "gpu-runner.json").exists()
    assert not (SHEPHERD / "scheduler").exists()


SAFE_SECRET = "SHEPHERD_SAFE_API_KEY"
RETIRED_SAFE_KEYS = ("SHEPHERD_SAFE_URL", "SHEPHERD_SAFE_HOST", "SHEPHERD_SAFE_KEY_FILE")
SAFE_CA = {"SHEPHERD_SAFE_CA": "${{ secrets.SHEPHERD_SAFE_CA }}"}
SAFE_CA_FILE = "${{ runner.temp }}/shepherd-safe-ca.pem"
WRITE_SAFE_CA = "Write the CA the MCP gateway trusts SaFE with"
SAFE_RUNNER = "${{ vars.SHEPHERD_SAFE_RUNNER || 'aklr-shepherd-safe' }}"
RUN_GATE = f"github.ref == 'refs/heads/main' && github.actor == '{APP}'"
SAFE_KEY = {"SAFE_API_KEY": "${{ secrets.SHEPHERD_SAFE_API_KEY }}", **SAFE_CA}
WORKLOAD = {"WORKLOAD_ID": "${{ needs.provision.outputs.workload_id }}"}
KNOWN_HOSTS = {"SHEPHERD_SAFE_KNOWN_HOSTS": "${{ secrets.SHEPHERD_SAFE_KNOWN_HOSTS }}"}
SSH = "python3 -I harness/automations/shepherd/scripts/safe/ssh.py"
EXECUTE = "python3 -I harness/automations/shepherd/scripts/campaign/execute.py"
WAIT_STEP, RUN_STEP = "Wait for SaFE pod", "Run campaigns as UID 65534"
RECORD_STEP, UPLOAD_RECORD_STEP = "Record SaFE workload metadata", "Upload SaFE workload metadata"
MODEL_KEY = {
    "ANTHROPIC_API_KEY": "${{ secrets.SHEPHERD_LLM_API_KEY }}",
    "ANTHROPIC_BASE_URL": "${{ vars.SHEPHERD_LLM_BASE_URL }}",
}
SCRIPTS = {
    AGENT: {"scripts/pr_maintenance.py", "scripts/campaign/manager.py"},
    MAINTAIN: {"scripts/pr_maintenance.py", "scripts/release.py"},
    BOOK: {"scripts/book_week.py", "scripts/book_verify.py"},
}
MEMBER_JOBS = {AGENT: {ROUTE_JOB}, MAINTAIN: {"gate", "head_check"}}


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_agent_writes_nothing_itself_and_holds_no_key_of_the_runners(path):
    jobs = compiled(path.stem)["jobs"]
    assert set(jobs["agent"]["permissions"].values()) == {"read"}
    assert (
        not any(key in json.dumps(jobs) for key in RETIRED_SAFE_KEYS)
        and "SPUR" not in json.dumps(jobs)
        and "node" not in jobs
    )
    for step in jobs["agent"]["steps"]:
        if step.get("name") == RESULTS:
            assert path.stem == AGENT
            assert (
                step["env"]["GH_TOKEN"] == "${{ github.token }}"
                and "scripts/campaign/manager.py collect-results" in step["run"]
            )
            assert "--runner " not in step["run"] and "safe-mcp" not in step["run"]
        if step.get("name") == "Execute Claude Code CLI":
            assert "SAFE_API_KEY" not in json.dumps(step.get("env", {}))
            assert path.stem not in (AGENT, DIAGNOSE_STOPS) or f"--exclude-env {SAFE_SECRET} " in step["run"]
    front, _ = source(path.stem)
    if path.stem in (AGENT, DIAGNOSE_STOPS):
        assert set(front["mcp-servers"]) == {"primus-safe"}
    else:
        assert "mcp-servers" not in front and "SAFE" not in json.dumps(front)
    outside = {key: value for key, value in front.items() if key not in ("mcp-servers", "safe-outputs")}
    assert "SAFE_API_KEY" not in json.dumps(outside)
    agent_reads = {
        step.get("name")
        for step in jobs["agent"]["steps"]
        if "SAFE_API_KEY" in json.dumps(step.get("env", {}))
    }
    assert agent_reads <= {"Start MCP Gateway", "Redact secrets in logs"}
    assert (path.stem in (AGENT, DIAGNOSE_STOPS)) == ("Start MCP Gateway" in agent_reads)
    reading = {
        name for name, job in front.get("jobs", {}).items() if "SHEPHERD_ALLOWED_USERS" in json.dumps(job)
    }
    assert reading == MEMBER_JOBS.get(path.stem, set()), path.stem
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(
        {key: value for key, value in front.items() if key != "jobs"}
    )
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(jobs["agent"])
    lock = (WORKFLOWS_DIR / f"{path.stem}.lock.yml").read_text()
    assert not any(key in lock for key in RETIRED_SAFE_KEYS) and "RESOURCES.md" not in lock
    assert "shepherd.py" not in lock and ("pr_maintenance.py" in lock) == (path.stem in (AGENT, MAINTAIN)), (
        path.stem
    )
    assert "secrets.SAFE_API_KEY" not in lock
    assert not [name for name in RETIRED_OUTPUTS if name in lock], path.stem
    if path.stem not in (RELEASE, UPGRADE):
        ran = set(
            re.findall(r"harness/automations/shepherd/(scripts/[\w/.-]+\.(?:py|sh))\b", json.dumps(jobs))
        )
        assert ran == SCRIPTS.get(path.stem, set()), path.stem
    assert "DEPLOY_KEY" not in lock and "GIT_SSH_COMMAND" not in lock and "shepherd-push" not in lock


def test_primus_safe_is_read_through_its_mcp_server_with_its_reading_tools_alone():
    text = (SOURCE_DIR / SAFE_MCP).read_text()
    front, body = text.removeprefix("---\n").split("\n---\n", 1)
    shared = yaml.safe_load(front)
    assert set(shared) == {"mcp-servers", "steps"}
    (write,) = shared["steps"]
    assert write["name"] == WRITE_SAFE_CA and write["env"] == SAFE_CA
    server = shared["mcp-servers"]["primus-safe"]
    assert server == {
        "type": "http",
        "url": "https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp",
        "required": False,
        "headers": {"Authorization": "Bearer ${{ secrets.SHEPHERD_SAFE_API_KEY }}"},
        "ca-cert-file": SAFE_CA_FILE,
        "allowed": SAFE_READS,
    }
    for tool in server["allowed"]:
        assert not re.search(r"create|delete|update|patch|stop|scale|exec|submit", tool), tool
    assert "workload_get" not in server["allowed"]
    assert re.findall(r"^## (.+)$", body, re.M) == ["Primus-SaFE", "Resource configuration"]
    assert "launch" not in body and "cancel" not in body
    assert "SaFE could not be read" in body
    assert "`displayName` is exactly `shepherd-<run id>-<attempt>`" in body
    runner = resources()["runner"]
    assert runner["url"] == "https://global.primus-safe.amd.com"
    assert set(runner) == {"url", "max_concurrent", "allowed_workspaces", "defaults", "limits"}
    assert set(runner["defaults"]) == set(runner["limits"]) == set(RESOURCE_FIELDS)
    assert runner["defaults"] == {
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    }
    for size, (low, high) in {"cpu": (4, 32), "timeout_minutes": (30, 360)}.items():
        assert runner["limits"][size] == {"min": low, "max": high}, size
    assert runner["max_concurrent"] == 32
    assert runner["allowed_workspaces"] == ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"]
    for path in SOURCES:
        own, _ = read_workflow_source(path.stem)
        assert (SAFE_MCP in own["imports"]) == (path.stem in (AGENT, DIAGNOSE_STOPS)), path.stem
        network = own.get("network", {})
        assert "primus-safe" not in json.dumps(network.get("allowed", [])), path.stem
        blocked = ["global.primus-safe.amd.com"] if path.stem in (AGENT, DIAGNOSE_STOPS) else None
        assert network.get("blocked") == blocked, path.stem
        assert "mcp-servers" not in own, path.stem
    for name in (AGENT, DIAGNOSE_STOPS):
        lock = (WORKFLOWS_DIR / f"{name}.lock.yml").read_text()
        manifest = json.loads(lock.split("# gh-aw-manifest: ", 1)[1].split("\n", 1)[0])
        (listed,) = [server for server in manifest["mcp_servers"] if server["name"] == "primus-safe"]
        assert sorted(listed["tools"]) == sorted(SAFE_READS)
        assert f'"Authorization": "Bearer \\${{{SAFE_SECRET}}}"' in lock
        assert "global.primus-safe.amd.com" in blocked_domains(lock), name
        names = [step.get("name") for step in compiled(name)["jobs"]["agent"]["steps"]]
        assert names.index(WRITE_SAFE_CA) < names.index("Start MCP Gateway"), name
        assert '"caCertFile": "\\${RUNNER_TEMP}/shepherd-safe-ca.pem"' in lock, name
        _, prompt = load_resolved_workflow(name)
        assert prompt.count("\n## Resource configuration\n") == 1, name
        assert "gpu-runner" not in prompt and "workload_get" not in prompt, name
    _, diagnosis = source(DIAGNOSE_STOPS)
    assert "launch_safe_campaign" not in diagnosis and "cancel_safe_workload" not in diagnosis


SAFE_CA_PEM = "-----BEGIN CERTIFICATE-----\nMIIBsafe\n-----END CERTIFICATE-----"
RUNNER_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"


@pytest.mark.parametrize("name", [AGENT, DIAGNOSE_STOPS])
@pytest.mark.parametrize("ca", [SAFE_CA_PEM, ""], ids=["secret-ca", "runner-ca-roots-alone"])
def test_the_mcp_gateway_trusts_safe_with_the_ca_secret_or_else_the_runners_ca_roots(tmp_path, name, ca):
    (write,) = [
        step for step in compiled(name)["jobs"]["agent"]["steps"] if step.get("name") == WRITE_SAFE_CA
    ]
    certificates = {}
    for role, constraint in (("leaf", "CA:FALSE"), ("root", "CA:TRUE")):
        certificates[role] = tmp_path / f"{role}.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes"]
            + ["-keyout", str(tmp_path / f"{role}.key"), "-subj", f"/CN={role}", "-days", "1"]
            + ["-addext", f"basicConstraints=critical,{constraint}", "-out", str(certificates[role])],
            check=True,
            capture_output=True,
        )
    bundle = tmp_path / "bundle.crt"
    bundle.write_text(certificates["leaf"].read_text() + certificates["root"].read_text())
    assert RUNNER_BUNDLE in write["run"]
    run = write["run"].replace(RUNNER_BUNDLE, str(bundle))
    env = {"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), "SHEPHERD_SAFE_CA": ca}
    subprocess.run(["bash", "-e", "-o", "pipefail", "-c", run], env=env, check=True)
    trusted = f"{ca}\n" if ca else certificates["root"].read_text()
    assert (tmp_path / "shepherd-safe-ca.pem").read_text() == trusted


def test_safes_ca_and_host_keys_are_read_from_secrets_alone():
    workflows = [*SOURCE_DIR.rglob("*.md"), *WORKFLOWS_DIR.glob("*.y*ml")]
    reads = {
        read
        for path in workflows
        for read in re.findall(r"\b(\w+)\.(SHEPHERD_SAFE_(?:CA|KNOWN_HOSTS))\b", path.read_text())
    }
    assert reads == {("secrets", "SHEPHERD_SAFE_CA"), ("secrets", "SHEPHERD_SAFE_KNOWN_HOSTS")}


def blocked_domains(lock):
    return json.loads(lock.split('\\"blockDomains\\":', 1)[1].split("]", 1)[0].replace('\\"', '"') + "]")


def test_the_shepherd_starts_pods_by_dispatching_run_on_safe_and_cancels_none():
    front, _ = load_resolved_workflow(AGENT)
    outputs = front["safe-outputs"]
    assert outputs["dispatch-workflow"] == {
        "workflows": [RUN_ON_SAFE_WORKFLOW],
        "target-ref": "main",
        "max": 32,
    }
    jobs = compiled(AGENT)["jobs"]
    assert not [name for name, job in jobs.items() if name != "agent" and "SAFE_API_KEY" in json.dumps(job)]
    config = next(
        json.loads(step["env"]["GH_AW_SAFE_OUTPUTS_CONFIG"])
        for step in jobs["agent"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_CONFIG" in step.get("env", {})
    )
    dispatch = config["dispatch_workflow"]
    assert dispatch["max"] == 32 and dispatch["workflows"] == [RUN_ON_SAFE_WORKFLOW]
    assert dispatch["workflow_files"] == {RUN_ON_SAFE_WORKFLOW: ".yml"}
    lock = (WORKFLOWS_DIR / f"{AGENT}.lock.yml").read_text()
    tool = lock.split('"name": "run_on_safe"', 1)[0].rsplit('"inputSchema": ', 1)[1]
    assert '"additionalProperties": false' in tool
    assert re.search(r'"task": \{[^}]*"enum": \[\s*"%s"\s*\]' % PLAYBOOK, tool)
    inputs = yaml.safe_load((WORKFLOWS_DIR / f"{RUN_ON_SAFE_WORKFLOW}.yml").read_text())[True][
        "workflow_dispatch"
    ]["inputs"]
    for name in inputs:
        assert f'"{name}"' in tool, name


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_locks_workflow_dispatch_holds_its_inputs_only(path):
    dispatch = compiled(path.stem)[True]["workflow_dispatch"]
    assert dispatch is None or set(dispatch) <= {"inputs"}, dispatch


GITHUB_SCRIPT = """
const fs = require("fs");
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const pulls = JSON.parse(process.env.PULLS);
const said = [];
let failed = false;
const core = {
  setFailed: text => { failed = true; said.push(String(text)); },
  error: text => said.push(String(text)),
  warning: text => said.push(String(text)),
  info: () => {},
};
const github = { rest: { pulls: { get: async ({ owner, repo, pull_number }) => {
  const pull = owner === "r" && repo === "r" ? pulls[pull_number] : undefined;
  if (pull === "broken") throw Object.assign(new Error("Server Error"), { status: 500 });
  if (!pull) throw Object.assign(new Error("Not Found"), { status: 404 });
  return { data: pull };
} } } };
const context = { repo: { owner: "r", repo: "r" } };
new AsyncFunction("require", "github", "context", "core", fs.readFileSync(process.argv[1], "utf8"))(
  require, github, context, core,
).then(() => process.stdout.write(JSON.stringify({ failed, said })),
       () => process.stdout.write(JSON.stringify({ failed: true, said: ["threw"] })));
"""


def pull_request(branch, repository="r/r", labels=("ci:gpu", "shepherd-pr"), author=APP):
    return {
        "user": {"login": author},
        "labels": [{"name": name} for name in labels],
        "head": {"ref": branch, "repo": {"full_name": repository}},
        "base": {"repo": {"full_name": "r/r"}},
    }


@pytest.mark.skipif(not shutil.which("node"), reason="actions/github-script runs on Node")
def test_a_pass_dispatches_and_comments_for_its_own_request_alone_or_writes_nothing(tmp_path):
    mine, _ = read_workflow_source(AGENT)
    (guard,) = mine["safe-outputs"]["steps"]
    assert guard["uses"] == "actions/github-script@v9.0.0" and "${{" not in guard["with"]["script"]
    assert set(guard["with"]) == {"script"}
    assert guard["env"] == {
        "ISSUE": "${{ %s }}" % ISSUE,
        "AGENT_OUTPUT": "${{ steps.setup-agent-output-env.outputs.GH_AW_AGENT_OUTPUT }}",
    }
    assert mine["safe-outputs"]["add-comment"]["target"] == "*"
    steps = load_compiled_lock(AGENT)["jobs"]["safe_outputs"]["steps"]
    order = [step.get("id") or step.get("name") for step in steps]
    assert (
        order.index("setup-agent-output-env")
        < order.index(guard["name"])
        < order.index("process_safe_outputs")
    )
    assert (
        "if" not in steps[order.index(guard["name"])]
        and "if" not in steps[order.index("process_safe_outputs")]
    )
    assert (
        steps[order.index("process_safe_outputs")]["env"]["GH_AW_AGENT_OUTPUT"]
        == guard["env"]["AGENT_OUTPUT"]
    )

    script = tmp_path / "guard.js"
    script.write_text(guard["with"]["script"])
    pulls = {
        7: pull_request("shepherd/120-gemm-n2304-k1536"),
        8: pull_request("shepherd/121-gemm"),
        9: pull_request("shepherd/120-gemm", repository="fork/r"),
        10: pull_request("shepherd/1200-gemm"),
        11: "broken",
        12: pull_request("shepherd/120-gemm", labels=("ci:gpu",)),
        13: pull_request("shepherd/120-gemm", author="member"),
        14: pull_request("shepherd/120-gemm", repository=None),
    }

    def run(items, issue="120", raw=None, path=None):
        output = tmp_path / "agent_output.json"
        output.write_text(raw if raw is not None else json.dumps({"items": items}))
        given = {
            "PATH": os.environ["PATH"],
            "ISSUE": issue,
            "AGENT_OUTPUT": str(output) if path is None else path,
            "PULLS": json.dumps(pulls),
        }
        ran = subprocess.run(
            ["node", "-e", GITHUB_SCRIPT, str(script)], env=given, capture_output=True, text=True, check=True
        )
        return json.loads(ran.stdout)

    def refused(items, **given):
        return run(items, **given)["failed"]

    inputs = {"issue": "120", "task": PLAYBOOK, "workspace": "w", "payload": "{}"}
    dispatch = {"type": "dispatch_workflow", "workflow_name": RUN_ON_SAFE_WORKFLOW, "inputs": inputs}
    label = {"type": "replace_label", "item_number": 120, "label_to_add": "shepherd:running"}
    comment = {"type": "add_comment", "item_number": "120", "body": "Started.", "temporary_id": "aw_nUk9pnLL"}
    assert not refused(
        [label, comment, {**dispatch, "ref": "refs/heads/main"}, {"type": "noop", "message": "x"}]
    )
    assert not refused([{**dispatch, "inputs": {**inputs, "issue": 120}}, {**comment, "item_number": 120}])
    for alias in (
        "item_number",
        "issue_number",
        "pr-number",
        "pull_request_number",
        "pr_number",
        "pr",
        "pull_number",
    ):
        assert not refused([{"type": "add_comment", "body": "Round 2.", alias: 7}]), alias
    for form in ("7", "#7"):
        assert not refused([{"type": "add_comment", "body": "Round 2.", "item_number": form}]), form
    assert not refused([{**comment, "issue_number": None}])
    assert not refused([])
    assert not refused([], path="")
    for raw in ("", "{not json", '{"items": {}}', "[]", "null"):
        assert refused([], raw=raw), raw
    assert refused([], path=str(tmp_path / "missing.json"))

    for issue in ("121", 121, "0120", " 120", "120 ", "#120", "#aw_abc", "120abc", 120.5, True, "", None):
        assert refused([{**dispatch, "inputs": {**inputs, "issue": issue}}]), issue
    assert refused([{**dispatch, "inputs": {key: value for key, value in inputs.items() if key != "issue"}}])
    assert refused([{**dispatch, "inputs": {**inputs, "Issue": "121"}}])
    assert refused([{**dispatch, "inputs": [inputs]}])
    assert refused([{**dispatch, "inputs": json.dumps(inputs)}])

    for number in (
        121,
        "121",
        8,
        9,
        10,
        12,
        13,
        14,
        404,
        "7 ",
        "r/r#7",
        "7abc",
        0,
        -7,
        7.5,
        "#aw_abc12",
        True,
    ):
        assert refused([{**comment, "item_number": number}]), number
    assert refused([{key: value for key, value in comment.items() if key != "item_number"}])
    for alias in ("issue_number", "pull_request_number", "pr", "pr-number"):
        assert refused([{**comment, alias: 7}]), alias
    for key in ("comment_id", "commentId", "comment-id"):
        assert refused([{**comment, key: 5}]), key
        assert refused([{**comment, key: "5"}]), key
    assert refused([{**comment, "item_number": 11}])

    push = {
        "type": "push_to_pull_request_branch",
        "branch": "shepherd/120-gemm-n2304-k1536",
        "pull_request_number": 7,
        "repo": "r/r",
        "message": "Round 2 of gemm-n2304-k1536.",
    }
    labels = {"type": "add_labels", "labels": ["ci:gpu"], "item_number": 7}
    opened = {
        "type": "create_pull_request",
        "branch": "shepherd/120-gemm-n2304-k1536",
        "title": "t",
        "body": "b",
    }
    assert not refused([push, labels, opened])
    for alias in ("pullRequestNumber", "target", "pr_number", "pull_number", "item_number", "pr"):
        bare = {key: value for key, value in push.items() if key != "pull_request_number"}
        assert not refused([{**bare, alias: "#7"}]), alias
    for alias in ("issue_number", "pr_number", "pull_number"):
        assert not refused([{"type": "add_labels", "labels": ["ci:gpu"], alias: 7}]), alias
    for number in (8, 120, 12, 13, None, "7 "):
        assert refused([{**push, "pull_request_number": number}]), number
        assert refused([{**labels, "item_number": number}]), number
    assert refused([{**push, "item_number": 8}])
    assert refused([{**labels, "issue_number": 8}])
    for branch in (
        "shepherd/121-gemm",
        "shepherd/1200-gemm",
        "shepherd/120-",
        " shepherd/120-gemm",
        "main",
        None,
    ):
        assert refused([{**opened, "branch": branch}]), branch

    assert refused([label, comment, {**dispatch, "inputs": {**inputs, "issue": "121"}}])
    for issue in ("", "0", "abc", "120 "):
        assert refused([comment], issue=issue), issue
    said = run(
        [{**comment, "item_number": "121\n::error::forged"}, {**dispatch, "inputs": {"issue": "::x::"}}]
    )
    assert said["failed"] and not any("forged" in line or "::x::" in line for line in said["said"])


def test_the_output_style_is_one_shared_fragment_and_every_commenting_agent_has_its_own_format():
    text = (SOURCE_DIR / "shared/output-style.md").read_text()
    assert text.startswith("## Output style\n") and "## Output format" in text
    assert "inline as `[label](url)`" in text and "`[label][id]`" in text and "raw HTML `<table>`" in text
    assert not (SOURCE_DIR / "shared/comments-style.md").exists()
    commenting = [path.stem for path in REQUESTS if "add-comment" in source(path.stem)[0]["safe-outputs"]]
    assert set(commenting) == {AGENT, DIAGNOSE_STOPS}
    for name in commenting:
        front, prompt = source(name)
        assert STYLE in front["imports"], "whoever comments has the style"
        assert front["safe-outputs"]["add-comment"]["footer"] is False
        assert front["safe-outputs"]["add-comment"].get("replace-older-comments", False) is (name == AGENT)
        assert prompt.count("\n## Output format\n") == 1
        assert prompt.index("\n## Output format\n") < prompt.index("\n## Never\n")
        assert "Comment style" not in prompt
        assert "## Output style" in prompt_of(name)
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
    assert [row[0].strip("`") for row in rows] == [PLAYBOOK, DIAGNOSE_STOPS, ORDINARY]
    routed = {row[0].strip("`"): row[3].strip("`") for row in rows if "playbooks/" in row[3]}
    pages = {path.stem for path in PLAYBOOKS.glob("*.md")} - {"example-playbook", PR_PLAYBOOK}
    assert set(routed) == pages and routed[PLAYBOOK] == ROUTE
    assert routed[ORDINARY] == f"harness/automations/shepherd/playbooks/{ORDINARY}.md"
    assert all(row[1] for row in rows) and all(row[2] for row in rows[:-1])
    assert (
        "1. The text asks for a playbook's work" in table and "2. It asks why the shepherd stopped" in table
    )
    for name in sorted(pages | {"example-playbook"}):
        text = page(name)
        assert text.startswith("# ") and "${{" not in text and "\n---\n" not in text, name
        for section in ("Output format", "Never"):
            assert text.count(f"\n## {section}\n") == 1, f"{name}: {section}"
        assert "\n## Who instructs you\n" not in text, "the shepherd's prompt says it once"
        if name == ORDINARY:
            assert "\n## Task configuration\n" not in text, "an ordinary task has no limits of its own"
            continue
        assert text.index("\n## Task configuration\n") < text.index("\n## Output format\n")
        configuration = text.split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
        assert "limits" in json.loads(configuration.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert "Write `Playbook: <name>`" in prompt and "in this same run" in prompt
    assert "read the line and classify nothing" in prompt and "Read no other playbook's page" in prompt
    assert "the line `Playbook: <name>`" in prompt
    assert not list(WORKFLOWS_DIR.glob("*playbook*")) and not (SHEPHERD / "playbook.example.md").exists()


def test_the_shepherd_is_the_members_entry_and_the_one_agent_of_a_request():
    front, prompt = source(AGENT)
    on = front[True]
    assert "roles" not in on and on["bots"] == [APP]
    assert on["github-app"] == {
        "client-id": "${{ vars.SHEPHERD_APP_ID }}",
        "private-key": "${{ secrets.SHEPHERD_APP_PRIVATE_KEY }}",
    }
    outputs = front["safe-outputs"]
    assert outputs["add-comment"]["target"] == "*"
    assert outputs["replace-label"]["target"] == f"${{{{ {ISSUE} }}}}"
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
        "steps",
    } == {
        "add-comment",
        "replace-label",
        "create-pull-request",
        "push-to-pull-request-branch",
        "add-labels",
        "dispatch-workflow",
    }
    lock = compiled(AGENT)
    assert lock[True]["issues"]["types"] == ["labeled"] and lock["run-name"] == front["run-name"]
    assert "GH_AW_REQUIRED_ROLES: admin,maintainer,write" in yaml.safe_dump(lock["jobs"]["pre_activation"])
    assert "replace_label" in prompt and "dispatch_workflow" not in prompt
    kernels = " ".join(page().split())
    assert "Request `shepherd:running` before you start a campaign" in kernels
    for rule in (
        "Before the pass's first `run_on_safe` call, call `add_comment` once",
        "give every `run_on_safe` call `depends-on` with that comment's `output_id`",
        "the label's and the comment's `output_id`s",
        "Never put a `run_on_safe` `output_id` in any `depends-on`",
        "A campaign this pass will dispatch is `planned`, with `—` in `Track`",
        "the first cell of every row is the target's exact `schema` path in backticks",
        "in the `Kernel` table of a later round too",
        "Every target of every run this pass dispatches has its own row",
        "each of them has `run:<slug>` in its own backticks after the path",
        "the `slug` of the payload of the run that carries its target",
        "the rows of one run have the same tag, and the rows of different runs different tags",
        "keep each row's `Track` links as they are",
        "When the request's progress comment is missing, restore it",
    ):
        assert rule in kernels, rule
    assert "has `queued` and `—`" not in kernels and "that label's `output_id` in `depends-on`" not in kernels
    assert "Track: [<run id>]" not in kernels and "aklr-shepherd-track" not in kernels
    assert "Two targets of one schema never go into different runs" not in kernels
    assert "From `shepherd`, on a pass a label started. Always" in prompt
    assert "Remove trigger label" not in (WORKFLOWS_DIR / f"{AGENT}.lock.yml").read_text()
    assert '\\"max_links\\":256' in (WORKFLOWS_DIR / f"{AGENT}.lock.yml").read_text()
    assert "foreman" not in prompt and MAINTAIN not in prompt


def test_the_only_comments_on_a_request_are_the_ones_the_shepherds_app_writes():
    front, _ = source(AGENT)
    assert front[True]["status-comment"] is False
    for path in SOURCES:
        assert (
            "Add comment with workflow run link" not in (WORKFLOWS_DIR / f"{path.stem}.lock.yml").read_text()
        )


def test_the_shepherds_lock_takes_a_pull_request_only_through_its_pull_request_job():
    lock = load_compiled_lock(AGENT)
    jobs = lock["jobs"]
    assert lock[True]["issue_comment"] == {"types": ["created"]}
    assert set(lock[True]["workflow_dispatch"]["inputs"]) == {
        "aw_context",
        "item_number",
        "running_issue",
        "pr",
    }
    route = jobs[ROUTE_JOB]
    assert route["needs"] == "pre_activation"
    assert "github.event.comment.author_association" in jobs["pre_activation"]["if"]
    assert "GH_AW_REQUIRED_ROLES: admin,maintainer,write" in yaml.safe_dump(jobs["pre_activation"])
    condition = " ".join(route["if"].split())
    assert condition == f"needs.pre_activation.outputs.activated == 'true' && ({PR_COMMAND})"
    assert route["runs-on"] == "aklr-shepherd"
    assert route["environment"] == {"name": "shepherd", "deployment": False}
    assert set(route["permissions"].values()) == {"read"}
    steps = {
        step.get("id") or step.get("name") or step["uses"].split("@")[0]: step for step in route["steps"]
    }
    order = list(steps)
    assert steps["pr_route"]["if"] == (
        "github.ref == 'refs/heads/main' && (github.event_name == 'issue_comment' || github.event.inputs.pr)"
    )
    assert steps["pr_route"]["run"] == 'echo "should_route_pr=true" >> "$GITHUB_OUTPUT"'
    for name in ("Start from an empty workspace", "actions/checkout", "enter"):
        assert steps[name]["if"] == "steps.pr_route.outputs.should_route_pr == 'true'", name
    assert [name for name, step in steps.items() if "if" not in step] == ["ghes-host-config"]
    assert steps["actions/checkout"]["with"] == {"ref": "main", "persist-credentials": False}
    assert (
        order.index("pr_route")
        < order.index("Start from an empty workspace")
        < order.index("actions/checkout")
        < order.index("enter")
    )
    enter, app, start = steps["enter"], steps["app"], steps[f"Start {MAINTAIN}"]
    assert enter["env"]["MEMBERS"] == "${{ vars.SHEPHERD_ALLOWED_USERS }}"
    assert '--actor "$GITHUB_TRIGGERING_ACTOR"' in enter["run"] and '--members "$MEMBERS"' in enter["run"]
    assert order.index("enter") < order.index("app") < order.index(f"Start {MAINTAIN}")
    assert start["if"] == "steps.enter.outputs.due == 'true'"
    assert app["if"] == "steps.enter.outputs.due == 'true' || steps.fan_out.outputs.due == 'true'"
    assert {key: value for key, value in app["with"].items() if key.startswith("permission-")} == {
        "permission-actions": "write"
    }
    assert start["env"]["GH_TOKEN"] == "${{ steps.app.outputs.token }}"
    assert f"gh workflow run {MAINTAIN}.lock.yml" in start["run"] and "--ref main" in start["run"]
    assert "${{" not in start["run"]
    activation = " ".join(jobs["activation"]["if"].split())
    assert ROUTE_JOB in jobs["activation"]["needs"] and "cancelled()" not in activation
    assert "cancelled()" not in jobs["agent"]["if"] and jobs["agent"]["needs"] == "activation"
    assert "github.event_name != 'issue_comment' && !github.event.inputs.pr" in activation
    for name in ("agent", "detection", "safe_outputs", "push_repo_memory"):
        needs = jobs[name]["needs"]
        assert ROUTE_JOB not in ([needs] if isinstance(needs, str) else needs), name
    assert [name for name, job in jobs.items() if MAINTENANCE_CLI in json.dumps(job)] == [ROUTE_JOB]
    assert [name for name, job in jobs.items() if f"{MAINTAIN}.lock.yml" in json.dumps(job)] == [ROUTE_JOB]
    maintain = load_compiled_lock(MAINTAIN)
    assert set(maintain[True]) == {"workflow_dispatch"}
    inputs = maintain[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"aw_context", "pr", "comment_id"} and inputs["pr"]["required"] is True
    assert maintain["jobs"]["gate"]["if"] == "github.ref == 'refs/heads/main'"


def test_the_pull_request_playbook_is_read_by_maintenance_alone_and_routed_by_no_agent():
    _, prompt = source(AGENT)
    assert PR_PLAYBOOK not in prompt and "playbooks/maintain-pull-requests.md" not in page()
    _, maintenance = read_workflow_source(MAINTAIN)
    assert f"harness/automations/shepherd/playbooks/{PR_PLAYBOOK}.md" in maintenance
    text = page(PR_PLAYBOOK)
    assert text.startswith("# ") and "${{" not in text and "\n---\n" not in text
    assert text.count("\n## Never\n") == 1


def test_the_pull_request_gates_admit_the_bot_that_starts_them_and_no_other():
    for name, bots in {AGENT: [APP], MAINTAIN: [APP]}.items():
        front, _ = read_workflow_source(name)
        assert front[True]["bots"] == bots, name


def test_a_pass_over_every_running_request_is_asked_for_by_hand_and_no_periodic_scan_starts_one():
    front, prompt = source(AGENT)
    on = front[True]
    assert "schedule" not in on and "skip-if-no-match" not in on
    assert (
        "steps" not in on
        and "permissions" not in on
        and "${{" not in json.dumps({key: value for key, value in on.items() if key != "github-app"})
    )
    assert "pre-activation" not in front["jobs"]
    route = front["jobs"][ROUTE_JOB]
    steps = {step.get("id") or step.get("name"): step for step in route["steps"]}
    fan_out = " ".join(steps["fan_out"]["if"].split())
    assert fan_out == (
        "github.ref == 'refs/heads/main' && github.event_name == 'workflow_dispatch' && !inputs.resume_issue && "
        "!github.event.inputs.item_number && !github.event.inputs.running_issue && !github.event.inputs.pr"
    )
    assert route["permissions"] == {"contents": "read", "issues": "read", "pull-requests": "read"}
    assert steps["app"]["if"] == "steps.enter.outputs.due == 'true' || steps.fan_out.outputs.due == 'true'"
    assert steps["app"]["with"]["permission-actions"] == "write"
    start = steps["Start a pass for each running request"]
    assert start["if"] == "steps.fan_out.outputs.due == 'true'"
    assert start["env"] == {"GH_TOKEN": "${{ github.token }}", "APP_TOKEN": "${{ steps.app.outputs.token }}"}
    assert "labels=shepherd:running&state=all" in start["run"] and "--paginate" in start["run"]
    assert "select(.pull_request == null)" in start["run"]
    assert 'gh workflow run shepherd.lock.yml --repo "$GITHUB_REPOSITORY" --ref main' in start["run"]
    assert '-f running_issue="$issue"' in start["run"] and "item_number" not in start["run"]
    jobs = compiled(AGENT)["jobs"]
    assert "github.event.comment.author_association" in jobs["pre_activation"]["if"]
    assert "running_issue" in jobs["activation"]["if"] and "fan_out" not in jobs["activation"]["if"]
    requests = " ".join(prompt.split("\n## The request\n", 1)[0].split())
    assert "`running`, when it is not `null`, is the issue of a running request" in requests
    assert "Either issue is a request that already runs" in requests and "never a new one" in requests
    callers = [
        path
        for path in WORKFLOWS_DIR.glob("*.yml")
        if f"uses: ./.github/workflows/{AGENT}.lock.yml" in path.read_text()
    ]
    assert [path.name for path in callers] == [f"{WAKE_WORKFLOW}.yml"]
    assert "schedule" not in shepherd_wake()[True]
    assert "schedule" not in compiled(AGENT)[True]
    steps = {step.get("name"): step for step in jobs["agent"]["steps"]}
    names = list(steps)
    assert names.index(RESULTS) < names.index("Execute Claude Code CLI")
    assert steps[RESULTS]["if"] == (
        "github.event_name != 'issue_comment' && !github.event.inputs.pr && "
        "(github.event_name != 'issues' || contains(join(github.event.issue.labels.*.name, ','), 'shepherd:'))"
    )
    assert ROUTE in steps[RESULTS]["run"]
    assert "A pass a label started on a new request has no such folder" in " ".join(page().split())


def test_a_wake_calls_a_pass_over_the_one_request_it_names():
    front, prompt = source(AGENT)
    inputs = front[True]["workflow_call"]["inputs"]
    assert tuple(inputs) == RESUME_INPUTS
    assert all(spec["type"] == "string" and spec["required"] is False for spec in inputs.values())
    lock = compiled(AGENT)
    assert set(lock[True]["workflow_call"]["inputs"]) == {"aw_context", *RESUME_INPUTS}
    assert "inputs.resume_issue != ''" in front["if"]
    assert "inputs.resume_issue != ''" in " ".join(lock["jobs"]["activation"]["if"].split())
    assert f"`{WAKE_FILE}`" in prompt and "`resume`" in prompt
    requests = " ".join(prompt.split("\n## The request\n", 1)[0].split())
    assert "the one request a wake resumed" in requests and "never a new one" in requests
    assert "read the line and classify nothing" in prompt and "a pass a wake started" in " ".join(
        prompt.split()
    )
    callers = set(
        re.findall(r"GH_AW_CALLER_WORKFLOW_ID: (.+)", (WORKFLOWS_DIR / f"{AGENT}.lock.yml").read_text())
    )
    assert callers == {'"${{ github.repository }}/shepherd"'}
    assert front["safe-outputs"]["add-comment"]["replace-older-comments"] is True


def run_wake_step(tmp_path, **given):
    (step,) = [step for step in compiled(AGENT)["jobs"]["agent"]["steps"] if step.get("name") == WAKE_STEP]
    env = {name: "" for name in step["env"] if name.startswith(("RESUME_", "RUNNING_"))} | given
    script = step["run"].replace("/tmp/gh-aw/agent", str(tmp_path))
    done = subprocess.run(
        ["bash", "-e", "-c", script], env={"PATH": os.environ["PATH"], **env}, capture_output=True
    )
    wake = tmp_path / "shepherd-wake.json"
    return done.returncode, json.loads(wake.read_text()) if wake.exists() else None


def test_the_wake_step_hands_the_agent_the_wake_it_resumes(tmp_path):
    (step,) = [step for step in source(AGENT)[0]["steps"] if step.get("name") == WAKE_STEP]
    (built,) = [step for step in compiled(AGENT)["jobs"]["agent"]["steps"] if step.get("name") == WAKE_STEP]
    assert built["env"].items() >= step["env"].items()
    assert step["env"] == {
        "RUNNING_ISSUE": "${{ inputs.running_issue }}",
        "RESUME_ISSUE": "${{ inputs.resume_issue }}",
        "RESUME_RUN_ID": "${{ inputs.resume_run_id }}",
        "RESUME_ATTEMPT": "${{ inputs.resume_attempt }}",
    }
    names = [step.get("name") for step in compiled(AGENT)["jobs"]["agent"]["steps"]]
    assert names.index(WAKE_STEP) < names.index("Execute Claude Code CLI")
    assert run_wake_step(tmp_path / "label") == (0, {"resume": None, "running": None})
    assert run_wake_step(tmp_path / "running", RUNNING_ISSUE="141") == (0, {"resume": None, "running": 141})
    assert run_wake_step(tmp_path / "glob", RUNNING_ISSUE="*")[0] != 0
    woken = {"RESUME_ISSUE": "141", "RESUME_RUN_ID": "48996245985", "RESUME_ATTEMPT": "2"}
    assert run_wake_step(tmp_path / "woken", **woken) == (
        0,
        {"resume": {"issue": 141, "run_id": "48996245985", "attempt": 2}, "running": None},
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"RESUME_ISSUE": "141; true"},
        {"RESUME_RUN_ID": ""},
        {"RESUME_RUN_ID": "0123"},
        {"RESUME_ATTEMPT": "0"},
        {"RESUME_ATTEMPT": ""},
    ],
    ids=["issue", "no-run", "padded-run", "attempt", "no-attempt"],
)
def test_a_wake_that_names_its_request_badly_fails_the_pass_before_the_agent_reads_it(tmp_path, wrong):
    woken = {"RESUME_ISSUE": "141", "RESUME_RUN_ID": "48996245985", "RESUME_ATTEMPT": "1"}
    code, wake = run_wake_step(tmp_path, **(woken | wrong))
    assert code != 0 and wake is None


@pytest.mark.parametrize("publication", ["create-pull-request", "push-to-pull-request-branch"])
def test_shepherd_excludes_the_protected_runtime_from_publication(publication):
    output = source(AGENT)[0]["safe-outputs"][publication]
    assert output["allow-full-history-fetch"] is True
    assert "aklr/core/runtime" in output.get("excluded-files", [])


def test_the_kernel_playbook_starts_campaigns_and_delivers_through_the_shepherds_safe_outputs():
    front, prompt = source(AGENT)[0], page()
    outputs = front["safe-outputs"]
    assert outputs["create-pull-request"]["draft"] is True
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
    assert "/tmp/gh-aw/agent/shepherd-campaigns" in prompt and "`run_on_safe`" in prompt
    assert "launch_safe_campaign" not in prompt and "dispatch_workflow" not in prompt
    assert "shepherd/<issue>-<slug>" in prompt and "push_to_pull_request_branch" in prompt
    assert "`workload_name` (`shepherd-<run id>-<attempt>`)" in prompt and "ambiguous match" in prompt
    pods = " ".join(prompt.split("\n### Match runs and pods\n", 1)[1].split("\n## ", 1)[0].split())
    first, fallback = (
        pods.index("1. The index's `workload_id` and `workspace`"),
        pods.index("2. ", pods.index("1. The index's")),
    )
    assert first < fallback and "`Track` cell" in pods[fallback:]
    assert "never by asking SaFE" in pods and "never from a job's log" in pods
    assert "Never link by a workload id recorded for an older attempt" in pods
    assert "Keep both links of a matched run" in pods
    assert "Create SaFE workload" not in prompt and "JSON line" not in prompt
    track = "[pod](https://global.primus-safe.amd.com/training/detail?id=<workload id>)"
    assert track in prompt and "rewrites the comment with them, even when nothing else changed" in " ".join(
        prompt.split()
    )
    assert "never write a placeholder" in prompt and "actions/workflows/" not in prompt
    for named in ("`workspace`", "`limits`", "`defaults`"):
        assert named in prompt, named
    _, agent_prompt = source(AGENT)
    assert "harvest" in " ".join(prompt.split())
    assert "`complete` (`false` when GitHub listed fewer runs" in prompt and "`incomplete`" in prompt
    assert "`complete` is `false`" in prompt
    assert "32 `run_on_safe` calls" in agent_prompt
    assert "dispatches the workflow `run-on-safe` on `main`" in " ".join((agent_prompt + prompt).split())
    safe = resources()["runner"]["url"].removeprefix("https://")
    assert front["safe-outputs"]["allowed-domains"] == [safe]
    allowed = [
        step["env"]["GH_AW_ALLOWED_DOMAINS"].split(",")
        for step in compiled(AGENT)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_ALLOWED_DOMAINS" in step.get("env", {})
    ]
    assert allowed and all(safe in domains for domains in allowed)
    assert "`campaigns_per_gpu`, at most\n  `limits.campaigns_per_gpu.max`" in prompt
    assert "`limits.campaigns_per_gpu.default`, unless the text names a number" in prompt
    assert "campaigns_per_pod" not in prompt
    assert "Its arguments are `task` `optimize-and-deliver-kernels`, `issue`,\n   `workspace`" in prompt
    assert '"payload": "{\\"slug\\": ' in prompt and "`targets` has one to four campaigns" in prompt
    assert "`<run id>/<n>/`" in prompt


ISSUE_GROUP = f"format('shepherd-issue-{{0}}', {ISSUE})"


def test_every_run_of_a_request_queues_behind_the_running_one_in_that_requests_group():
    front, _ = source(AGENT)
    group = " ".join(front["concurrency"]["group"].split())
    assert group == (
        "${{ (github.event_name == 'issue_comment' || github.event.inputs.pr) && "
        "format('shepherd-pr-{0}', github.run_id) || "
        "(github.event_name == 'issues' && github.event.label.name != 'shepherd') && "
        "format('shepherd-label-{0}', github.run_id) || "
        f"({ISSUE}) && {ISSUE_GROUP} || format('shepherd-fan-out-{{0}}', github.run_id) }}}}"
    )
    assert compiled(AGENT)["concurrency"] == {
        "group": front["concurrency"]["group"],
        "cancel-in-progress": False,
        "queue": "max",
    }
    jobs = compiled(AGENT)["jobs"]
    assert {name for name, job in jobs.items() if "concurrency" in job} == {"conclusion"}
    diagnosis, _ = source(DIAGNOSE_STOPS)
    assert " ".join(diagnosis["concurrency"]["group"].split()) == (
        "${{ (github.event_name == 'issues' && github.event.label.name == 'shepherd:needs-diagnose' || "
        "inputs.issue) && format('shepherd-issue-{0}', github.event.issue.number || inputs.issue) || "
        "format('diagnose-stops-{0}', github.run_id) }}"
    )
    assert compiled(DIAGNOSE_STOPS)["concurrency"]["queue"] == "max"
    assert compiled(DIAGNOSE_STOPS)["concurrency"]["cancel-in-progress"] is False


@pytest.mark.parametrize(
    ("name", "issue"),
    [(AGENT, ISSUE), (DIAGNOSE_STOPS, "github.event.issue.number || inputs.issue")],
    ids=[AGENT, DIAGNOSE_STOPS],
)
def test_a_run_keeps_only_its_requests_file_so_parallel_requests_never_write_back_each_others(name, issue):
    front, _ = source(name)
    memory = front["tools"]["repo-memory"]
    assert memory["branch-name"] == "memory/shepherd" and memory["file-glob"] == [f"${{{{ {issue} }}}}.md"]
    jobs = compiled(name)["jobs"]
    agent = {step.get("name"): step for step in jobs["agent"]["steps"]}
    names = list(agent)
    assert names.index("Filter repo-memory files (default)") < names.index(
        "Upload repo-memory artifact (default)"
    )
    assert agent["Filter repo-memory files (default)"]["env"]["FILE_GLOB_FILTER"] == f"${{{{ {issue} }}}}.md"
    (push,) = [
        step for step in jobs["push_repo_memory"]["steps"] if "FILE_GLOB_FILTER" in step.get("env", {})
    ]
    assert push["env"]["FILE_GLOB_FILTER"] == f"${{{{ {issue} }}}}.md"


def test_a_pass_checks_its_issue_and_goes_on_over_a_running_request_only_while_it_runs():
    front, _ = source(AGENT)
    job = front["jobs"]["check_request"]
    assert job["needs"] == ["pre_activation"] and job["permissions"] == {"issues": "read"}
    assert " ".join(job["if"].split()) == (
        "needs.pre_activation.outputs.activated == 'true' && github.event_name != 'issue_comment' && "
        "!github.event.inputs.pr && (github.event_name != 'issues' || github.event.label.name == 'shepherd')"
    )
    (step,) = job["steps"]
    script = step["with"]["script"]
    assert step["env"] == {
        "ITEM_NUMBER": "${{ inputs.item_number }}",
        "RUNNING_ISSUE": "${{ inputs.running_issue }}",
        "RESUME_ISSUE": "${{ inputs.resume_issue }}",
    }
    assert "${{" not in script and "/^[1-9][0-9]{0,9}$/" in script and "a run takes one issue" in script
    assert "name === 'RUNNING_ISSUE' || name === 'RESUME_ISSUE'" in script
    assert "!labels.includes('shepherd:running')" in script and "issue.pull_request" in script
    assert job["outputs"] == {"stale": "${{ steps.request.outputs.stale }}"}
    assert "needs.check_request.outputs.stale != 'true'" in " ".join(front["if"].split())
    activation = compiled(AGENT)["jobs"]["activation"]
    assert "check_request" in activation["needs"]
    assert "needs.check_request.outputs.stale != 'true'" in activation["if"]


def test_one_wake_waits_only_behind_a_duplicate_of_itself():
    workflow = shepherd_wake()
    assert workflow["concurrency"] == {
        "group": workflow["run-name"],
        "cancel-in-progress": False,
        "queue": "max",
    }
    assert "issue_comment" not in workflow[True]


def test_a_wake_starts_on_a_campaigns_end_alone_and_on_no_schedule_or_timer():
    workflow = shepherd_wake()
    assert workflow["name"] == WAKE_WORKFLOW and workflow["permissions"] == {}
    assert workflow[True] == {
        "workflow_run": {"workflows": [RUN_ON_SAFE_WORKFLOW], "types": ["completed"], "branches": ["main"]}
    }, "no periodic scan, timer or dispatch starts a wake"
    key = " ".join(workflow["run-name"].split())
    assert key.startswith("shepherd-wake ") and key == " ".join(workflow["concurrency"]["group"].split())
    for named in ("github.event.workflow_run.id", "github.event.workflow_run.run_attempt", "completed"):
        assert named in key, named
    assert "inputs." not in key and "queue_timeout" not in key
    assert set(workflow["jobs"]) == {"preflight", "resume"}
    text = (WORKFLOWS_DIR / f"{WAKE_WORKFLOW}.yml").read_text()
    assert (
        "queue_timeout" not in text
        and "shepherd-queue-timeout" not in text
        and "workflow_dispatch" not in text
    )


def test_preflight_checks_a_campaigns_end_on_main_and_a_wake_never_once_cancelled():
    jobs = shepherd_wake()["jobs"]
    preflight = jobs["preflight"]
    assert "needs" not in preflight
    assert "github.ref == 'refs/heads/main'" in preflight["if"] and "needs." not in preflight["if"]
    assert preflight["runs-on"] == "aklr-shepherd" and "environment" not in preflight
    assert preflight["permissions"] == {"actions": "read", "contents": "read", "issues": "read"}
    empty, checkout, check = preflight["steps"]
    assert empty["name"] == "Start from an empty workspace"
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "main" and checkout["with"]["persist-credentials"] is False
    assert check["id"] == "preflight" and "${{" not in check["run"]
    assert check["env"] == {"PYTHONDONTWRITEBYTECODE": "1", "GH_TOKEN": "${{ github.token }}"}
    assert check["run"].split() == [
        "python3",
        "-I",
        "harness/automations/shepherd/scripts/wake_preflight.py",
        "preflight",
        "--allowed-bot",
        f"'{APP}'",
    ]
    assert (
        re.findall(r"--allowed-bot '([^']+)'", check["run"]) == read_workflow_source(AGENT)[0][True]["bots"]
    )
    assert preflight["outputs"] == {
        name: f"${{{{ steps.preflight.outputs.{name} }}}}"
        for name in ("resume", "issue", "run_id", "attempt")
    }
    assert "needs.preflight.outputs.resume == 'true'" in " ".join(jobs["resume"]["if"].split())


@pytest.fixture
def wake_gate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SHEPHERD / "scripts"))
    import wake_preflight

    event, output = tmp_path / "event", tmp_path / "output"
    event.write_text(json.dumps({"action": "completed", "workflow_run": {"id": 123, "run_attempt": 2}}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "900")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GH_TOKEN", "test")
    run = {
        "head_repository": {"full_name": "org/repo"},
        "head_branch": "main",
        "event": "workflow_dispatch",
        "path": ".github/workflows/run-on-safe.yml",
        "run_attempt": 2,
        "display_title": "campaign #42 abc x2",
    }
    replies = {
        "/actions/runs/123": run,
        "/issues/42": {"labels": [{"name": "shepherd:running"}]},
        "/actions/workflows/shepherd-wake.yml/runs": {"total_count": 0, "workflow_runs": []},
    }

    def request(client, method, path, **kwargs):
        assert method == "GET"
        return replies[urlsplit(path).path]

    monkeypatch.setattr(wake_preflight.github_api.GitHubClient, "request", request)

    def check(actor=APP, permission="read"):
        monkeypatch.setenv("GITHUB_ACTOR", actor)
        replies[f"/collaborators/{actor}/permission"] = {"permission": permission}
        code = wake_preflight.preflight({APP})
        return code, dict(line.split("=", 1) for line in output.read_text().splitlines())

    return replies, check


@pytest.mark.parametrize(
    "actor,permission,allowed",
    [(APP, "read", True), ("ann", "write", True), ("ann", "read", False), ("other[bot]", "write", False)],
)
def test_wake_gate_authorizes_the_actor(wake_gate, actor, permission, allowed):
    _, check = wake_gate
    if allowed:
        expected = {"resume": "true", "issue": "42", "run_id": "123", "attempt": "2"}
        assert check(actor, permission) == (0, expected)
    else:
        assert check(actor, permission) == (1, {"resume": "false"})


@pytest.mark.parametrize(
    "path,change",
    [
        ("/actions/runs/123", {"head_repository": {"full_name": "other/repo"}}),
        ("/actions/runs/123", {"head_branch": "dev"}),
        ("/actions/runs/123", {"path": ".github/workflows/other.yml"}),
        ("/actions/runs/123", {"event": "push"}),
        ("/actions/runs/123", {"run_attempt": 3}),
        ("/issues/42", {"labels": []}),
        ("/issues/42", {"pull_request": {"id": 42}}),
    ],
)
def test_wake_gate_skips_foreign_or_stale_requests(wake_gate, path, change):
    replies, check = wake_gate
    replies[path].update(change)
    assert check() == (0, {"resume": "false"})


@pytest.mark.parametrize(
    "attempt,agent,conclusion,resume",
    [
        (2, "success", "success", "false"),
        (1, "success", "success", "true"),
        (2, "skipped", "success", "true"),
        (2, "success", "failure", "true"),
    ],
)
def test_wake_gate_only_deduplicates_successful_resumes(wake_gate, attempt, agent, conclusion, resume):
    replies, check = wake_gate
    earlier = {"id": 800, "display_title": f"shepherd-wake 123-{attempt} completed"}
    replies["/actions/workflows/shepherd-wake.yml/runs"] = {"total_count": 1, "workflow_runs": [earlier]}
    job = {"id": 7, "name": "resume / agent", "run_attempt": 1, "conclusion": agent}
    replies["/actions/runs/800/jobs"] = {"jobs": [job]}
    replies["/actions/runs/800/attempts/1"] = {"conclusion": conclusion}
    code, outputs = check()
    assert code == 0 and outputs["resume"] == resume


def test_wake_gate_fails_closed_on_an_incomplete_listing(wake_gate, tmp_path):
    replies, check = wake_gate
    replies["/actions/workflows/shepherd-wake.yml/runs"]["total_count"] = 1
    with pytest.raises(RuntimeError, match="listed 0 of the 1"):
        check()
    assert not (tmp_path / "output").exists()


def test_a_pass_grants_the_shepherd_what_its_jobs_need_and_no_more():
    levels = {"none": 0, "read": 1, "write": 2}
    needed = {}
    for job in compiled(AGENT)["jobs"].values():
        for scope, level in (job.get("permissions") or {}).items():
            if levels[level] > levels[needed.get(scope, "none")]:
                needed[scope] = level
    assert shepherd_wake()["jobs"]["resume"]["permissions"] == needed


def run_on_safe():
    text = (WORKFLOWS_DIR / f"{RUN_ON_SAFE_WORKFLOW}.yml").read_text()
    return text, yaml.safe_load(text)


ACTIONS_STEP_MAX_MINUTES = 360


def test_a_run_on_safe_takes_one_task_its_pod_and_its_payload_and_is_titled_by_its_issue_slug_and_count():
    _, workflow = run_on_safe()
    assert workflow["name"] == RUN_ON_SAFE_WORKFLOW and workflow["permissions"] == {}
    assert set(workflow[True]) == {"workflow_dispatch"}
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"task", "issue", "workspace", "payload", *RESOURCE_FIELDS}
    assert {name for name, value in inputs.items() if value.get("required")} == {
        "task",
        "issue",
        "workspace",
        "payload",
    }
    task = inputs["task"]
    assert (task["type"], task["options"]) == ("choice", [PLAYBOOK]) and "default" not in task
    assert all(inputs[name]["type"] == "string" for name in inputs if name != "task")
    assert "slug" in inputs["payload"]["description"] and "targets" in inputs["payload"]["description"]
    max_campaigns_per_gpu = limits()["campaigns_per_gpu"]["max"]
    assert max_campaigns_per_gpu == 4
    assert workflow["run-name"] == (
        "campaign #${{ inputs.issue }} ${{ fromJSON(inputs.payload).slug }} x${{"
        " fromJSON(inputs.payload).targets[3] && 4 || fromJSON(inputs.payload).targets[2] && 3"
        " || fromJSON(inputs.payload).targets[1] && 2 || 1 }}"
    )


def step_names(job):
    return [step.get("name") or step.get("uses", "").split("@")[0] for step in job["steps"]]


def evaluate(expression, **given):
    expression = expression.removeprefix("${{ ").removesuffix(" }}").replace("always()", "True")
    for name, value in sorted(given.items(), key=lambda item: -len(item[0])):
        expression = expression.replace(name, repr(value))
    return eval(expression.replace("&&", " and ").replace("||", " or "))


def test_run_on_safe_reserves_the_runner_before_provision_through_cleanup():
    _, workflow = run_on_safe()
    assert workflow.get("concurrency") == {
        "group": "shepherd-safe-capacity",
        "cancel-in-progress": False,
        "queue": "max",
    }
    jobs = workflow["jobs"]
    assert {name for name, job in jobs.items() if job["runs-on"] == SAFE_RUNNER} == {
        "provision",
        "execute",
        "cleanup",
    }
    assert {name for name, job in jobs.items() if "concurrency" in job} == {"publish-track"}


SETUP_PYTHON = "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"


def test_run_on_safe_brings_its_own_pyyaml_to_the_stock_safe_runner_before_any_script():
    _, workflow = run_on_safe()
    for name in ("provision", "execute", "cleanup"):
        steps = workflow["jobs"][name]["steps"]
        names = step_names(workflow["jobs"][name])
        setup = names.index("actions/setup-python")
        assert steps[setup]["uses"] == SETUP_PYTHON and steps[setup]["with"] == {"python-version": "3.12"}, (
            name
        )
        assert steps[setup + 1] == {"name": "Install PyYAML", "run": "python -m pip install pyyaml==6.0.3"}, (
            name
        )
        assert names.index("actions/checkout") < setup, name
        first_script = next(index for index, step in enumerate(steps) if "python3 -I" in step.get("run", ""))
        assert setup + 1 < first_script, name


def test_a_run_on_safe_provisions_its_pod_on_main_after_the_same_check_its_campaign_makes():
    _, workflow = run_on_safe()
    jobs = workflow["jobs"]
    assert set(jobs) == {"provision", "execute", "cleanup", "publish-track"}
    provision = jobs["provision"]
    reads = {"contents": "read", "actions": "read", "issues": "read"}
    assert provision["runs-on"] == SAFE_RUNNER and provision["permissions"] == reads
    assert jobs["execute"]["permissions"] == reads, "both check the campaign in a private checkout"
    assert provision["environment"] == {"name": "shepherd", "deployment": False}
    assert provision["if"] == RUN_GATE and "needs" not in provision
    assert provision["outputs"] == {
        "workload_id": "${{ steps.launch.outputs.workload_id }}",
        "attempt": "${{ github.run_attempt }}",
    }
    names = step_names(provision)
    assert names == [
        "Start from an empty workspace",
        "actions/checkout",
        "actions/setup-python",
        "Install PyYAML",
        "Check the task",
        "Validate campaign inputs",
        "Create SaFE workload",
        RECORD_STEP,
        UPLOAD_RECORD_STEP,
        "Clean up campaign validation files",
    ]
    steps = provision["steps"]
    check = steps[names.index("Validate campaign inputs")]
    execute = {step.get("name"): step for step in jobs["execute"]["steps"]}["Validate campaign inputs"]
    assert check["env"] == execute["env"] and check["env"]["SHEPHERD_INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    assert check["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert (
        check["run"].replace('"$RUNNER_TEMP/check"', '"$RUNNER_TEMP/campaign"')
        == execute["run"].split(" |")[0]
    )
    launch = steps[names.index("Create SaFE workload")]
    assert launch["id"] == "launch"
    assert launch["env"] == {"SHEPHERD_INPUTS_JSON": "${{ toJSON(inputs) }}", **SAFE_KEY}
    assert launch["run"] == (
        "python3 -I harness/automations/shepherd/scripts/safe/workload.py provision"
        f' --config {SAFE_CONFIG} --stack stack.json | tee "$RUNNER_TEMP/launch.json"'
    )
    text = json.dumps(workflow)
    for retired in (
        "--runner-script",
        "start_jit_runner",
        "jit",
        "JIT",
        "REGISTRATION",
        "secret_id",
        "SECRET_ID",
        "runner_label",
        "permission-administration",
        "shepherd-wake",
        "queue_timeout",
    ):
        assert retired not in text, retired
    assert "set -x" not in json.dumps(provision) and "GITHUB_STEP_SUMMARY" not in json.dumps(provision)
    clean = steps[-1]
    assert clean["if"] == "always()" and clean["run"] == (
        'rm -rf "$RUNNER_TEMP/check" "$RUNNER_TEMP/launch.json" "$RUNNER_TEMP/safe-workload"'
    )
    holders = {name for name, job in jobs.items() if "SAFE_API_KEY" in json.dumps(job)}
    assert holders == {"provision", "execute", "cleanup"}
    assert all(jobs[name]["runs-on"] == SAFE_RUNNER for name in holders)
    assert all("create-github-app-token" not in json.dumps(jobs[name]) for name in holders)
    assert "SCHEDULER" not in text.upper() and "WAKEUP" not in text.upper()


LAUNCHED = {
    "workload_id": "shepherd-49239758281-2-x7k2p",
    "workload_name": "shepherd-49239758281-2",
    "attempt": 2,
    "workspace": "crusoe-hyperloom-dev",
    "cpu": 12,
    "timeout_minutes": 360,
}


def record_workload(tmp_path, launched):
    _, workflow = run_on_safe()
    steps = dict(zip(step_names(workflow["jobs"]["provision"]), workflow["jobs"]["provision"]["steps"]))
    (tmp_path / "launch.json").write_text(launched)
    env = {"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), "GITHUB_RUN_ID": "49239758281"}
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", steps[RECORD_STEP]["run"]],
        env=env,
        capture_output=True,
        text=True,
    )


def test_a_run_on_safe_keeps_its_attempts_workload_as_an_artifact_of_that_attempt_alone():
    _, workflow = run_on_safe()
    steps = dict(zip(step_names(workflow["jobs"]["provision"]), workflow["jobs"]["provision"]["steps"]))
    launch, record, upload = steps["Create SaFE workload"], steps[RECORD_STEP], steps[UPLOAD_RECORD_STEP]
    assert launch["run"].endswith(' | tee "$RUNNER_TEMP/launch.json"')
    assert "env" not in record and "${{" not in record["run"] and "if" not in record and "if" not in upload
    assert upload["uses"] == "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    assert upload["with"] == {
        "name": "safe-workload-${{ github.run_attempt }}",
        "path": "${{ runner.temp }}/safe-workload/workload.json",
        "if-no-files-found": "error",
        "retention-days": 30,
    }


@pytest.mark.skipif(not shutil.which("jq"), reason="the step writes its record with jq")
def test_a_workload_record_is_what_provision_created_and_nothing_more(tmp_path):
    recorded = record_workload(tmp_path, json.dumps(LAUNCHED) + "\n")
    assert recorded.returncode == 0, recorded.stderr
    assert [path.name for path in (tmp_path / "safe-workload").iterdir()] == ["workload.json"]
    assert json.loads((tmp_path / "safe-workload/workload.json").read_text()) == {
        "workload_id": "shepherd-49239758281-2-x7k2p",
        "workspace": "crusoe-hyperloom-dev",
        "run_id": "49239758281",
        "workload_name": "shepherd-49239758281-2",
        "attempt": 2,
    }


@pytest.mark.skipif(not shutil.which("jq"), reason="the step writes its record with jq")
@pytest.mark.parametrize("missing", ["workload_id", "workspace", "workload_name", "attempt"])
def test_a_launch_line_without_its_workload_records_nothing_and_fails(tmp_path, missing):
    launched = {key: value for key, value in LAUNCHED.items() if key != missing}
    recorded = record_workload(tmp_path, json.dumps(launched) + "\n")
    assert recorded.returncode != 0
    assert not (tmp_path / "safe-workload/workload.json").exists()


@pytest.mark.parametrize(
    ("ref", "actor", "runs"),
    [
        ("refs/heads/main", APP, True),
        ("refs/heads/feature", APP, False),
        ("refs/heads/main", "a-member", False),
        ("refs/heads/main", "aklr-shepherd", False),
        ("refs/heads/main", f"{APP} ", False),
    ],
    ids=["app-on-main", "app-elsewhere", "member", "app-name-without-bot", "padded"],
)
def test_a_run_on_safe_starts_a_pod_only_when_the_shepherds_app_dispatched_it_on_main(ref, actor, runs):
    _, workflow = run_on_safe()
    jobs = workflow["jobs"]
    given = {"github.ref": ref, "github.actor": actor}
    assert evaluate(jobs["provision"]["if"], **given) is runs
    for workload_id in ("", "w-1"):
        cleaned = evaluate(
            jobs["cleanup"]["if"], **given, **{"needs.provision.outputs.workload_id": workload_id}
        )
        assert cleaned is (runs and workload_id != ""), workload_id
    assert all("provision" in job["needs"] for name, job in jobs.items() if name != "provision")


def test_a_run_on_safe_removes_its_pod_from_safe_once_its_campaign_ends():
    _, workflow = run_on_safe()
    jobs = workflow["jobs"]
    cleanup = jobs["cleanup"]
    assert cleanup["needs"] == ["provision", "execute"]
    assert cleanup["if"] == f"always() && {RUN_GATE} && needs.provision.outputs.workload_id != ''"
    assert not [name for name, job in jobs.items() if "cleanup" in job.get("needs", [])]
    assert cleanup["runs-on"] == SAFE_RUNNER and cleanup["permissions"] == {"contents": "read"}
    assert cleanup["environment"] == {"name": "shepherd", "deployment": False}
    assert step_names(cleanup) == [
        "Start from an empty workspace",
        "actions/checkout",
        "actions/setup-python",
        "Install PyYAML",
        "Delete SaFE workload",
        "Revoke temporary SSH key",
    ]
    remove, revoke = cleanup["steps"][-2:]
    attempt_pod = {**SAFE_KEY, **WORKLOAD, "PROVISION_ATTEMPT": "${{ needs.provision.outputs.attempt }}"}
    assert remove["env"] == attempt_pod and "if" not in remove
    assert remove["run"] == (
        f"python3 -I harness/automations/shepherd/scripts/safe/workload.py cleanup --config {SAFE_CONFIG}"
    )
    assert revoke["if"] == "always()" and revoke["env"] == attempt_pod
    assert revoke["run"] == f"{SSH} revoke --config {SAFE_CONFIG}"
    assert "GH_TOKEN" not in json.dumps(cleanup) and "create-github-app-token" not in json.dumps(cleanup)


@pytest.mark.parametrize(
    ("task", "known_hosts", "taken"),
    [
        (PLAYBOOK, "[safe.test]:2222 ssh-rsa AAAA", True),
        ("example", "[safe.test]:2222 ssh-rsa AAAA", False),
        (f"{PLAYBOOK}\nexample", "[safe.test]:2222 ssh-rsa AAAA", False),
        ("", "[safe.test]:2222 ssh-rsa AAAA", False),
        (PLAYBOOK, "", False),
        (PLAYBOOK, " \n\t", False),
    ],
    ids=["playbook", "other", "two-lines", "empty", "no-known-hosts", "blank-known-hosts"],
)
def test_a_run_on_safe_spends_nothing_on_a_task_it_has_no_campaign_or_safe_host_key_for(
    task, known_hosts, taken
):
    _, workflow = run_on_safe()
    step = {step.get("name"): step for step in workflow["jobs"]["provision"]["steps"]}["Check the task"]
    assert step["env"] == {"TASK": "${{ inputs.task }}", **KNOWN_HOSTS} and "${{" not in step["run"]
    env = {"PATH": os.environ["PATH"], "TASK": task, "SHEPHERD_SAFE_KNOWN_HOSTS": known_hosts}
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]], env=env, capture_output=True, text=True
    )
    assert (result.returncode == 0) is taken, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("provisioned", "attempt", "workload_id", "fresh"),
    [
        ("1", "1", "w-1", True),
        ("2", "2", "w-2", True),
        ("1", "2", "w-1", False),
        ("1", "1", "", False),
    ],
    ids=["first", "rerun-all", "rerun-failed", "no-pod"],
)
def test_a_campaign_runs_only_in_the_pod_its_own_attempt_provisioned(
    provisioned, attempt, workload_id, fresh
):
    _, workflow = run_on_safe()
    execute = workflow["jobs"]["execute"]
    assert execute["needs"] == ["provision"] and execute["runs-on"] == SAFE_RUNNER
    given = {
        "needs.provision.outputs.attempt": provisioned,
        "github.run_attempt": attempt,
        "needs.provision.outputs.workload_id": workload_id,
    }
    guard = execute["steps"][0]
    assert bool(evaluate(guard["if"], **given)) is not fresh
    assert "Re-run all jobs" in guard["run"] and guard["run"].rstrip().endswith("exit 1")
    assert "env" not in guard and "secrets." not in json.dumps(guard) and "${{" not in guard["run"]


def test_a_campaign_waits_for_its_pod_then_runs_in_it_over_ssh_and_returns_its_files():
    text, workflow = run_on_safe()
    campaign = workflow["jobs"]["execute"]
    assert campaign["environment"] == {"name": "shepherd", "deployment": False}
    names = step_names(campaign)
    assert names == [
        "Verify the attempt's pod",
        "Start from an empty workspace",
        "actions/checkout",
        "actions/setup-python",
        "Install PyYAML",
        "Validate campaign inputs",
        WAIT_STEP,
        RUN_STEP,
        "Upload campaign artifacts",
    ]
    steps = dict(zip(names, campaign["steps"]))
    check = steps["Validate campaign inputs"]
    assert (
        'python3 -I "$CAMPAIGN_DIR/manager.py" check' in check["run"]
        and check["env"]["SHEPHERD_INPUTS_JSON"] == "${{ toJSON(inputs) }}"
    )
    assert (
        '--out "$RUNNER_TEMP/campaign"' in check["run"] and '| tee -a "$GITHUB_STEP_SUMMARY"' in check["run"]
    )
    assert f"--playbook {ROUTE}" in check["run"] and "--runner " not in check["run"]
    assert "safe-mcp" not in check["run"], "the check reads nothing of SaFE"
    wait, run = steps[WAIT_STEP], steps[RUN_STEP]
    assert run["timeout-minutes"] == 320
    spec = importlib.util.spec_from_file_location("safe_ssh", SHEPHERD / "scripts/safe/ssh.py")
    ssh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ssh)
    pending_seconds = ssh.workload.PENDING_TIMEOUT_SECONDS
    wait_minutes = min(wait.get("timeout-minutes", ssh.POD_WAIT_SECONDS // 60), ssh.POD_WAIT_SECONDS // 60)
    assert pending_seconds == 6 * 60 * 60
    for step in (wait, run):
        assert step.get("timeout-minutes", ACTIONS_STEP_MAX_MINUTES) <= ACTIONS_STEP_MAX_MINUTES, step["name"]
    assert wait_minutes * 60 >= pending_seconds + ssh.POD_POLL_INTERVAL_SECONDS, (
        "the wait gives up before SaFE's pending timeout stops a pod that never starts"
    )
    assert campaign["timeout-minutes"] >= 15 + wait_minutes + run["timeout-minutes"]
    assert wait["run"] == f"{SSH} wait --config {SAFE_CONFIG}"
    assert run["run"] == f"{EXECUTE} --config {SAFE_CONFIG}"
    assert wait["env"] == {**SAFE_KEY, **WORKLOAD, **KNOWN_HOSTS}
    assert run["env"] == {**SAFE_KEY, **WORKLOAD, **KNOWN_HOSTS, **MODEL_KEY}
    host_key_readers = [
        (job_name, step.get("name"))
        for job_name, job in workflow["jobs"].items()
        for step in job["steps"]
        if "SHEPHERD_SAFE_KNOWN_HOSTS" in json.dumps(step)
    ]
    assert host_key_readers == [
        ("provision", "Check the task"),
        ("execute", WAIT_STEP),
        ("execute", RUN_STEP),
    ]
    holders = [
        (job_name, step.get("name"))
        for job_name, job in workflow["jobs"].items()
        for step in job["steps"]
        if "SHEPHERD_LLM" in json.dumps(step) or "ANTHROPIC" in json.dumps(step)
    ]
    assert holders == [("execute", RUN_STEP)]
    assert "if" not in wait and "if" not in run and "continue-on-error" not in json.dumps(campaign)
    assert "inputs." not in json.dumps([step.get("run") for step in campaign["steps"]])
    assert not re.search(r"docker|setpriv|SHEPHERD_IMAGE|SHEPHERD_CARD|/dev/dri", json.dumps(campaign), re.I)
    assert "SHEPHERD_APP" not in json.dumps(campaign) and "SPUR" not in text
    assert RUN_STEP in (SHEPHERD / "scripts/github/run_on_safe.py").read_text()
    upload = steps["Upload campaign artifacts"]
    assert upload["if"] == "always()" and upload["with"] == {
        "name": "campaign-${{ github.run_attempt }}",
        "path": "${{ runner.temp }}/campaign/out/",
        "if-no-files-found": "ignore",
        "retention-days": 30,
    }
    lock = (WORKFLOWS_DIR / f"{AGENT}.lock.yml").read_text()
    pinned = set(re.findall(r"uses: (\S+@[0-9a-f]{40}) # v[\d.]+\n", lock))
    used = re.findall(r"uses: (\S+)@(\S+)\n", text)
    assert {action for action, _ in used} == {
        "actions/checkout",
        "actions/create-github-app-token",
        "actions/setup-python",
        "actions/upload-artifact",
    }
    for action, ref in used:
        assert f"{action}@{ref}" in pinned, action


def test_every_job_of_a_run_on_safe_checks_out_the_commit_the_run_was_dispatched_at():
    _, workflow = run_on_safe()
    jobs = workflow["jobs"]
    for name, job in jobs.items():
        checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
        assert [checkout["with"] for checkout in checkouts] == [
            {"ref": "${{ github.sha }}", "persist-credentials": False}
        ], name
        names = step_names(job)
        assert names.index("Start from an empty workspace") < names.index("actions/checkout"), name
    assert jobs["provision"]["if"] == RUN_GATE
    assert jobs["cleanup"]["if"].startswith(f"always() && {RUN_GATE} && ")
    assert all("provision" in job.get("needs", []) for name, job in jobs.items() if name != "provision")


COLLECTOR = SHEPHERD / "scripts/campaign/pod/collect_outputs.py"
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
STUBS = {
    "setpriv": (
        'echo "$*" >> "${0%/*}/../setpriv.log"\n[[ ! -e ${0%/*}/../refuse ]] || exit 1\n'
        "while [[ $1 == --* ]]; do [[ $1 == *=* || $1 == --no-new-privs || $1 == --clear-groups ]] && shift || shift 2; done\n"
        'exec "$@"'
    ),
    "chown": "exit 0",
    "find": 'case " $* " in *" -printf "*) echo 0;; *) echo /dev/dri/renderD128;; esac',
    "mktemp": f'exec {shutil.which("mktemp")} -d "$POD_TMP/shepherd-campaign.XXXXXX"',
}


def stubbed_env(tmp_path, **extra):
    stubs = tmp_path / "bin"
    stubs.mkdir(exist_ok=True)
    for name, body in STUBS.items():
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    (tmp_path / "pods").mkdir(exist_ok=True)
    return {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "POD_TMP": str(tmp_path / "pods"),
        **extra,
    }


def collect_outputs(source, to, env):
    command = [sys.executable, "-I", str(COLLECTOR), "collect", "--uid", "65534"]
    return subprocess.run(
        [*command, "--from", str(source), "--to", str(to)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def returned_files(directory):
    return {path.name: path.read_text() for path in directory.iterdir()}


@pytest.mark.parametrize(
    ("layout", "returned"),
    [
        ("plain", RETURNED),
        ("refused", ()),
        ("linked-ancestor", ()),
        ("linked-file", ("changes.patch", "log_tail.txt")),
        ("fifo", ("changes.patch", "log_tail.txt")),
        ("too-large", ("changes.patch", "log_tail.txt")),
    ],
)
def test_a_campaigns_files_are_read_as_its_user_through_no_link(tmp_path, layout, returned):
    real, elsewhere = tmp_path / "real", tmp_path / "elsewhere"
    real.mkdir()
    elsewhere.write_text("readable, not the campaign's\n")
    for name in RETURNED:
        (real / name).write_text(f"{name}\n")
    source = real
    if layout == "linked-ancestor":
        source = tmp_path / "link" / "real"
        source.parent.symlink_to(tmp_path)
    elif layout == "linked-file":
        (real / "result.json").unlink()
        (real / "result.json").symlink_to(elsewhere)
    elif layout == "fifo":
        (real / "result.json").unlink()
        os.mkfifo(real / "result.json")
    elif layout == "too-large":
        with (real / "result.json").open("wb") as file:
            file.truncate((16 << 20) + 1)
    if layout == "refused":
        (tmp_path / "refuse").touch()
    env = stubbed_env(tmp_path)
    taken = collect_outputs(source, tmp_path / "artifact", env)
    assert taken.returncode == 0, taken.stderr
    assert returned_files(tmp_path / "artifact") == {name: f"{name}\n" for name in returned}
    calls = (tmp_path / "setpriv.log").read_text().splitlines()
    assert len(calls) == len(RETURNED)
    assert all(call.startswith("--reuid=65534 --regid=65534 --clear-groups ") for call in calls)
    root = subprocess.run(
        [
            sys.executable,
            "-I",
            str(COLLECTOR),
            "collect",
            "--uid",
            "0",
            "--from",
            str(real),
            "--to",
            "x",
        ],
        capture_output=True,
        text=True,
    )
    assert root.returncode == 2 and "not root" in root.stderr


def test_a_run_on_safe_links_its_pod_itself_and_starts_no_pass():
    text, workflow = run_on_safe()
    jobs = workflow["jobs"]
    assert "wake" not in jobs and "notify-provisioned" not in jobs, (
        "the end of a run starts a pass from outside: shepherd-wake"
    )
    assert "gh workflow run" not in text and "shepherd-scheduled-check" not in text
    environment = {"name": "shepherd", "deployment": False}
    track = jobs["publish-track"]
    assert track["needs"] == ["provision"]
    assert track["if"] == "needs.provision.result == 'success'"
    assert track["runs-on"] == "aklr-shepherd" and track["environment"] == environment
    assert track["permissions"] == {"contents": "read"}
    assert track["concurrency"] == {
        "group": "shepherd-issue-${{ inputs.issue }}",
        "cancel-in-progress": False,
        "queue": "max",
    }
    steps = {
        step.get("id") or step.get("name") or step["uses"].split("@")[0]: step for step in track["steps"]
    }
    assert {key: value for key, value in steps["app"]["with"].items() if key.startswith("permission-")} == {
        "permission-issues": "write",
        "permission-actions": "read",
    }
    add = steps["Publish campaign tracking links"]
    assert add["env"]["GH_TOKEN"] == "${{ steps.app.outputs.token }}"
    assert add["env"]["CAMPAIGN_PAYLOAD"] == "${{ inputs.payload }}"
    assert add["env"]["WORKLOAD_ID"] == "${{ needs.provision.outputs.workload_id }}"
    assert add["env"]["PROVISION_ATTEMPT"] == "${{ needs.provision.outputs.attempt }}"
    assert (
        add["run"]
        == f"python3 -I harness/automations/shepherd/scripts/campaign/track.py --config {SAFE_CONFIG}"
    )
    assert "listWorkflowRuns" not in text and "github-script" not in text and "single" not in text
    assert "updateComment" not in text and "track" not in jobs


RETIRED_WAYS_BACK = (
    "five minutes",
    "five-minute",
    "scheduled-check",
    "scheduler-mcp",
    "SHEPHERD_SCHEDULER",
    "aklr-shepherd-scheduler",
    "comes_back",
    "notify-provisioned",
)


def test_every_page_says_the_shepherd_comes_back_on_events_alone():
    pages = [
        SOURCE_DIR / f"{AGENT}.md",
        SOURCE_DIR / f"{DIAGNOSE_STOPS}.md",
        WORKFLOWS_DIR / f"{RUN_ON_SAFE_WORKFLOW}.yml",
        WORKFLOWS_DIR / f"{WAKE_WORKFLOW}.yml",
        PLAYBOOKS / f"{PLAYBOOK}.md",
        SHEPHERD / "README.md",
    ]
    for path in pages:
        text = path.read_text()
        assert not [way for way in RETIRED_WAYS_BACK if way in text], path.name
    assert not (SOURCE_DIR / "shared/scheduler-mcp.md").exists()
    kernels = " ".join(page().split())
    assert "only the end of one of the request's runs of `run-on-safe`" in kernels


def test_a_wake_hands_the_shepherd_the_request_its_check_found_and_its_secrets_by_name():
    resume = shepherd_wake()["jobs"]["resume"]
    assert resume["name"] == "resume" and resume["needs"] == ["preflight"]
    assert resume["uses"] == f"./.github/workflows/{AGENT}.lock.yml"
    outputs = {
        "resume_issue": "issue",
        "resume_run_id": "run_id",
        "resume_attempt": "attempt",
    }
    assert resume["with"] == {
        name: f"${{{{ needs.preflight.outputs.{value} }}}}" for name, value in outputs.items()
    }
    call = compiled(AGENT)[True]["workflow_call"]
    assert set(resume["with"]) <= set(call["inputs"]) and set(RESUME_INPUTS) == set(resume["with"])
    assert resume["secrets"] == {name: f"${{{{ secrets.{name} }}}}" for name in PASSED_SECRETS}
    assert set(PASSED_SECRETS) <= set(call["secrets"]) and "SCHEDULER" not in json.dumps(call["secrets"])
    assert not any(entry.get("required") for entry in call["secrets"].values())


def test_diagnose_stops_is_started_by_a_failed_shepherd_run_and_starts_its_agent_only_for_a_real_stop():
    front, prompt = source(DIAGNOSE_STOPS)
    on = front[True]
    assert "schedule" not in on
    assert on["workflow_run"] == {
        "workflows": [
            AGENT,
            WAKE_WORKFLOW,
            MAINTAIN,
            RELEASE,
            UPGRADE,
            BOOK,
            RUN_ON_SAFE_WORKFLOW,
        ],
        "types": ["completed"],
        "branches": ["main"],
        "conclusion": ["failure", "timed_out"],
    }
    assert DIAGNOSE_STOPS not in on["workflow_run"]["workflows"]
    assert on["workflow_dispatch"]["inputs"]["issue"]["required"] is False
    assert on["bots"] == ["aklr-shepherd[bot]"] and on["permissions"] == {"actions": "read", "issues": "read"}
    find = on["steps"][0]
    script = find["with"]["script"]
    assert find["id"] == "failures" and "'failure', 'timed_out'" in script
    assert "context.eventName === 'workflow_run'" in script and "context.payload.workflow_run" in script
    assert "listJobsForWorkflowRunAttempt" in script and "attempt_number: run.run_attempt" in script
    assert "listJobsForWorkflowRun," not in script and "workflow.path === releaseWorkflowPath" in script
    assert "scheduled-check" not in script and "scheduledCheck" not in script
    assert f"const wakePath = '.github/workflows/{WAKE_WORKFLOW}.yml'" in script
    assert "[gpuWorkflowPath, wakePath].includes(workflow.path)" in script
    assert "workflow.run && workflow.path !== gpuWorkflowPath ? [] : failureConclusions" in script
    assert "event: 'workflow_dispatch'" in script and "event: 'schedule'" not in script
    assert (
        script.count(f"{AGENT}.lock") == 1
        and f"const shepherdPath = '.github/workflows/{AGENT}.lock.yml'" in script
    )
    assert PLAYBOOK not in script and ".lock.yml" in script
    assert f".github/workflows/{RUN_ON_SAFE_WORKFLOW}.yml" in script and "${{" not in script
    outputs = front["jobs"]["pre-activation"]["outputs"]
    assert outputs["failed_runs"] == "${{ steps.failures.outputs.failed_runs }}"
    assert set(outputs) == {"has_failure", "failed_runs", "recovered"}
    assert front["if"].split(" || ")[1:] == [
        "github.event.inputs.issue != '' && needs.pre_activation.outputs.recovered != 'true'",
        "needs.pre_activation.outputs.has_failure == 'true'",
    ]
    assert "${{ needs.pre_activation.outputs.failed_runs }}" in prompt
    assert f"its wake wrapper `{WAKE_WORKFLOW}`" in prompt
    jobs = compiled(DIAGNOSE_STOPS)["jobs"]
    assert jobs["pre_activation"]["permissions"] == {"actions": "read", "issues": "read"}
    assert "has_failure" in jobs["activation"]["if"] and "has_failure" not in jobs["pre_activation"].get(
        "if", ""
    )
    assert "schedule" not in compiled(DIAGNOSE_STOPS)[True]
    assert "Shepherd runs that failed in this event or since the last manual sweep" in prompt
    assert "agentic-workflows" in front["tools"] and front["permissions"]["actions"] == "read"
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert allowed == [
        "harness/automations/shepherd/README.md",
        "harness/automations/shepherd/playbooks/**",
        "harness/automations/shepherd/scripts/campaign/runtime/**",
        "harness/tests/shepherd/**",
    ]
    owners = " ".join(prompt.split("\n## 3. Fix a durable cause\n", 1)[1].split("\n## 4.", 1)[0].split())
    for owned in (
        "`harness/automations/shepherd/workflows/`",
        "`compile_workflows.sh`",
        "the files under `.github/`",
        "`harness/automations/shepherd/scripts/campaign/pod/`, the pod's trusted supervisor and collector",
        "every other script under `harness/automations/shepherd/scripts/`",
    ):
        assert owned in owners, owned
    assert "Report the change one of them needs for its owner" in owners and "do not edit them" in owners
    request = "github.event.issue.number || inputs.issue"
    assert front["safe-outputs"]["add-comment"]["target"] == f"${{{{ {request} || '*' }}}}"
    assert front["safe-outputs"]["replace-label"]["target"] == f"${{{{ {request} }}}}"
    assert "keeps that request's file: a run for failed\nruns reads the files and keeps none" in prompt
    assert "!/^[1-9][0-9]{0,9}$/.test(requested)" in script and "context.payload.inputs" in script
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert "jobs" not in front["safe-outputs"]
    assert set(front["mcp-servers"]) == {"primus-safe"}
    assert SAFE_MCP in front["imports"]
    for tool in ("workload_list", "workload_events", "workload_pod_logs", "node_status", "workspace_list"):
        assert f"`{tool}`" in load_resolved_workflow(DIAGNOSE_STOPS)[1], tool
    assert "autoscaler" not in prompt and "out of your reach" not in prompt
    assert "agenticworkflows" in (WORKFLOWS_DIR / f"{DIAGNOSE_STOPS}.lock.yml").read_text()


def test_a_request_that_cannot_go_on_goes_to_diagnose_stops_and_only_it_asks_its_owner():
    asks = {
        path.stem: {
            (t["from"], t["to"])
            for t in source(path.stem)[0]["safe-outputs"]["replace-label"]["allowed-transitions"]
        }
        for path in REQUESTS
    }
    owner, diagnose = "shepherd:needs-owner", "shepherd:needs-diagnose"
    assert {name for name, pairs in asks.items() if any(to == owner for _, to in pairs)} == {DIAGNOSE_STOPS}
    assert ("shepherd:running", diagnose) in asks[AGENT] and ("shepherd", diagnose) in asks[AGENT]
    assert asks[DIAGNOSE_STOPS] == {
        (diagnose, owner),
        (diagnose, "shepherd:running"),
        ("shepherd:running", owner),
        ("shepherd", owner),
    }
    front, prompt = source(DIAGNOSE_STOPS)
    assert front[True]["issues"] == {"types": ["labeled"], "names": [diagnose]}
    assert front["if"].startswith("github.event_name == 'issues' || ")
    assert front["safe-outputs"]["replace-label"]["max"] == 1
    assert "${{ github.event.issue.number }}" in prompt
    for text in (source(AGENT)[1], page()):
        assert owner not in (
            text.replace("only it asks the owner (`shepherd:needs-owner`)", "")
            .replace("`shepherd:needs-owner` is set by `diagnose-stops` alone", "")
            .replace(
                "- Set `shepherd:needs-owner`, or ask a question on an issue: `diagnose-stops` does that.", ""
            )
            .replace(
                "| `shepherd:needs-owner` | `diagnose-stops` asked its owner a question on the issue; only it",
                "",
            )
        )
    assert diagnose in compiled(DIAGNOSE_STOPS)["jobs"]["activation"]["if"]


def test_only_the_diagnose_stops_run_that_holds_a_requests_group_changes_the_requests_label():
    front, prompt = source(DIAGNOSE_STOPS)
    request = "github.event.issue.number || inputs.issue"
    group = " ".join(front["concurrency"]["group"].split())
    assert f"format('shepherd-issue-{{0}}', {request})" in group
    assert front["safe-outputs"]["replace-label"]["target"] == f"${{{{ {request} }}}}"
    (handlers,) = [
        json.loads(step["env"]["GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG"])
        for step in compiled(DIAGNOSE_STOPS)["jobs"]["safe_outputs"]["steps"]
        if "GH_AW_SAFE_OUTPUTS_HANDLER_CONFIG" in step.get("env", {})
    ]
    assert handlers["replace_label"]["target"] == f"${{{{ {request} }}}}"
    assert handlers["add_comment"]["target"] == f"${{{{ {request} || '*' }}}}"
    status = " ".join(prompt.split("\n## 4. The request's status\n", 1)[1].split("\n## 5.", 1)[0].split())
    assert "only a run for one request changes its label" in status
    assert "A run for failed runs holds no request's group and changes no label" in status
    assert "the step before you hands that request to a run of yours for it alone" in status
    assert "its owner runs `diagnose-stops` by hand with `issue`" in status


DIAGNOSE_STOPS_GATE_DRIVER = r"""
const fs = require('fs');
const given = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const seen = { outputs: {}, failed: null, read_issues: [] };
const missing = () => Object.assign(new Error('Not Found'), { status: 404 });
const listRepoWorkflows = async () => ({ data: { workflows: given.workflows || [] } });
listRepoWorkflows.items = () => given.workflows || [];
const listJobsForWorkflowRunAttempt = async () => ({ data: { jobs: [] } });
listJobsForWorkflowRunAttempt.items = () => [];
const listWorkflowRuns = async params => ({ data: { workflow_runs: listWorkflowRuns.items(params) } });
listWorkflowRuns.items = ({ workflow_id, status, branch, event }) =>
  ((given.runs || {})[String(workflow_id)] || []).filter(run =>
    (!status || run.conclusion === status) && (!branch || run.head_branch === branch) && (!event || run.event === event));
const github = {
  paginate: async (fn, params) => fn.items(params),
  rest: {
    actions: {
      listRepoWorkflows,
      listJobsForWorkflowRunAttempt,
      listWorkflowRuns,
      getWorkflowRunAttempt: async ({ run_id, attempt_number }) => {
        const run = (given.attempts || {})[`${run_id}-${attempt_number}`];
        if (!run) throw missing();
        return { data: run };
      },
    },
    issues: {
      get: async ({ issue_number }) => {
        seen.read_issues.push(issue_number);
        const issue = (given.issues || {})[String(issue_number)];
        if (!issue) throw missing();
        return { data: { number: issue_number, labels: issue.labels.map(name => ({ name })),
          ...(issue.pull_request ? { pull_request: {} } : {}) } };
      },
    },
  },
};
const core = { setOutput: (key, value) => { seen.outputs[key] = String(value); },
  setFailed: message => { seen.failed = message; }, info: () => {}, warning: () => {} };
const context = { repo: { owner: 'o', repo: 'r' }, eventName: given.event_name, actor: given.actor || 'someone',
  runId: 900, payload: { inputs: given.inputs, workflow_run: given.workflow_run } };
const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
new AsyncFunction('github', 'context', 'core', given.script)(github, context, core)
  .then(() => process.stdout.write(JSON.stringify(seen)));
"""
DIAGNOSE_STOPS_GATE_WORKFLOWS = {
    ".github/workflows/shepherd.lock.yml": 1,
    ".github/workflows/run-on-safe.yml": 2,
    ".github/workflows/shepherd-wake.yml": 3,
    ".github/workflows/maintain-pull-requests.lock.yml": 4,
}


def stopped_run(run_id, path, title, event="workflow_dispatch", head="o/r", branch="main", attempt=1):
    return {
        "id": run_id,
        "workflow_id": DIAGNOSE_STOPS_GATE_WORKFLOWS[path],
        "path": path,
        "display_title": title,
        "event": event,
        "head_branch": branch,
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": attempt,
        "updated_at": (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat(),
        "repository": {"full_name": "o/r"},
        "head_repository": {"full_name": head},
    }


def run_diagnose_stops_gate(tmp_path, **given):
    given["script"] = source(DIAGNOSE_STOPS)[0][True]["steps"][0]["with"]["script"]
    (tmp_path / "given.json").write_text(json.dumps(given))
    (tmp_path / "driver.js").write_text(DIAGNOSE_STOPS_GATE_DRIVER)
    done = subprocess.run(
        ["node", str(tmp_path / "driver.js"), str(tmp_path / "given.json")],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(done.stdout)


SHEPHERD_LOCK, GPU, WAKE = list(DIAGNOSE_STOPS_GATE_WORKFLOWS)[:3]


@pytest.mark.parametrize(
    ("stopped", "given", "handover", "has_failure"),
    [
        (stopped_run(7, SHEPHERD_LOCK, "shepherd 12", event="issues"), {}, "12", "true"),
        (stopped_run(7, SHEPHERD_LOCK, "shepherd 12"), {}, "12", "true"),
        (
            stopped_run(7, GPU, "campaign #12 fix x2"),
            {"runs": {"2": [stopped_run(6, GPU, "campaign #12 fix x2")]}},
            "12",
            "true",
        ),
        (
            stopped_run(7, WAKE, "shepherd-wake 555-2 completed"),
            {"attempts": {"555-2": stopped_run(555, GPU, "campaign #12 fix x1", attempt=2)}},
            "12",
            "true",
        ),
        (
            stopped_run(7, WAKE, "shepherd-wake 555-2 completed"),
            {"attempts": {"555-2": stopped_run(555, SHEPHERD_LOCK, "campaign #12 fix x1", attempt=2)}},
            "",
            "true",
        ),
        (
            stopped_run(7, WAKE, "shepherd-wake 555-2 completed"),
            {"attempts": {"555-2": stopped_run(555, GPU, "campaign #12 fix x1", head="fork/r", attempt=2)}},
            "",
            "true",
        ),
        (stopped_run(7, WAKE, "shepherd-wake 555-2 completed"), {}, "", "true"),
        (
            stopped_run(7, SHEPHERD_LOCK, "shepherd 12"),
            {"issues": {"12": {"labels": ["shepherd:done"]}}},
            "",
            "true",
        ),
        (stopped_run(7, SHEPHERD_LOCK, "shepherd 12", head="fork/r"), {}, "", "true"),
        (stopped_run(7, SHEPHERD_LOCK, "shepherd pr 12"), {}, "", "true"),
        (stopped_run(7, SHEPHERD_LOCK, "shepherd 12", event="issue_comment"), {}, "", "true"),
        (stopped_run(7, SHEPHERD_LOCK, "shepherd "), {}, "", "true"),
        (stopped_run(7, ".github/workflows/maintain-pull-requests.lock.yml", "maintain 12"), {}, "", "true"),
        (
            stopped_run(7, SHEPHERD_LOCK, "shepherd 12"),
            {"issues": {"12": {"labels": ["shepherd:needs-diagnose"]}}},
            "12",
            "true",
        ),
    ],
    ids=[
        "shepherd-pass-of-a-label",
        "shepherd-pass-by-hand",
        "campaign-failed-twice",
        "wake-of-a-campaign",
        "wake-of-no-campaign",
        "wake-of-a-forks-campaign",
        "wake-of-a-missing-attempt",
        "request-gone-on",
        "fork",
        "pr-route",
        "comment",
        "fan-out",
        "no-request",
        "request-already-with-diagnose-stops",
    ],
)
def test_a_failed_run_of_one_request_is_handed_to_the_diagnose_stops_run_for_that_request(
    tmp_path, stopped, given, handover, has_failure
):
    issues = given.pop("issues", {"12": {"labels": ["shepherd:running"]}})
    seen = run_diagnose_stops_gate(
        tmp_path, event_name="workflow_run", workflow_run=stopped, issues=issues, **given
    )
    assert seen["failed"] is None
    assert seen["outputs"]["handover"] == handover
    assert seen["outputs"]["has_failure"] == has_failure
    assert seen["outputs"]["failed_runs"] == "7"


@pytest.mark.parametrize("event", ["workflow_run", "workflow_dispatch"])
@pytest.mark.parametrize(
    ("prior", "expected"),
    [([], ""), (["success", "cancelled"], ""), (["failure"], "7"), (["timed_out", "cancelled"], "7")],
)
def test_campaign_diagnosis_counts_only_failed_earlier_attempts(tmp_path, event, prior, expected):
    run = stopped_run(7, GPU, "campaign #12 fix x2", attempt=len(prior) + 1)
    seen = run_diagnose_stops_gate(
        tmp_path,
        event_name=event,
        workflow_run=run if event == "workflow_run" else None,
        workflows=[{"id": 2, "path": GPU}],
        runs={"2": [run]},
        attempts={
            f"7-{number}": dict(run, run_attempt=number, conclusion=conclusion)
            for number, conclusion in enumerate(prior, 1)
        },
        issues={"12": {"labels": ["shepherd:running"]}},
    )
    assert seen["outputs"]["failed_runs"] == expected
    assert seen["outputs"]["handover"] == ("12" if expected and event == "workflow_run" else "")


def manual_sweep(run_id, minutes):
    return {
        "id": run_id,
        "created_at": (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(),
        "actor": {"login": "a-member"},
        "event": "workflow_dispatch",
        "head_branch": "main",
        "display_title": "diagnose-stops sweep",
        "status": "completed",
        "conclusion": "success",
    }


def test_only_a_successful_unscoped_main_sweep_advances_the_diagnosis_cutoff(tmp_path):
    history = [
        dict(manual_sweep(899, 5), display_title="diagnose-stops"),
        dict(manual_sweep(898, 6), conclusion="failure"),
        dict(manual_sweep(897, 7), status="in_progress", conclusion=None),
        dict(manual_sweep(896, 8), head_branch="other"),
        manual_sweep(895, 120),
    ]
    stops = [
        dict(stopped_run(i, SHEPHERD_LOCK, "shepherd 12"), updated_at=manual_sweep(i, age)["created_at"])
        for i, age in [(7, 90), (6, 150)]
    ]
    seen = run_diagnose_stops_gate(
        tmp_path,
        event_name="workflow_dispatch",
        inputs={"issue": ""},
        workflows=[{"id": 1, "path": SHEPHERD_LOCK}],
        runs={"1": stops, "diagnose-stops.lock.yml": history},
    )
    assert seen["outputs"]["failed_runs"] == "7"


def test_a_sweep_or_a_run_for_one_request_never_hands_a_request_over(tmp_path):
    stopped = stopped_run(7, SHEPHERD_LOCK, "shepherd 12")
    workflows = [{"id": 1, "path": SHEPHERD_LOCK}]
    for starter, has_failure in [("aklr-shepherd[bot]", "true"), ("a-member", "false")]:
        last = dict(manual_sweep(800, 10), actor={"login": starter})
        sweep = run_diagnose_stops_gate(
            tmp_path,
            event_name="workflow_dispatch",
            inputs={"issue": ""},
            workflows=workflows,
            runs={"1": [stopped], "diagnose-stops.lock.yml": [last]},
        )
        assert sweep["outputs"]["handover"] == "", starter
        assert sweep["outputs"]["has_failure"] == has_failure, starter
        assert sweep["read_issues"] == []
    for actor, labels, recovered in [
        ("aklr-shepherd[bot]", ["shepherd:done"], "true"),
        ("aklr-shepherd[bot]", ["shepherd:needs-owner"], "true"),
        ("aklr-shepherd[bot]", ["shepherd:running"], "false"),
        ("aklr-shepherd[bot]", ["shepherd:needs-diagnose"], "false"),
        ("a-member", ["shepherd:done"], "false"),
    ]:
        seen = run_diagnose_stops_gate(
            tmp_path,
            event_name="workflow_dispatch",
            actor=actor,
            inputs={"issue": "12"},
            issues={"12": {"labels": labels}},
        )
        assert seen["outputs"] == {
            "handover": "",
            "recovered": recovered,
            "has_failure": "false",
            "failed_runs": "",
        }


def test_diagnose_stops_hands_a_request_over_with_the_shepherds_app_to_itself_on_main_by_its_number_alone():
    front, _ = source(DIAGNOSE_STOPS)
    on = front[True]
    assert on["permissions"] == {"actions": "read", "issues": "read"}
    find, app, hand = on["steps"]
    assert app["id"] == "app" and app["uses"].startswith("actions/create-github-app-token@")
    assert " ".join(app["if"].split()) == (
        "steps.check_membership.outputs.is_team_member == 'true' && !github.event.repository.fork && "
        "github.event.workflow_run.repository.id == github.repository_id && "
        "!github.event.workflow_run.repository.fork && steps.failures.outputs.handover != ''"
    )
    assert app["continue-on-error"] is True
    assert app["with"]["permission-actions"] == "write" and "permission-issues" not in app["with"]
    assert hand["id"] == "handover" and hand["if"] == "steps.app.outcome == 'success'"
    assert (
        hand["continue-on-error"] is True and hand["with"]["github-token"] == "${{ steps.app.outputs.token }}"
    )
    assert hand["env"] == {"ISSUE": "${{ steps.failures.outputs.handover }}"}
    script = hand["with"]["script"]
    assert "workflow_id: 'diagnose-stops.lock.yml', ref: 'main', inputs: { issue }" in script
    assert "core.setOutput('handed', 'true')" in script and "/^[1-9][0-9]{0,9}$/.test(issue)" in script
    outputs = front["jobs"]["pre-activation"]["outputs"]
    assert outputs["has_failure"] == (
        "${{ steps.handover.outputs.handed == 'true' && 'false' || steps.failures.outputs.has_failure }}"
    )
    assert outputs["recovered"] == "${{ steps.failures.outputs.recovered }}"
    assert front["if"].split(" || ")[1] == (
        "github.event.inputs.issue != '' && needs.pre_activation.outputs.recovered != 'true'"
    )
    assert front["run-name"] == (
        "${{ github.event_name == 'workflow_dispatch' && !inputs.issue && 'diagnose-stops sweep' "
        "|| 'diagnose-stops' }}"
    )
    jobs = compiled(DIAGNOSE_STOPS)["jobs"]
    assert jobs["pre_activation"]["environment"] == {"name": "shepherd", "deployment": False}
    assert jobs["pre_activation"]["permissions"] == {"actions": "read", "issues": "read"}
    assert "recovered" in jobs["activation"]["if"]
    ids = [step.get("id") for step in jobs["pre_activation"]["steps"]]
    assert ids.index("check_membership") < ids.index("failures") < ids.index("app") < ids.index("handover")


def test_every_job_that_reads_a_secret_or_a_variable_of_the_shepherds_is_in_its_environment():
    environment = {"name": "shepherd", "deployment": False}
    workflows = [compiled(path.stem) for path in SOURCES]
    workflows.append(yaml.safe_load((WORKFLOWS_DIR / f"{RUN_ON_SAFE_WORKFLOW}.yml").read_text()))
    workflows.append(shepherd_wake())
    for path in SOURCES:
        assert source(path.stem)[0]["environment"] == environment
    for workflow in workflows:
        on = dict(workflow.get(True) or {})
        call = dict(on.get("workflow_call") or {})
        declared = call.pop("secrets", {})
        assert not any(entry.get("required") for entry in declared.values())
        outside = {key: value for key, value in workflow.items() if key not in ("jobs", True)}
        assert "SHEPHERD_" not in json.dumps({**outside, "on": {**on, "workflow_call": call}})
        for name, job in workflow["jobs"].items():
            if "uses" in job:
                assert workflow is workflows[-1] and job["secrets"] == {
                    secret: f"${{{{ secrets.{secret} }}}}" for secret in PASSED_SECRETS
                }, name
                assert "SHEPHERD_" not in json.dumps(
                    {key: value for key, value in job.items() if key != "secrets"}
                ), name
                continue
            reads = "secrets.SHEPHERD_" in json.dumps(job) or "vars.SHEPHERD_" in json.dumps(job)
            assert not reads or job.get("environment") == environment, name
    campaign = workflows[-2]["jobs"]
    assert all(job["environment"] == environment for job in campaign.values())


@pytest.mark.parametrize("path", REQUESTS, ids=lambda path: path.stem)
def test_every_request_has_one_file_in_the_shared_repo_memory_and_detection_runs_on_the_shepherds_runner(
    path,
):
    front, _ = source(path.stem)
    assert front["tools"]["repo-memory"]["branch-name"] == "memory/shepherd"
    assert front["tools"]["repo-memory"]["max-patch-size"] >= 65536
    jobs = compiled(path.stem)["jobs"]
    assert "push_repo_memory" in jobs and jobs["detection"]["runs-on"] == "aklr-shepherd"
    assert "/tmp/gh-aw/repo-memory/default/<issue>.md" in prompt_of(path.stem)


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_published_workflows_are_what_the_sources_compile_to():
    checked = subprocess.run(
        [str(SHEPHERD / "compile_workflows.sh"), "--check"], cwd=REPOSITORY, capture_output=True, text=True
    )
    assert checked.returncode == 0, (checked.stdout + checked.stderr)[-2000:]


def test_a_job_names_only_steps_and_jobs_it_has():
    for name in (AGENT, DIAGNOSE_STOPS, MAINTAIN, RELEASE, UPGRADE, BOOK):
        for job_name, job in compiled(name)["jobs"].items():
            text = json.dumps(job)
            steps = {step["id"] for step in job.get("steps", []) if step.get("id")}
            needs = job.get("needs") or []
            needs = {needs} if isinstance(needs, str) else set(needs)
            where = f"{name}: {job_name}"
            assert set(re.findall(r"steps\.([A-Za-z0-9_-]+)\.", text)) <= steps, where
            assert set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.", text)) <= needs, where


def test_every_playbook_has_the_shared_resources_and_says_how_it_derives_its_tasks_configuration():
    assert "image" not in resources()["runner"] and "gpu-runner" not in page()
    assert "Resource configuration" in page()
    own = limits()
    assert own["campaigns_per_gpu"]["default"] <= own["campaigns_per_gpu"]["max"]
    assert own["loop_hours"]["min"] <= own["loop_hours"]["default"] <= own["loop_hours"]["max"]
    for name in (AGENT, DIAGNOSE_STOPS):
        _, prompt = source(name)
        for section in ("Who instructs you", "Output format", "Never"):
            assert prompt.count(f"\n## {section}\n") == 1, f"{name}: {section}"
        assert load_resolved_workflow(name)[1].count('"max_concurrent"') == 1, f"{name}: said once"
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
    example, (_, prompt) = page("example-playbook"), source(AGENT)
    assert not (WORKFLOWS_DIR / "playbook-example.lock.yml").exists()
    assert "`playbooks/example-playbook.md` is a template, never a route" in prompt
    assert (
        "playbooks/example-playbook.md"
        not in prompt.split("\n## Route a request\n", 1)[1].split("\n## ", 1)[0]
    )
    assert (
        'a row of the table in "Route a request" of `harness/automations/shepherd/workflows/shepherd.md`'
        in example
    )
    sections = re.findall(r"^## (.+)$", example, re.M)
    assert sections == ["Task configuration", "The pass", "Output format", "Never"]


def test_what_is_shared_is_what_every_agent_has_and_each_workflow_declares_the_rest():
    shared = SOURCE_DIR / "shared"
    assert sorted(path.name for path in shared.glob("*.md")) == [
        "agent-base.md",
        "code-lint.md",
        "output-style.md",
        "run-on-safe.md",
        "safe-mcp.md",
    ]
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
    assert not (SOURCE_DIR / "shared/resources.md").exists()
    assert not (SHEPHERD / "gpu-runner.json").exists()
    for path in SOURCES:
        own = yaml.safe_load(path.read_text().removeprefix("---\n").split("\n---\n", 1)[0])
        assert own["imports"][0] == BASE and set(own["imports"]) <= {
            BASE,
            STYLE,
            SAFE_MCP,
            CODE_LINT,
            RUN_ON_SAFE_IMPORT,
        }
        assert (CODE_LINT in own["imports"]) == (path.stem in (UPGRADE, MAINTAIN)), path.stem
        assert (RUN_ON_SAFE_IMPORT in own["imports"]) == (path.stem == AGENT), path.stem
        assert ("github-app" in own[True]) == (path.stem == AGENT), path.stem
        assert (path in REQUESTS and "add-comment" in own["safe-outputs"]) == (STYLE in own["imports"])
        for key in ("environment", "runs-on", "timeout-minutes", "model", "sandbox", "tools"):
            assert key in own and key not in base, f"{path.stem}: {key}"
        assert {"bash", "edit"} <= set(own["tools"]), path.stem
        for key in ("engine", "ambient-folders", "pre-steps"):
            assert key not in own, f"{path.stem}: {key} is the base's"
        assert "detection" not in own.get("jobs", {})
        memory = own["tools"].get("repo-memory")
        assert memory is None or memory["branch-name"] == "memory/shepherd", path.stem
        jobs = compiled(path.stem)["jobs"]
        assert jobs["detection"]["timeout-minutes"] == 20 and "llm-api.amd.com" in json.dumps(jobs["agent"])
    assert all("repo-memory" in source(name)[0]["tools"] for name in (AGENT, DIAGNOSE_STOPS))


def test_the_shepherds_prompt_says_what_a_request_is_and_diagnose_stops_only_what_it_needs_of_it():
    _, prompt = source(AGENT)
    request = prompt.split("\n## The request\n", 1)[1].split("\n## ", 1)[0]
    for label in ("running", "idle", "needs-diagnose", "needs-owner", "done"):
        assert f"| `shepherd:{label}` |" in request, label
    assert "\n### Its file\n" in request and "/tmp/gh-aw/repo-memory/default/<issue>.md" in request
    for own in ("## Gate", "## Plan", "## Campaigns", "## Pull requests"):
        assert own not in request, f"{own} is the kernel playbook's"
    request_section = page().split("\n## The request's file\n", 1)[1].split("\n## ", 1)[0]
    assert all(f"`## {name}`" in request_section for name in ("Gate", "Plan", "Campaigns", "Pull requests"))
    _, diagnosis = source(DIAGNOSE_STOPS)
    file = diagnosis.split("\n## The request's file\n", 1)[1].split("\n## ", 1)[0]
    assert (
        "/tmp/gh-aw/repo-memory/default/<issue>.md" in file and "only add a dated line under `## Log`" in file
    )
    assert "| `shepherd:idle` |" not in diagnosis


def release_script():
    spec = importlib.util.spec_from_file_location("release", SHEPHERD / "scripts/release.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


FORTNIGHTLY_TRIGGERS = {"schedule", "workflow_run", "workflow_dispatch", "bots", "stale-check"}
BUILT_IN_OUTPUTS = {"github-app", "threat-detection", "report-failure-as-issue", "mentions"}
WORKFLOW_RUN_CONCLUSIONS = ["success", "failure", "timed_out"]
UPGRADE_UNPROTECTED = ["README.md", "pyproject.toml", "requirements.txt"]


def assert_fortnightly_frame(name, script, branches, timeouts=(120, 140), imports=(BASE,)):
    front, prompt = load_resolved_workflow(name)
    mine, _ = read_workflow_source(name)
    assert mine["imports"] == list(imports)
    assert (front["max-ai-credits"], front["max-daily-ai-credits"]) == (-1, -1)
    on = front[True]
    assert set(mine[True]) == FORTNIGHTLY_TRIGGERS and set(on) == set(mine[True])
    assert script.BEIJING_TZ.utcoffset(None).total_seconds() == 8 * 3600
    assert on["workflow_run"] == {
        "workflows": [yaml.safe_load((WORKFLOWS_DIR / script.CI_WORKFLOW).read_text())["name"]],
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
    assert DIAGNOSE_STOPS not in jobs and "shepherd.py" not in json.dumps(jobs)
    gate, agent = jobs["gate"], jobs["agent"]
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
    front, on, jobs, handover_step = assert_fortnightly_frame(
        UPGRADE,
        script,
        [prefix + "**"],
        imports=(BASE, CODE_LINT),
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
    assert [entry["cron"] for entry in on["schedule"]] == ["0 16 * * 4"]
    for path in (
        SHEPHERD / "README.md",
        SOURCE_DIR / f"{RELEASE}.md",
        SOURCE_DIR / f"{UPGRADE}.md",
    ):
        text = path.read_text()
        assert str(script.ANCHOR_FRIDAY) not in text, path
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
    ci = yaml.safe_load((WORKFLOWS_DIR / script.CI_WORKFLOW).read_text())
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

    ours = {"name": "shepherd", "deployment": False}
    held = {name: job["environment"] for name, job in jobs.items() if "environment" in job}
    environments = {name: value for name, value in held.items() if value != ours}
    assert environments == {"approve": "release-approval"} == {"approve": script.RELEASE_ENVIRONMENT}
    assert set(held) - set(environments), "the jobs that read the shepherd's secrets are in its environment"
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
    assert (
        "failedJobs.every(job => job.name === 'approve')"
        in read_workflow_source(DIAGNOSE_STOPS)[0][True]["steps"][0]["with"]["script"]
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
    assert "Rejecting the approval publishes nothing and starts no `diagnose-stops` run" in readme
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
    error_message = refused([{**notes, "tag": "v26.12.0"}])
    assert (
        "v26.12.0" in error_message and "v26.12.1" in error_message and error_message.startswith("::error::")
    )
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
    ci = yaml.safe_load((WORKFLOWS_DIR / script.CI_WORKFLOW).read_text())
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
    assert incomplete["steps"][-1]["name"] == step["name"]
    assert incomplete["steps"][-1]["run"].rstrip() == step["run"].rstrip()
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
    (handover_step,) = [step for step in agent["steps"] if step.get("name") == "Hand the run's state over"]
    handed = handover_step["run"]
    assert 'gh pr view "$pr" --json body --jq .body > "$STATE_DIR/body.md"' in handed
    assert 'select(.green == false and .run.status == "completed") | .run.id' in handed
    assert 'gh run view "$run" --log-failed > "$STATE_DIR/failed-steps.log"' in handed
    assert 'gh run download "$run" --name "$artifact" --dir "$STATE_DIR/artifacts/$artifact"' in handed
    assert 'select(test("^(unittest-.+-logs|validation-(report|check)-.+)$"))' in handed
    ci = (WORKFLOWS_DIR / release_script().CI_WORKFLOW).read_text()
    handed_artifact = re.compile(r"^(unittest-.+-logs|validation-(report|check)-.+)$")
    for artifact in (
        "unittest-${{ env.STACK }}-cpu-${{ github.run_attempt }}-logs",
        "validation-check-cpu-${{ matrix.stack }}-${{ matrix.index }}of${{ matrix.count }}-${{ github.run_attempt }}",
        "validation-report-aiter-test-${{ github.run_attempt }}",
        "validation-check-sglang-test-${{ github.run_attempt }}",
    ):
        assert f": {artifact}" in ci, artifact
        assert handed_artifact.match(artifact), artifact
    assert handed_artifact.match("validation-check-cpu-aiter-vllm-0of5-1")
    # The bench cache and coverage stay with the run: the agent is not handed them.
    for artifact in (
        "bench-cache-${{ env.STACK }}-${{ github.run_attempt }}",
        "coverage-${{ env.STACK }}-cpu-${{ github.run_attempt }}",
    ):
        assert f": {artifact}" in ci, artifact
        assert not handed_artifact.match(artifact), artifact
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
    code_lint = yaml.safe_load((WORKFLOWS_DIR / release_script().CI_WORKFLOW).read_text())["jobs"][
        "code-lint"
    ]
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
    ci = (WORKFLOWS_DIR / release_script().CI_WORKFLOW).read_text()
    handed_artifact = re.compile(r"^validation-(report|check)-.+$")
    for artifact in (
        "validation-check-cpu-${{ matrix.stack }}-${{ matrix.index }}of${{ matrix.count }}-${{ github.run_attempt }}",
        "validation-report-vllm-test-${{ github.run_attempt }}",
        "validation-check-vllm-test-${{ github.run_attempt }}",
    ):
        assert f": {artifact}" in ci, artifact
        assert handed_artifact.match(artifact), artifact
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
        lock = (WORKFLOWS_DIR / f"{name}.lock.yml").read_text()
        assert "SHEPHERD_LLM_MODEL" not in lock, name
        assert set(re.findall(r"^\s+ANTHROPIC_MODEL: (.+)$", lock, re.M)) == {MODEL}, name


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
    assert mine["imports"] == [BASE] and front["model"] == MODEL
    assert {"bash", "edit"} <= set(mine["tools"])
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
    assert list(on["workflow_dispatch"]["inputs"]) == ["since"]
    assert set(front["permissions"].values()) == {"read"}
    assert front["tools"]["github"] is False
    assert front["max-turns"] == 400 and 0 < front["max-ai-credits"] <= 5000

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
        "incomplete", "conclusion",
    }  # fmt: skip
    assert (
        "shepherd.py" not in json.dumps(jobs)
        and BOOK in source(DIAGNOSE_STOPS)[0][True]["workflow_run"]["workflows"]
    )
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

    gate, agent, residue = (jobs[job_name] for job_name in ("gate", "agent", "residue"))
    assert "needs" not in gate and gate["runs-on"] == "aklr-shepherd"
    assert set(gate["outputs"]) == {"decided", "phase", "since", "until", "branch", "pr", "round", "final"}
    decide_step = next(step for step in gate["steps"] if step.get("id") == "phase")
    assert "${{" not in decide_step["run"]
    assert '"$BOOK_WEEK" phase "${given[@]}")' in decide_step["run"]
    assert 'gh run download "$VERIFY_RUN" -n book-verify-results' in decide_step["run"]
    assert '"$BOOK_WEEK" phase --results "$RUNNER_TEMP/results/results.json")' in decide_step["run"]
    assert "needs.gate.outputs.phase == 'open' || needs.gate.outputs.phase == 'update'" in agent["if"]
    assert set(jobs["safe_outputs"]["needs"]) >= {"gate", "residue"}
    assert "SHEPHERD_APP_PRIVATE_KEY" not in json.dumps(agent)
    residue_run = "\n".join(step.get("run", "") for step in residue["steps"])
    assert '"$VERIFY" residue --manifest "$RUNNER_TEMP/results/manifest.json"' in residue_run
    assert 'base=$(git merge-base "$before" origin/main)' in residue_run and "|| true" not in residue_run
    assert '"$VERIFY" forbidden --base "$base"' in residue_run
    assert '"$VERIFY" outside --base "$before"' in residue_run
    assert '"$VERIFY" uncovered --base "$base"' in residue_run
    (phase_step,) = [
        step for step in residue["steps"] if step.get("name") == "Write only what this phase writes"
    ]
    assert phase_step["env"]["TYPES"] == "${{ needs.agent.outputs.output_types }}"
    for phase, types, refused in (
        ("update", "push_to_pull_request_branch,create_pull_request", True),
        ("update", "push_to_pull_request_branch,update_pull_request", False),
        ("open", "create_pull_request", False),
        ("open", "create_pull_request,mark_pull_request_as_ready_for_review", True),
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
    assert '"$TOOLS/book_budget.py" > "$STATE_DIR/budget.txt"' in handover["run"]
    assert 'gh run download "$VERIFY_RUN" -n book-verify-results -D "$STATE_DIR/results"' in handover["run"]
    assert "|| true" not in handover["run"]
    for name in ("book_weekly.py", "book_budget.py", "book_redirect.py", "book_lint.py", "book_index.py"):
        assert (REPOSITORY / BOOK_DIR / "maintenance" / name).exists(), name
    (upload,) = [step for step in agent["steps"] if step.get("name") == "Upload the claims"]
    assert upload["with"]["name"] == "book-verify" and upload["if"] == "steps.claims.outputs.upload == 'true'"

    prompt = " ".join(prompt.split())
    assert "${{ needs.gate.outputs.since }}" in prompt and "${{ needs.gate.outputs.branch }}" in prompt
    assert "book_budget.py --check <base> --weekly" in prompt and "--check origin/main" not in prompt
    assert "--base origin/main" not in prompt
    assert "`<base>` is `git merge-base HEAD origin/main`, the `main` your branch started from" in prompt
    assert "A week's change leaves the book smaller than it found it, by no set amount" in prompt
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
    workflow = yaml.safe_load((WORKFLOWS_DIR / f"{VERIFY}.yaml").read_text())
    assert workflow["name"] == VERIFY and workflow["permissions"] == {"contents": "read"}
    assert workflow[True] == {
        "workflow_run": {"workflows": [BOOK], "types": ["completed"], "branches": ["main"]}
    }
    plan, gpu, report = (workflow["jobs"][name] for name in ("plan", "gpu", "report"))
    assert plan["if"] == "github.event.workflow_run.conclusion == 'success'"
    assert gpu["runs-on"] == "aklr-safe" and gpu["needs"] == "plan"
    assert gpu["env"]["AKLR_GPU_PRIORITY"] == "medium"
    assert (
        gpu["env"]["TIMEOUT_MINUTES"] >= 120
        and gpu["env"]["SAFE_TIMEOUT_MINUTES"] > gpu["env"]["TIMEOUT_MINUTES"]
    )
    (run,) = [step for step in gpu["steps"] if step.get("shell") == "bash .github/scripts/gpu_job.sh {0}"]
    assert run["env"]["PASS_ENV"] == "GITHUB_JOB AKLR_BASELINE_AITER VERIFY BOOK_HEAD BOOK_CLAIMS"
    pack = next(
        step for step in gpu["steps"] if step.get("name", "").startswith("Pack the pull request's head")
    )
    assert pack["env"]["HEAD_SHA"] == "${{ needs.plan.outputs.head }}" and '>> "$GITHUB_ENV"' in pack["run"]
    assert 'python3 "$VERIFY" check --manifest .book-verify/manifest.json' in run["run"]
    assert "left=$(( TIMEOUT_MINUTES - SECONDS / 60 - 10 ))" in run["run"]
    assert '--out "$REPORTS/book-verify" --minutes "$left" --run-minutes 30' in run["run"]
    assert "secrets." not in (WORKFLOWS_DIR / f"{VERIFY}.yaml").read_text()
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
    jobs = yaml.safe_load((WORKFLOWS_DIR / f"{VERIFY}.yaml").read_text())["jobs"]
    for job in ("plan", "gpu", "fallback"):
        runs = "\n".join(step.get("run", "") for step in jobs[job]["steps"])
        assert "corrections.tsv" in runs, job


def test_on_a_safe_node_the_gpu_check_takes_the_pull_requests_head_and_its_claims(tmp_path):
    """A SaFE pod checks out the run's commit, main's, with no claims: the step body takes the head and the claims
    BOOK_HEAD and BOOK_CLAIMS hand it, and leaves a workspace that has both as it is."""
    gpu = yaml.safe_load((WORKFLOWS_DIR / f"{VERIFY}.yaml").read_text())["jobs"]["gpu"]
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


def test_a_book_change_whose_agent_left_its_task_incomplete_fails():
    jobs = load_compiled_lock(BOOK)["jobs"]
    written = read_workflow_source(BOOK)[0]["jobs"]["incomplete"]
    assert written == read_workflow_source(UPGRADE)[0]["jobs"]["incomplete"]
    assert written["if"] in jobs["incomplete"]["if"]


STACKS = ("aiter", "sglang", "vllm")
PREPARE_JOBS = tuple(f"{stack}-prepare" for stack in STACKS)
GPU_VALIDATION_JOBS = tuple(f"{stack}-test" for stack in STACKS)
CONTAINER_JOBS = (*PREPARE_JOBS, "static-validation", *GPU_VALIDATION_JOBS)
STAGING = "aklr-ci-staging"


def ci_jobs():
    return yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())["jobs"]


def ci_step(job, name):
    return next(step for step in ci_jobs()[job]["steps"] if step.get("name") == name)


def run_step(step, cwd, **env):
    """A step's run script as GitHub Actions runs a bash step, with the given environment added."""
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def outputs_of(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()) if path.exists() else {}


def test_validation_jobs_run_in_their_stack_image_on_scale_set_runners_without_credentials():
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    for name in CONTAINER_JOBS:
        job = jobs[name]
        device = "gpu" if name in GPU_VALIDATION_JOBS else "cpu"
        assert job["runs-on"] == f"aklr-validation-{device}" + "${{ needs.code-lint.outputs.runner_suffix }}"
        # The scale set's job pod template gives the container its devices, shared memory and init.
        assert set(job["container"]) == {"image"}, name
        assert job["container"]["image"] == job["env"]["IMAGE"], name
        assert not {"permissions", "environment", "secrets"} & set(job), name
        assert "secrets." not in json.dumps(job), name
        (checkout,) = [step for step in job["steps"] if step["name"] == "Checkout source"]
        assert checkout["with"]["persist-credentials"] is False
    for stack in STACKS:
        image = "${{ needs.code-lint.outputs." + stack + "_image }}"
        for name in (f"{stack}-prepare", f"{stack}-test"):
            assert (jobs[name]["env"]["STACK"], jobs[name]["container"]["image"]) == (stack, image)


def test_each_gpu_job_needs_code_lint_its_own_prepare_job_and_every_static_shard_and_benches_its_planned_stack():
    jobs = ci_jobs()
    assert [jobs[name]["env"]["TESTS"] for name in PREPARE_JOBS] == [
        "tests/core tests/plugins/aiter tests/benchmarks",
        "tests/plugins/sglang",
        "tests/plugins/vllm",
    ]
    for stack in STACKS:
        prepare, test = jobs[f"{stack}-prepare"], jobs[f"{stack}-test"]
        assert prepare["needs"] == "code-lint"
        assert prepare["if"] == "needs.code-lint.outputs.gpu_enabled == 'true'"
        assert (prepare["steps"], prepare["outputs"]) == (
            jobs["aiter-prepare"]["steps"],
            jobs["aiter-prepare"]["outputs"],
        )
        assert prepare["env"]["VALIDATE"] == "${{ needs.code-lint.outputs." + stack + "_bench }}"
        # A GPU job starts only once every static shard succeeded: each shard's Triton cache is final then.
        assert test["needs"] == ["code-lint", f"{stack}-prepare", "static-validation"]
        assert test["if"] == (
            f"needs.code-lint.outputs.gpu_enabled == 'true' && needs.code-lint.outputs.{stack}_bench == 'true'"
        )
        assert (
            test["env"]["CACHE_ARTIFACT_ID"] == "${{ needs." + stack + "-prepare.outputs.cache_artifact_id }}"
        )
        assert test["steps"] == jobs["aiter-test"]["steps"]
        # The cache is bound to AKLR_BASELINE_AITER: the prepare job and its GPU job set the same one.
        assert prepare["env"].get("AKLR_BASELINE_AITER") == test["env"].get("AKLR_BASELINE_AITER")
    assert jobs["aiter-test"]["env"]["AKLR_BASELINE_AITER"] == "${{ needs.code-lint.outputs.aiter }}"
    static = jobs["static-validation"]
    assert static["needs"] == "code-lint"
    assert static["strategy"] == {
        "fail-fast": False,
        "matrix": "${{ fromJSON(needs.code-lint.outputs.static_matrix) }}",
    }
    # validation_job.sh knows each job by its device and, on a CPU, by whether it has a shard.
    steps = {
        "aiter-prepare": ("Run unit tests and the CPU precompile", "cpu", None),
        "static-validation": (
            "Sanitize and verify the shard",
            "cpu",
            "${{ matrix.index }}/${{ matrix.count }}",
        ),
        "aiter-test": ("Bench (gpu)", "gpu", None),
    }
    for job, (name, device, shard) in steps.items():
        step_env = ci_step(job, name)["env"]
        assert (step_env["JOB_DEVICE"], step_env.get("SHARD")) == (device, shard), job
        assert "STAGE" not in step_env and "STAGE" not in jobs[job]["env"], job
    assert not {"SHARD_INDEX", "SHARD_COUNT"} & set(static["env"])


def test_ci_is_dispatched_with_a_priority_and_a_pull_request_validates_with_ci_gpu_or_its_alias():
    workflow = yaml.safe_load((WORKFLOWS_DIR / "ci.yaml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"gpu_priority", "full_lint"}
    assert inputs["gpu_priority"]["options"] == ["medium", "high"]
    assert "ci:priority-high" in workflow["env"]["AKLR_GPU_PRIORITY"]
    code_lint = workflow["jobs"]["code-lint"]
    for label in ("'ci:gpu'", "'ci:gpu-direct'"):
        assert (
            f"contains(github.event.pull_request.labels.*.name, {label})" in code_lint["env"]["GPU_ENABLED"]
        )
    assert code_lint["outputs"]["runner_suffix"] == "${{ env.AKLR_GPU_PRIORITY == 'high' && '-high' || '' }}"


def test_only_code_lints_audit_takes_the_bots_measured_edits():
    jobs = ci_jobs()
    audit = ci_step("code-lint", "Audit gate")
    assert audit["env"]["MEASURED_BY_BOT"] == "${{ steps.lint.outputs.measured_by_bot }}"
    assert "--allow-measured-edits" in audit["run"]
    assert "measured_by_bot" not in jobs["code-lint"]["outputs"]
    for name in CONTAINER_JOBS:
        assert "measured" not in json.dumps(jobs[name]).lower(), name


def test_after_validation_every_step_runs_unless_the_job_is_cancelled_or_staging_was_refused():
    jobs = ci_jobs()
    for name in CONTAINER_JOBS:
        steps = jobs[name]["steps"]
        staged = next(index for index, step in enumerate(steps) if step["name"].startswith("Stage the"))
        assert all("if" not in step for step in steps[:staged]), name
        assert (steps[staged]["id"], steps[staged]["if"]) == ("stage", "${{ !cancelled() }}"), name
        # A refused staging path, such as a PR's symlink, is never summarized or uploaded.
        after = "${{ !cancelled() && steps.stage.outcome == 'success'"
        assert all(step["if"].startswith(after) for step in steps[staged + 1 :]), name
    assert jobs["coverage-report"]["if"] == "${{ !cancelled() }}"


def test_a_validation_job_uploads_from_the_staging_directory_and_fails_without_its_files():
    jobs = ci_jobs()
    for name in CONTAINER_JOBS:
        for step in jobs[name]["steps"]:
            if "upload-artifact" in step.get("uses", ""):
                # upload-artifact v4 leaves out hidden files: the staging directory's name has no leading dot.
                assert step["with"]["path"].startswith(f"{STAGING}/"), step["name"]
                expected = "warn" if step["with"]["name"].startswith("unittest-") else "error"
                assert step["with"]["if-no-files-found"] == expected, step["name"]


GATE_PASSES = {
    "LINT": "success",
    "GPU_ENABLED": "true",
    "HAS_BENCH_PATHS": "true",
    "AITER_BENCH": "true",
    "SGLANG_BENCH": "true",
    "VLLM_BENCH": "true",
    "AITER_PREPARE": "success",
    "SGLANG_PREPARE": "success",
    "VLLM_PREPARE": "success",
    "STATIC_RESULT": "success",
    "COVERAGE": "aiter-prepare=coverage-aiter-cpu-1 sglang-prepare=coverage-sglang-cpu-2 vllm-prepare=coverage-vllm-cpu-1",
    "CACHES": "aiter-prepare=11 sglang-prepare=12 vllm-prepare=13",
    "AITER_TEST": "success",
    "SGLANG_TEST": "success",
    "VLLM_TEST": "success",
}
SGLANG_ONLY = {
    "AITER_BENCH": "false",
    "VLLM_BENCH": "false",
    "AITER_TEST": "skipped",
    "VLLM_TEST": "skipped",
    "CACHES": "aiter-prepare= sglang-prepare=12 vllm-prepare=",
}
NO_BENCH = {
    "HAS_BENCH_PATHS": "false",
    "AITER_BENCH": "false",
    "SGLANG_BENCH": "false",
    "VLLM_BENCH": "false",
    "STATIC_RESULT": "skipped",
    "AITER_TEST": "skipped",
    "SGLANG_TEST": "skipped",
    "VLLM_TEST": "skipped",
    "CACHES": "aiter-prepare= sglang-prepare= vllm-prepare=",
}
NO_GPU = NO_BENCH | {
    "GPU_ENABLED": "false",
    "AITER_PREPARE": "skipped",
    "SGLANG_PREPARE": "skipped",
    "VLLM_PREPARE": "skipped",
    "COVERAGE": "aiter-prepare= sglang-prepare= vllm-prepare=",
}


@pytest.mark.parametrize(
    ("change", "passes", "error"),
    [
        ({}, True, None),
        ({"SGLANG_PREPARE": "failure"}, False, "sglang-prepare: failed"),
        ({"STATIC_RESULT": "failure"}, False, "static-validation: failed"),
        ({"VLLM_TEST": "cancelled"}, False, "vllm-test: cancelled"),
        (SGLANG_ONLY, True, None),
        (SGLANG_ONLY | {"AITER_TEST": "success"}, False, "aiter-test: ran, not planned"),
        ({"VLLM_TEST": "skipped"}, False, "vllm-test: skipped, not planned"),
        (NO_BENCH, True, None),
        ({"STATIC_RESULT": "skipped"}, False, "static-validation: skipped, not planned"),
        (NO_GPU, True, None),
        (
            {
                "COVERAGE": "aiter-prepare=coverage-aiter-cpu-1 sglang-prepare=coverage-sglang-cpu-2 vllm-prepare="
            },
            False,
            "vllm-prepare uploaded no coverage",
        ),
        (
            {"CACHES": "aiter-prepare=11 sglang-prepare= vllm-prepare=13"},
            False,
            "sglang-prepare uploaded no bench cache",
        ),
        ({"LINT": "failure"}, False, "code-lint: failed"),
    ],
    ids=[
        "all_passed",
        "prepare_failed",
        "static_failed",
        "gpu_cancelled",
        "one_stack_benched",
        "unplanned_stack_benched",
        "gpu_skipped_unplanned",
        "nothing_to_bench",
        "static_skipped_unplanned",
        "validation_disabled",
        "prepare_without_coverage",
        "benched_stack_without_cache",
        "lint_failed",
    ],
)
def test_the_overall_ci_gate_tells_failures_planned_skips_and_cancellations_apart(
    tmp_path, change, passes, error
):
    coverage = ci_jobs()["coverage-report"]
    assert set(coverage["needs"]) == {"code-lint", *PREPARE_JOBS, "static-validation", *GPU_VALIDATION_JOBS}
    gate = next(step for step in coverage["steps"] if step.get("name") == "Enforce the overall CI result")
    assert gate["env"]["STATIC_RESULT"] == "${{ needs.static-validation.result }}"
    done = run_step(
        gate, tmp_path, **(GATE_PASSES | change), GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md")
    )
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert (error is None and "::error::" not in done.stdout) or f"::error::{error}" in done.stdout


def test_coverage_report_downloads_only_the_coverage_each_prepare_job_uploaded():
    steps = ci_jobs()["coverage-report"]["steps"]
    downloads = [step for step in steps if "download-artifact" in step.get("uses", "")]
    assert len(downloads) == len(PREPARE_JOBS)
    for job, step in zip(PREPARE_JOBS, downloads, strict=True):
        output = f"needs.{job}.outputs.coverage"
        assert step["if"].endswith(f"&& {output} != ''")
        assert step["with"] == {"name": f"${{{{ {output} }}}}", "path": "coverage-artifacts"}
    (upload,) = [step for step in steps if step.get("id") == "upload_combined"]
    assert upload["with"]["name"] == "visual-coverage-${{ github.run_attempt }}"


def shard(stack, index, count):
    return {"stack": stack, "index": index, "count": count}


@pytest.mark.parametrize(
    ("has_bench_paths", "plan", "benched", "error"),
    [
        ("true", {"include": [shard("sglang", 0, 2), shard("sglang", 1, 2)]}, {"sglang"}, None),
        ("true", {"include": [shard("aiter", 0, 1), shard("vllm", 0, 1)]}, {"aiter", "vllm"}, None),
        ("false", None, set(), None),
        ("true", {"include": []}, None, "The validation plan has no shard or names an unknown stack"),
        (
            "true",
            {"include": [shard("rocm", 0, 1)]},
            None,
            "The validation plan has no shard or names an unknown stack",
        ),
    ],
    ids=["one_stack", "two_stacks", "nothing_to_bench", "empty_plan", "unknown_stack"],
)
def test_code_lint_plans_the_shards_and_the_stacks_that_bench(
    tmp_path, has_bench_paths, plan, benched, error
):
    scripts = tmp_path / ".github/scripts"
    scripts.mkdir(parents=True)
    # Without bench paths the step must not plan: a call would fail. The planner takes the audit report alone
    # and imports aklr from the checkout.
    body = (
        "import os, sys\n"
        "assert sys.argv[1:] == ['--report', 'report.json'], sys.argv\n"
        "assert os.environ.get('PYTHONPATH') == '.', os.environ.get('PYTHONPATH')\n"
        f"print({json.dumps(json.dumps(plan))})\n"
        if plan
        else "raise SystemExit(1)\n"
    )
    (scripts / "validation_shards.py").write_text(body)
    outputs = tmp_path / "outputs"
    done = run_step(
        ci_step("code-lint", "Plan validation"),
        tmp_path,
        HAS_BENCH_PATHS=has_bench_paths,
        AUDIT_REPORT="report.json",
        GITHUB_OUTPUT=str(outputs),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
    )
    if error:
        assert done.returncode != 0 and f"::error::{error}" in done.stdout
        return
    assert done.returncode == 0, done.stdout + done.stderr
    planned = outputs_of(outputs)
    assert json.loads(planned["static_matrix"]) == (plan or {"include": []})
    assert {stack for stack in STACKS if planned[f"{stack}_bench"] == "true"} == benched
    assert {stack for stack in STACKS if planned[f"{stack}_bench"] == "false"} == set(STACKS) - benched


def pinned(repository, tag, digest):
    return f"{repository}:{tag}@sha256:{digest * 64}"


BASE_STACK = {
    "sglang_image": pinned("lmsysorg/sglang", "v1", "a"),
    "vllm_image": pinned("vllm/vllm-openai-rocm", "v1", "b"),
    "aiter_image": pinned("lmsysorg/sglang", "v1", "a"),
    "aiter": "c" * 40,
}


@pytest.mark.parametrize(
    ("change", "pull_request", "error"),
    [
        ({"sglang_image": pinned("lmsysorg/sglang", "v2", "d")}, True, None),
        ({"sglang_image": pinned("example/sglang", "v1", "d")}, False, None),
        (
            {"sglang_image": pinned("example/sglang", "v1", "d")},
            True,
            "stack.json sglang_image: example/sglang is not",
        ),
        ({"vllm_image": "vllm/vllm-openai-rocm:v2"}, True, "stack.json vllm_image"),
        ({"aiter_image": "lmsysorg/sglang@sha256:" + "a" * 64}, False, "stack.json aiter_image"),
    ],
    ids=["upgrade_in_a_known_repository", "push_of_a_new_repository", "new_repository", "tag_only", "no_tag"],
)
def test_a_pull_request_runs_only_digest_pinned_images_of_repositories_its_base_names(
    tmp_path, change, pull_request, error
):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (tmp_path / "stack.json").write_text(json.dumps(BASE_STACK))
    git("add", "stack.json")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD").strip()
    (tmp_path / "stack.json").write_text(json.dumps(BASE_STACK | change))
    outputs = tmp_path / "outputs"
    done = run_step(
        ci_step("code-lint", "Read stack.json"),
        tmp_path,
        TRUSTED_REF=base if pull_request else "",
        GITHUB_OUTPUT=str(outputs),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
    )
    if error:
        assert done.returncode != 0 and f"::error::{error}" in done.stdout, done.stdout + done.stderr
        return
    assert done.returncode == 0, done.stdout + done.stderr
    stack = BASE_STACK | change
    assert outputs_of(outputs) == {
        key: stack[key] for key in ("sglang_image", "vllm_image", "aiter_image", "aiter")
    }


STAGING_STEPS = (
    ("aiter-prepare", "Stage the reports and the bench cache for upload"),
    ("static-validation", "Stage the reports and the static Triton cache for upload"),
    ("aiter-test", "Stage the reports for upload"),
)


@pytest.mark.parametrize(("job", "name"), STAGING_STEPS, ids=["prepare", "static", "gpu"])
@pytest.mark.parametrize("held", ["directory", "symlink"])
def test_staging_refuses_a_path_the_checkout_already_holds(tmp_path, job, name, held):
    checkout, temp, outside = tmp_path / "checkout", tmp_path / "temp", tmp_path / "outside"
    for directory in (checkout, temp / "gpu-reports", outside):
        directory.mkdir(parents=True)
    if held == "symlink":
        (checkout / STAGING).symlink_to(outside)
    else:
        (checkout / STAGING).mkdir()
    done = run_step(ci_step(job, name), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode != 0 and f"::error::The checkout already holds {STAGING}" in done.stdout
    assert (temp / "gpu-reports").is_dir() and not any(outside.iterdir())


@pytest.mark.parametrize(("job", "name"), STAGING_STEPS, ids=["prepare", "static", "gpu"])
def test_staging_moves_the_reports_a_prepare_jobs_bench_cache_and_a_static_shards_triton_cache(
    tmp_path, job, name
):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    checkout.mkdir()
    (temp / "gpu-reports").mkdir(parents=True)
    (temp / "gpu-reports/summary.md").write_text("summary\n")
    for cache in ("precompile", "static-triton"):
        (temp / cache).mkdir()
        (temp / cache / "manifest.json").write_text("{}")
    done = run_step(ci_step(job, name), checkout, RUNNER_TEMP=str(temp), VALIDATION="success")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (checkout / STAGING / "reports/summary.md").read_text() == "summary\n"
    assert (checkout / STAGING / "precompile/manifest.json").exists() is (job == "aiter-prepare")
    assert (checkout / STAGING / "static-triton/manifest.json").exists() is (job == "static-validation")


@pytest.mark.parametrize("outcome", ["failure", "cancelled", ""])
def test_a_static_shard_stages_its_reports_but_not_its_triton_cache_unless_validation_succeeded(
    tmp_path, outcome
):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    checkout.mkdir()
    (temp / "gpu-reports/report").mkdir(parents=True)
    (temp / "static-triton").mkdir()
    (temp / "static-triton/manifest.json").write_text("{}")
    step = ci_step("static-validation", "Stage the reports and the static Triton cache for upload")
    assert step["env"] == {"VALIDATION": "${{ steps.validate.outcome }}"}
    done = run_step(step, checkout, RUNNER_TEMP=str(temp), VALIDATION=outcome)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (checkout / STAGING / "reports/report").is_dir()
    assert not (checkout / STAGING / "static-triton").exists()


def test_a_static_shard_hands_validation_its_triton_cache_directory_outside_the_checkout(tmp_path):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    temp.mkdir()
    (checkout / ".github/scripts/validation_job.sh").write_text(
        'echo "$STATIC_TRITON_DIR" > "$RUNNER_TEMP/seen"\n'
    )
    step = ci_step("static-validation", "Sanitize and verify the shard")
    assert step["id"] == "validate"
    done = run_step(step, checkout, RUNNER_TEMP=str(temp))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (temp / "seen").read_text() == f"{temp}/static-triton\n"


def test_a_static_shard_uploads_its_triton_cache_under_its_stack_attempt_and_shard_only_after_validation():
    step = ci_step("static-validation", "Upload the static Triton cache (${{ env.STATIC_TRITON_ARTIFACT }})")
    assert step["if"] == (
        "${{ !cancelled() && steps.stage.outcome == 'success' && steps.validate.outcome == 'success' }}"
    )
    assert step["with"] == {
        "name": "${{ env.STATIC_TRITON_ARTIFACT }}",
        "path": f"{STAGING}/static-triton/",
        "retention-days": 7,
        "if-no-files-found": "error",
    }
    assert ci_jobs()["static-validation"]["env"]["STATIC_TRITON_ARTIFACT"] == (
        "static-triton-${{ matrix.stack }}-${{ github.run_attempt }}-${{ matrix.index }}of${{ matrix.count }}"
    )


def test_a_gpu_job_downloads_every_static_triton_cache_of_its_stack_and_attempt_each_to_its_own_directory():
    steps = ci_jobs()["vllm-test"]["steps"]
    names = [step["name"] for step in steps]
    download = ci_step("vllm-test", "Download the static Triton caches")
    assert names.index("Require the prepare job's bench cache") < names.index(download["name"])
    assert names.index(download["name"]) < names.index("Bench (gpu)")
    # A pattern, with merge-multiple left false, extracts each artifact into path/<name>, and matching
    # none (a shard of an earlier attempt, kept by a partial rerun) downloads nothing and succeeds.
    assert download["with"] == {
        "pattern": "static-triton-${{ env.STACK }}-${{ github.run_attempt }}-*",
        "path": f"{STAGING}/static-triton",
    }
    pattern = download["with"]["pattern"].replace("${{ env.STACK }}", "vllm")
    pattern = pattern.replace("${{ github.run_attempt }}", "2")
    run_artifacts = {
        "static-triton-vllm-2-0of3": True,
        "static-triton-vllm-2-2of3": True,
        "static-triton-vllm-1-1of3": False,
        "static-triton-vllm-12-0of3": False,
        "static-triton-sglang-2-0of3": False,
        "bench-cache-vllm-2": False,
    }
    assert {name: fnmatch.fnmatchcase(name, pattern) for name in run_artifacts} == run_artifacts


@pytest.mark.parametrize(
    ("artifact_id", "held", "error"),
    [
        ("123", False, None),
        ("", False, "sglang-prepare uploaded no bench cache"),
        ("123", True, f"The checkout already holds {STAGING}"),
    ],
    ids=["uploaded", "no_cache", "staging_held"],
)
def test_a_gpu_job_requires_its_prepare_jobs_cache_before_any_download(tmp_path, artifact_id, held, error):
    if held:
        (tmp_path / STAGING).mkdir()
    done = run_step(
        ci_step("sglang-test", "Require the prepare job's bench cache"),
        tmp_path,
        CACHE_ARTIFACT_ID=artifact_id,
        STACK="sglang",
    )
    assert (done.returncode == 0) is (error is None), done.stdout + done.stderr
    assert error is None or f"::error::{error}" in done.stdout
    download = ci_step("sglang-test", "Download the bench cache")
    # An ID download extracts into a directory named after the artifact unless merge-multiple is set.
    assert download["with"] == {
        "artifact-ids": "${{ env.CACHE_ARTIFACT_ID }}",
        "merge-multiple": True,
        "path": f"{STAGING}/precompile",
    }


@pytest.mark.parametrize("shards", [("static-triton-vllm-1-0of2", "static-triton-vllm-1-1of2"), ()])
def test_a_gpu_job_hands_validation_its_caches_from_outside_the_checkout(tmp_path, shards):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    temp.mkdir()
    # validation_job.sh sees no staging directory in the checkout, the cache in PRECOMPILE_DIR and each
    # static shard's Triton cache in its own directory of STATIC_TRITON_DIR, absent when none was downloaded.
    (checkout / ".github/scripts/validation_job.sh").write_text(
        f'set -e\n[[ ! -e {STAGING} ]]\nls "$PRECOMPILE_DIR" > "$RUNNER_TEMP/seen"\n'
        '[[ $STATIC_TRITON_DIR == "$RUNNER_TEMP/static-triton" ]]\n'
        '[[ ! -e $STATIC_TRITON_DIR ]] || find "$STATIC_TRITON_DIR" -type f | sort > "$RUNNER_TEMP/static"\n'
        'touch "$RUNNER_TEMP/static"\n'
    )
    (checkout / STAGING / "precompile").mkdir(parents=True)
    for name in ("manifest.json", "bench-cache.tar"):
        (checkout / STAGING / "precompile" / name).write_text(name)
        for shard in shards:
            (checkout / STAGING / "static-triton" / shard).mkdir(parents=True, exist_ok=True)
            (checkout / STAGING / "static-triton" / shard / name).write_text(name)
    done = run_step(ci_step("vllm-test", "Bench (gpu)"), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (temp / "seen").read_text() == "bench-cache.tar\nmanifest.json\n"
    assert (temp / "static").read_text().splitlines() == [
        f"{temp}/static-triton/{shard}/{name}"
        for shard in shards
        for name in ("bench-cache.tar", "manifest.json")
    ]
    assert not (checkout / STAGING).exists()


def test_a_gpu_job_refuses_a_static_triton_directory_that_already_exists(tmp_path):
    checkout, temp = tmp_path / "checkout", tmp_path / "temp"
    (checkout / ".github/scripts").mkdir(parents=True)
    (checkout / ".github/scripts/validation_job.sh").write_text('touch "$RUNNER_TEMP/ran"\n')
    (checkout / STAGING / "precompile").mkdir(parents=True)
    (checkout / STAGING / "static-triton/static-triton-vllm-1-0of1").mkdir(parents=True)
    (temp / "static-triton").mkdir(parents=True)
    done = run_step(ci_step("vllm-test", "Bench (gpu)"), checkout, RUNNER_TEMP=str(temp))
    assert done.returncode != 0 and f"::error::{temp}/static-triton already exists" in done.stdout
    assert not (temp / "ran").exists()


@pytest.mark.parametrize(
    ("benched", "published"),
    [(("sglang",), True), (STACKS, True), ((), False)],
    ids=["one_stack", "every_stack", "nothing_to_bench"],
)
def test_only_planned_stacks_bench_and_main_publishes_what_they_measured(benched, published):
    jobs = ci_jobs()
    outputs = {
        "code-lint": {"gpu_enabled": "true"}
        | {f"{stack}_bench": str(stack in benched).lower() for stack in STACKS}
    }
    results = {"code-lint": "success"} | dict.fromkeys(PREPARE_JOBS, "success")
    results["static-validation"] = "failure"
    assert not any(job_runs(jobs[name], results, outputs) for name in GPU_VALIDATION_JOBS)
    results["static-validation"] = "success" if benched else "skipped"
    for name in GPU_VALIDATION_JOBS:
        results[name] = "success" if job_runs(jobs[name], results, outputs) else "skipped"
    assert [name for name in GPU_VALIDATION_JOBS if results[name] == "success"] == [
        f"{s}-test" for s in benched
    ]
    main_push = "github.event_name == 'push' && github.ref == 'refs/heads/main' && vars.AKLR_BOT_LOGIN != ''"
    for name in ("publish-measurement", "publish-kernels"):
        job = jobs[name]
        assert main_push in job["if"], name
        runs = job_runs(job | {"if": job["if"].replace(main_push, "!cancelled()")}, results, outputs)
        results[name] = "success" if runs else "skipped"
    assert (results["publish-measurement"] == "success") is published
    assert results["publish-kernels"] == "success"


def test_publish_measurement_downloads_the_report_each_gpu_job_says_it_uploaded():
    publish = ci_jobs()["publish-measurement"]
    downloads = [step for step in publish["steps"] if "download-artifact" in step.get("uses", "")]
    for job, step in zip(GPU_VALIDATION_JOBS, downloads, strict=True):
        output = f"needs.{job}.outputs.report_artifact"
        assert step["if"] == f"{output} != ''" and step["continue-on-error"] is True
        assert step["with"]["name"] == f"${{{{ {output} }}}}"


def write_report(directory, conclusion, validators):
    directory.mkdir(parents=True)
    (directory / "report.md").write_text(f"## AKLR validation: {conclusion}\n\n" + "| row |\n" * 200_000)
    (directory / "report.json").write_text(json.dumps({"head_sha": "a" * 40, "validators": validators}))


def summarize(tmp_path, report, artifact):
    """validation_job.sh's summarize on one report directory: its exit code, its output and the summary lines."""
    body = (REPOSITORY / ".github/scripts/validation_job.sh").read_text()
    function = re.search(r"\n(summarize\(\) \{\n.*?\n\}\n)", body, re.DOTALL)[1]
    reports = tmp_path / "reports"
    reports.mkdir(exist_ok=True)
    done = subprocess.run(
        ["bash", "-c", function + 'summarize "$@"', "summarize", str(report), artifact],
        env={**os.environ, "reports": str(reports)},
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stdout, (reports / "summary.md").read_text()


def test_the_job_summary_shows_each_reports_conclusion_validators_and_artifact(tmp_path):
    report = tmp_path / "report"
    bench = {
        "name": "bench",
        "status": "failed",
        "findings": [{}, {}],
        "elapsed_secs": 2469.94,
        "gpu_utilization": {"window_secs": 2400.0, "samples": 160, "busy_percent": {"0": 60.0, "1": 70.0}},
    }
    write_report(report, "failed", [bench, {"name": "sanitize", "status": "skipped", "findings": []}])
    code, _, shown = summarize(tmp_path, report, "validation-report-aiter-test-2")
    assert code == 0
    assert len(shown) < 2000
    assert (
        "**AKLR validation: failed** · artifact `validation-report-aiter-test-2` · head `aaaaaaaaaaaa`"
        in shown
    )
    assert "| bench | failed | 2 | 2469.9 |" in shown.splitlines()
    assert "| sanitize | skipped | 0 | - |" in shown.splitlines()
    assert "GPU busy 65.0% on average over 2 devices" in shown


@pytest.mark.parametrize("lost", ["report.md", "report.json", "the directory"])
def test_a_validation_that_left_an_incomplete_report_fails_with_an_error(tmp_path, lost):
    report = tmp_path / "report"
    write_report(report, "passed", [])
    if lost == "the directory":
        shutil.rmtree(report)
    else:
        (report / lost).unlink()
    code, output, shown = summarize(tmp_path, report, "validation-check-cpu-sglang-2")
    assert code != 0
    assert "::error::validation-check-cpu-sglang-2" in output
    assert "`validation-check-cpu-sglang-2`: no complete report" in shown


def test_the_summarize_step_copies_the_short_summary_only(tmp_path):
    step = ci_step("static-validation", "Summarize")
    reports = tmp_path / STAGING / "reports"
    write_report(reports / "report", "passed", [])
    (reports / "summary.md").write_text("**AKLR validation: passed** · artifact `x`\n")
    summary = tmp_path / "summary.md"
    done = run_step(step, tmp_path, GITHUB_STEP_SUMMARY=str(summary), PR_HEAD="b" * 40)
    assert done.returncode == 0, done.stdout + done.stderr
    assert summary.read_text() == f"PR head: `{'b' * 40}`\n**AKLR validation: passed** · artifact `x`\n"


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
    python = re.sub(r"needs\.([\w-]+)\.result", r"R('\1')", python)
    python = re.sub(r"needs\.([\w-]+)\.outputs\.(\w+)", r"O('\1', '\2')", python)
    python = python.replace("!cancelled()", "True").replace("always()", "True")
    python = python.replace("&&", " and ").replace("||", " or ")
    scope = {
        "R": lambda name: results[name],
        "O": lambda name, key: outputs.get(name, {}).get(key, ""),
        "ALL": [results[name] for name in needs],
        "contains": lambda haystack, needle: needle in haystack,
        "fromJSON": json.loads,
        "True": True,
    }
    return bool(eval(python, {"__builtins__": {}}, scope))  # noqa: S307 - the lock's own expressions


@pytest.mark.parametrize(
    ("case", "agent", "residue", "types", "writes", "fails"),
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
def test_a_run_cut_off_or_refused_writes_nothing_and_fails(case, agent, residue, types, writes, fails):
    jobs = yaml.safe_load((WORKFLOWS_DIR / f"{BOOK}.lock.yml").read_text())["jobs"]
    results = {"pre_activation": "success", "activation": "success", "gate": "success", "agent": agent}
    outputs = {
        "gate": {"phase": "open"},
        "agent": {"output_types": types},
        "detection": {"detection_success": "true"},
    }
    for name in ("detection", "residue", "safe_outputs", "push_refused", "incomplete"):
        if not job_runs(jobs[name], results, outputs):
            results[name] = "skipped"
        elif name == "residue" and residue:
            results[name] = residue
        elif name == "push_refused":
            results[name] = "failure"  # it fails whenever it runs
        else:
            results[name] = "success"
    assert (results["safe_outputs"] == "success") is writes, case
    assert ("failure" in results.values()) is fails, case
    hand_over = next(
        step for step in jobs["agent"]["steps"] if step.get("name") == "Hand the claims to the GPU check"
    )
    assert "always()" not in str(hand_over.get("if", "")), "a cut-off run hands no claims to the GPU check"
