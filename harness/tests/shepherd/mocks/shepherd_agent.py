"""The real agents of the inference scenario: their prompt, their model and gh-aw's tools for them, in a container without
credentials for GitHub. What an agent asks gh-aw to do is returned, and nothing of it is done.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml
from common.request.dashboard import MARKER
from common.request.dispatch import Request
from common.request.evidence import save_evidence
from mocks.inference_request import BRANCH, ROOT, SHEPHERD, git
from scenarios.inference.hotspot_status import save_status

# The image of Shepherd's runner, or another one with git, jq and Python.
IMAGE = os.environ.get("SHEPHERD_IMAGE", "aklr-shepherd-runner:latest")
# `none` for a claude that calls no model.
NETWORK = os.environ.get("SHEPHERD_AGENT_NETWORK", "bridge")
MAX_DOLLARS = 15
# As scenarios/inference/prepare_round.sh, which also reads GitHub.
SETUP_SHEPHERD = """
newest=$(find /tmp/gh-aw/agent/evidence -path '*/traces/tracelens_commit' | sort -V | tail -n 1)
[[ -z $newest ]] || harness/skills/diagnose-inference/scripts/install_tracelens.sh "$(< "$newest")"
"""
EXPRESSIONS = {
    "github.repository": "o/r",
    "github.run_id": "1000",
    "inputs.issue": "42",
    "inputs.targets": "",
}
NOTE = """
# This round

The `github` and `agentic-workflows` tools, web search and web fetching are not available in this round, and `gh` has no login. The issue with its comments is
in `/tmp/gh-aw/agent/evidence/issue.json`. The logs of the runs cannot be read. Kernels and interfaces below `aklr/plugins/replay/`
have placeholders for their sources, and the hashes of versions in the evidence are not in this checkout. Everything else is as
described. The ledgers are empty.
"""
SCRIPT = """
set -euo pipefail
node -e 'require("/gh-aw/generate_safe_outputs_tools.cjs").main()' > /tmp/gh-aw/tools.log 2>&1
eval "$SETUP"
claude -p --model "$MODEL" --max-budget-usd "$MAX_DOLLARS" --permission-mode dontAsk \
  --allowedTools Bash Read Grep Glob Edit Write Task Skill mcp__safeoutputs \
  --disallowedTools WebFetch WebSearch --strict-mcp-config --mcp-config /tmp/gh-aw/mcp.json \
  --settings '{"disableAllHooks": true}' --output-format json < /tmp/gh-aw/prompt.md > /tmp/gh-aw/answer.json
"""


def read_source(path):
    """The settings and the prompt of an agentic workflow."""
    _, settings, prompt = path.read_text().split("---\n", 2)
    return yaml.safe_load(settings), prompt.split("## agent:")[0]


def read_shepherd(scenario="inference"):
    """The settings that the Shepherd of every scenario shares, and the prompt as gh-aw joins it: the shared part, then its own."""
    settings, shared = read_source(SHEPHERD / "workflows/shared/shepherd-scenario.md")
    _, own = read_source(SHEPHERD / f"workflows/{scenario}-orchestrator.md")
    return settings, shared + own


def ask_shepherd_agent(github, directory, issue):
    """What Shepherd asks for, as gh-aw's items, when it finds the request as it is on `github` now."""
    shared = directory / "gh-aw"
    evidence = shared / "agent/evidence"
    save_evidence(Request(github, 42), evidence)
    save_status(github, 42, evidence / "hotspot_status.json")
    comments = [comment for comment in github.comments if not comment["body"].startswith(MARKER)]
    (evidence / "issue.json").write_text(json.dumps({**issue, "number": 42, "comments": comments}, indent=2))
    create_checkout(directory, github.request)
    return run_agent(directory, "inference-orchestrator", read_shepherd(), EXPRESSIONS, SETUP_SHEPHERD, NOTE)


def ask_plugin_agent(github, directory, target):
    """What add-aklr-plugin.md leaves in the workspace for the target, as gh-aw's items."""
    create_checkout(directory, github.request)
    source = read_source(SHEPHERD / "workflows/add-aklr-plugin.md")
    (setup,) = [step["run"] for step in source[0]["steps"]]
    (directory / "gh-aw").mkdir()
    inputs = {"inputs.target": json.dumps(target), "inputs.directory": f"interface-{target['id']}"}
    return run_agent(directory, "add-aklr-plugin", source, inputs, setup)


def run_agent(directory, name, source, expressions, setup, note=""):
    """Run the agent of a compiled workflow in the checkout, after its steps. Returns what it asked for."""
    shared = directory / "gh-aw"
    settings, prompt = source
    prompt = re.sub(r"\$\{\{ (.+?) \}\}", lambda match: expressions[match[1]], prompt)
    (shared / "prompt.md").write_text(prompt + note)
    environment = {**create_tools(shared, name), "SETUP": setup}
    run_model(directory, environment, settings)
    outputs = shared / "outputs.jsonl"
    return [json.loads(line) for line in outputs.read_text().splitlines()] if outputs.is_file() else []


def create_checkout(directory, request):
    """A clone of the repository with the changes that are not committed yet, and with the request's branch if it has one."""
    origin, workspace = directory / "origin", directory / "workspace"
    git(ROOT, "clone", "-q", "--depth", "1", f"file://{ROOT}", origin)
    git(origin, "checkout", "-qB", "main")
    copy_files(git(ROOT, "ls-files", "--modified", "--others", "--exclude-standard"), ROOT, origin)
    commit_all(origin, "changes")
    if git(request.origin, "branch", "--list", BRANCH):
        git(origin, "checkout", "-qb", "shepherd/inference-42")
        version = directory / "version"
        git(ROOT, "clone", "-qb", BRANCH, request.origin, version)
        copy_files(git(version, "diff", "--name-only", "origin/main"), version, origin)
        commit_all(origin, "the kept kernels and interfaces")
        git(origin, "checkout", "-q", "main")
    git(ROOT, "clone", "-q", origin, workspace)
    git(workspace, "remote", "set-url", "origin", "/origin")


def copy_files(names, source, target):
    for name in names.splitlines():
        (target / name).unlink(missing_ok=True)
        if (source / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source / name, target / name)


def commit_all(directory, message):
    git(directory, "add", "--all")
    git(directory, "commit", "-q", "--allow-empty", "-m", message)


def create_tools(shared, name):
    """Write what the compiled workflow gives gh-aw's server. Returns the environment of the container."""
    workflow = yaml.safe_load((ROOT / f".github/workflows/{name}.lock.yml").read_text())
    steps = {step.get("name"): step.get("env", {}) for step in workflow["jobs"]["agent"]["steps"]}
    config = steps["Generate Safe Outputs Config"]["GH_AW_SAFE_OUTPUTS_CONFIG"]
    (shared / "config.json").write_text(config.replace("${GH_AW_INPUT_ISSUE}", "42"))
    environment = {
        "GH_AW_SAFE_OUTPUTS": "/tmp/gh-aw/outputs.jsonl",
        "GH_AW_SAFE_OUTPUTS_CONFIG_PATH": "/tmp/gh-aw/config.json",
        "GH_AW_SAFE_OUTPUTS_TOOLS_PATH": "/tmp/gh-aw/tools.json",
        "GITHUB_WORKSPACE": "/workspace",
        "GITHUB_REPOSITORY": "o/r",
        "RUNNER_TEMP": "/tmp/gh-aw/runner",
    }
    server = {"command": "node", "args": ["/gh-aw/safe_outputs_mcp_server.cjs"], "env": environment}
    (shared / "mcp.json").write_text(json.dumps({"mcpServers": {"safeoutputs": server}}))
    tools = steps["Generate Safe Outputs Tools"]
    return {
        **environment,
        "GH_AW_TOOLS_META_JSON": tools["GH_AW_TOOLS_META_JSON"],
        "GH_AW_VALIDATION_JSON": tools["GH_AW_VALIDATION_JSON"],
        "GH_AW_SAFE_OUTPUTS_TOOLS_META_PATH": "/tmp/gh-aw/tools_meta.json",
        "GH_AW_SAFE_OUTPUTS_TOOLS_SOURCE_PATH": "/gh-aw/safe_outputs_tools.json",
        "GH_AW_INPUTS_ISSUE": "42",
    }


def run_model(directory, environment, settings):
    """Run SCRIPT with this machine's Claude Code and its access to the model's server."""
    own = json.loads((Path.home() / ".claude/settings.json").read_text())
    access = {name: value for name, value in own["env"].items() if name.startswith("ANTHROPIC_")}
    names = {name: value for name, value in settings["engine"]["env"].items() if name.startswith("GIT_")}
    environment = {**environment, **names, "MODEL": settings["model"], "MAX_DOLLARS": MAX_DOLLARS}
    run_in_container(directory, SCRIPT, environment, access)


def run_in_container(directory, script, environment=(), secrets=()):
    """Run the script in the agent's workspace. Only the mounts are visible."""
    (directory / "home").mkdir(exist_ok=True)
    mounts = {
        directory / "gh-aw": "/tmp/gh-aw",
        directory / "workspace": "/workspace",
        directory / "home": "/home/agent",
        directory / "origin": "/origin:ro",
        Path(os.environ["SHEPHERD_AGENT_TESTS"], "actions/setup/js"): "/gh-aw:ro",
        Path(shutil.which("claude")).resolve(): "/usr/local/bin/claude:ro",
        Path(shutil.which("node")).resolve(): "/usr/local/bin/node:ro",
    }
    command = ["docker", "run", "--rm", "--network", NETWORK, "--user", f"{os.getuid()}:{os.getgid()}"]
    command += ["--workdir", "/workspace", "--env", "HOME=/home/agent"]
    for path, target in mounts.items():
        command += ["--volume", f"{path}:{target}"]
    for name, value in dict(environment).items():
        command += ["--env", f"{name}={value}"]
    for name in secrets:
        # Without its value, which docker takes from its own environment: a command line is visible to others.
        command += ["--env", name]
    command += ["--entrypoint", "bash", IMAGE, "-c", script]
    environment = {**os.environ, **dict(secrets)}
    done = subprocess.run(list(map(str, command)), env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
