"""The model a set-problems request runs on, from the shepherd's passes to a campaign's last command."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
LOCK = yaml.safe_load((ROOT / ".github/workflows/shepherd.lock.yml").read_text())["jobs"]
DEFAULT = "Claude-Opus-5.6"


def step(name):
    (found,) = [entry for entry in LOCK["check_request"]["steps"] if entry.get("name") == name]
    return found


def chosen(tmp_path, asks="", accepted=None, variable=""):
    """The model `Choose the model` gives a pass: from the issue's words (`asks`), the accepted request and the
    repository's variable, '' when it leaves the shepherd's own."""
    found = step("Choose the model")
    named = found["env"]["PROBLEMS_MODEL"]
    default = re.fullmatch(r"\$\{\{ vars\.SHEPHERD_PROBLEMS_LLM_MODEL \|\| '([^']+)' \}\}", named)[1]
    path = tmp_path / "accepted/request.json"
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    if accepted is not None:
        path.write_text(json.dumps(accepted))
    output = tmp_path / "output"
    output.write_text("")
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_OUTPUT": str(output),
        "PROBLEMS_MODEL": variable or default,
        "ASKS": asks,
        "ACCEPTED": str(path),
    }
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", found["run"]], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return output.read_text().strip().removeprefix("model=")


def test_a_set_problems_request_and_its_campaign_run_on_their_own_model(tmp_path):
    assert chosen(tmp_path, asks="true") == DEFAULT
    assert chosen(tmp_path, accepted={"playbook": "set-problems", "plan": {}}) == DEFAULT
    # the campaign its problems become, on every continuation
    campaign = {"targets": [], "problem_set": {"issue": 1}, "model": "claude-opus-5-6"}
    assert chosen(tmp_path, accepted=campaign) == DEFAULT
    # one named for the repository is kept, whichever way the request is known
    for how in ({"asks": "true"}, {"accepted": campaign}):
        assert chosen(tmp_path, variable="Claude-Sonnet-5.6", **how) == "Claude-Sonnet-5.6"


def test_no_other_request_changes_its_model(tmp_path):
    assert chosen(tmp_path) == chosen(tmp_path, asks="false") == ""
    assert chosen(tmp_path, asks="false", accepted={"targets": [{"slug": "a"}], "goal": "faster"}) == ""


@pytest.mark.parametrize(
    ("words", "asks"),
    [
        ("Set problems for GLM-5.3 on SGLang, MI355X TP8, 8K in / 1K out at concurrency 16", True),
        ("setting the kernel problems of one serving point", True),
        ("Which of its kernels should AKLR take on?", True),
        ("GLM-5.3 的热点出题，只出题不优化", True),
        ("Find the hot kernels and their problems at c16", True),
        ("Make Kimi-K3's GEMMs 20% faster", False),
        ("Find the problem in the last run of the shepherd", False),
        ("The launch has a problem set by the driver", False),
        ("optimize 32 random kernels", False),
    ],
)
def test_the_words_that_ask_for_problems(words, asks):
    script = step("Check the request of the run")["with"]["script"]
    pattern = re.search(r"const asks = /(.*)/i;", script)[1]
    assert bool(re.search(pattern, words, re.IGNORECASE)) == asks


def test_every_job_that_calls_a_model_gets_the_chosen_one():
    called = {
        name: entry["env"]["ANTHROPIC_MODEL"]
        for name, job in LOCK.items()
        for entry in job["steps"]
        if "ANTHROPIC_MODEL" in entry.get("env", {})
    }
    assert called == dict.fromkeys(
        ("agent", "detection"), "${{ needs.check_request.outputs.model || vars.SHEPHERD_LLM_MODEL }}"
    )
    # a job that does not need check_request reads an empty model from it, and would fall back without a word
    for name, job in LOCK.items():
        needs = job.get("needs") or []
        if "needs.check_request.outputs.model" in str(job):
            assert "check_request" in ([needs] if isinstance(needs, str) else needs), name
    assert LOCK["check_request"]["outputs"]["model"] == "${{ steps.model.outputs.model }}"
    text = (ROOT / ".github/workflows/shepherd.lock.yml").read_text()
    # nor is it replaced when it does not answer, and its credits count by its own price
    assert text.count('modelFallback\\":{\\"enabled\\":false}') == 2
    assert text.count(f'{{\\"{DEFAULT.lower()}\\":{{\\"cost\\"') == 2


def test_a_campaigns_last_agent_names_its_model():
    brief = " ".join((SHEPHERD / "scripts/campaign/runtime/campaign.md").read_text().split())
    for command in ("forge-finalize", "forge-distill"):
        assert '--model "$MODEL"' in brief.split(f"run {command}", 1)[1][:90], command
