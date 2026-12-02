"""Every registered playbook is whole, as foreman/PLAYBOOKS.md asks."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
REGISTRY = yaml.safe_load((ROOT / "foreman/playbooks.yaml").read_text())


@pytest.mark.parametrize("name", REGISTRY)
def test_a_registered_playbook_has_its_skill_sections_and_worker(name):
    entry = REGISTRY[name]
    skill = (ROOT / entry["skill"]).read_text()
    assert f"name: {name}" in skill
    for section in ("Plan", "Launch", "Harvest", "Close"):
        assert f"\n## {section}\n" in skill
    assert entry["use_when"].strip() and entry["pr_paths"]
    if "worker" in entry:
        assert (ROOT / entry["worker"]).is_file()


def test_the_workflow_lets_a_pull_request_change_only_the_playbooks_paths():
    workflow = (ROOT.parents[2] / ".github/workflows/shepherd-foreman.md").read_text()
    front = yaml.safe_load(workflow.split("---")[1])
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == sorted({path for entry in REGISTRY.values() for path in entry["pr_paths"]})
    # The agent reaches neither SaFE nor the request records.
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
    assert front["sandbox"]["agent"]["mounts"] == ["/var/tmp/shepherd/work:/var/tmp/shepherd/work:rw"]
