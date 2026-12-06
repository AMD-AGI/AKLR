"""The doctor workflow proposes changes; it reaches nothing that spends."""

from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[3]


def test_the_doctor_only_proposes_and_reaches_nothing_that_spends():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert front["sandbox"]["agent"]["mounts"] == ["/var/tmp/shepherd/work:/var/tmp/shepherd/work:ro"]
    assert "SPUR" not in str(front)
    assert not any(
        path.startswith(".github") for path in front["safe-outputs"]["create-pull-request"]["allowed-files"]
    )


def test_the_doctor_starts_on_a_runner_where_no_batch_has_returned():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    (mount,) = front["sandbox"]["agent"]["mounts"]
    assert any(f"mkdir -p {mount.split(':')[0]}" in step["run"] for step in front["steps"])


def test_the_doctor_is_started_by_a_dispatch_for_a_stop_or_for_a_shepherd_run_that_failed():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    on = front[True]
    assert set(on) == {"workflow_dispatch", "bots", "stale-check"}
    inputs = on["workflow_dispatch"]["inputs"]
    assert list(inputs) == ["issue", "run"]
    assert not any(field.get("required") for field in inputs.values())
    prompt = (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text()
    assert "github.event.inputs.run" in prompt and "github.event.workflow_run" not in prompt
