"""The doctor workflow proposes changes; it reaches nothing that spends."""

from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[3]


def test_the_doctor_only_proposes_and_reaches_nothing_that_spends():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    # It reads what batches returned, and reaches neither SaFE nor the request records.
    assert front["sandbox"]["agent"]["mounts"] == ["/var/tmp/shepherd/work:/var/tmp/shepherd/work:ro"]
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
    # The shepherd's workflows are sources under harness/: .github/ holds their locks, which only a compile writes.
    assert not any(
        path.startswith(".github") for path in front["safe-outputs"]["create-pull-request"]["allowed-files"]
    )


def test_the_doctor_starts_on_a_runner_where_no_batch_has_returned():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    # The sandbox refuses a mount whose host path is missing, and only the shepherd's first pass makes it.
    (mount,) = front["sandbox"]["agent"]["mounts"]
    assert any(f"mkdir -p {mount.split(':')[0]}" in step["run"] for step in front["steps"])


def test_the_doctor_is_started_by_the_foreman_for_a_stop_and_by_a_shepherd_run_that_failed():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-stops.md").read_text().split("---")[1]
    )
    # YAML reads the key `on` as True. A status label starts nothing: a question to the owner is no stop to diagnose.
    on = front[True]
    assert "issues" not in on and on["workflow_dispatch"]["inputs"]["issue"]["required"] is True
    assert on["workflow_run"]["workflows"] == ["foreman", "optimize-and-deliver-kernels"]
    assert on["workflow_run"]["conclusion"] == ["failure", "timed_out"]
