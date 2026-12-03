"""The doctor workflow proposes changes; it reaches nothing that spends."""

from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[3]


def test_the_doctor_only_proposes_and_reaches_nothing_that_spends():
    front = yaml.safe_load(
        (REPOSITORY / "harness/automations/shepherd/workflows/diagnose-shepherd-stops.md")
        .read_text()
        .split("---")[1]
    )
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    # It reads what batches returned, and reaches neither SaFE nor the request records.
    assert front["sandbox"]["agent"]["mounts"] == ["/var/tmp/shepherd/work:/var/tmp/shepherd/work:ro"]
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
