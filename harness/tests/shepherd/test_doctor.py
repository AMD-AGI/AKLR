"""The doctor workflow may fix what the shepherd follows, never what bounds it."""

from fnmatch import fnmatch
from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = "harness/automations/shepherd"
BOUNDS = [
    f"{SHEPHERD}/policy.yaml",
    f"{SHEPHERD}/foreman/playbooks.yaml",
    f"{SHEPHERD}/foreman/scripts/shepherd.py",
    f"{SHEPHERD}/foreman/scripts/safe_job.py",
    f"{SHEPHERD}/doctor/SKILL.md",
    ".github/workflows/shepherd-foreman.md",
    ".github/workflows/shepherd-doctor.md",
]


def test_the_doctor_cannot_change_what_bounds_the_shepherd():
    front = yaml.safe_load((REPOSITORY / ".github/workflows/shepherd-doctor.md").read_text().split("---")[1])
    outputs = front["safe-outputs"]
    allowed = outputs["create-pull-request"]["allowed-files"]
    # fnmatch's `*` crosses `/`, so this refuses at least what gh-aw's globs would let through.
    assert not [path for path in BOUNDS if any(fnmatch(path, pattern) for pattern in allowed)]
    assert outputs["create-pull-request"]["draft"] is True
    # It reads what batches returned, and reaches neither SaFE nor the request records.
    assert front["sandbox"]["agent"]["mounts"] == ["/var/tmp/shepherd/work:/var/tmp/shepherd/work:ro"]
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
