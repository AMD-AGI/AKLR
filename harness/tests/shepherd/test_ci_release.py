import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
RELEASE = REPOSITORY / "harness/automations/shepherd/scripts/release.py"
LABELED = "github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, '{}')"
STUB = """
python() {
  echo "$*" >> "$CALLS"
  local schemas=$EVERY code=${EVERY_EXIT:-0}
  if [[ " $* " == *" --base "* ]]; then schemas=$CHANGED code=${CHANGE_EXIT:-0}; fi
  mkdir -p "$AUDIT_REPORT_DIR"
  echo "{\\"schema_paths\\": $schemas, \\"bench_paths\\": $schemas}" > "$AUDIT_REPORT_DIR/report.json"
  echo "report of $*" > "$AUDIT_REPORT_DIR/report.md"
  return "$code"
}
"""


def release_label():
    spec = importlib.util.spec_from_file_location("release", RELEASE)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script.RELEASE_LABEL


def lint():
    return yaml.safe_load((REPOSITORY / ".github/workflows/ci.yaml").read_text())["jobs"]["code-lint"]


def audited(tmp_path, **given):
    (step,) = [step for step in lint()["steps"] if step.get("id") == "audit"]
    env = {
        "PATH": "/usr/bin:/bin",
        "CALLS": str(tmp_path / "calls"),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "AUDIT_REPORT_DIR": str(tmp_path / "report"),
        "CHANGED": "[]",
        "EVERY": json.dumps(["a.yaml", "b.yaml"]),
        "BASE": "0" * 40,
        "MEASURED_BY_BOT": "false",
        **given,
    }
    for name in ("calls", "output", "summary"):
        (tmp_path / name).write_text("")
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", STUB + step["run"]], env=env, capture_output=True)
    wrote = dict(line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines())
    calls = (tmp_path / "calls").read_text().splitlines()
    return done.returncode, calls, wrote, (tmp_path / "summary").read_text()


@pytest.mark.parametrize("given", [{}, {"FULL_VALIDATION": "false"}], ids=["unset", "false"])
def test_a_pull_request_is_audited_and_benched_from_its_base(tmp_path, given):
    code, calls, wrote, _ = audited(tmp_path, **given)
    assert code == 0 and wrote == {"has_bench_paths": "false"}
    assert calls == [f"-m aklr validate --base {'0' * 40} --validators audit --out {tmp_path / 'report'}"]


def test_a_release_audits_the_change_against_its_base_then_lists_every_schema_to_bench(tmp_path):
    code, calls, wrote, summary = audited(tmp_path, FULL_VALIDATION="true")
    assert code == 0 and wrote == {"has_bench_paths": "true"}
    assert [("--base" in call, "--allow-measured-edits" in call) for call in calls] == [
        (True, False),
        (False, False),
    ]
    assert "audit passed, 2 schemas, 2 to bench" in summary


def test_the_release_label_does_not_get_a_change_past_the_audit(tmp_path):
    code, calls, wrote, summary = audited(tmp_path, FULL_VALIDATION="true", CHANGE_EXIT="3")
    assert code == 3 and len(calls) == 1 and wrote == {}
    assert summary.startswith("report of ") and "--base" in summary


def test_a_release_refuses_a_change_that_has_schemas_of_its_own_to_bench(tmp_path):
    changed = json.dumps(["a.yaml"])
    code, calls, wrote, summary = audited(tmp_path, FULL_VALIDATION="true", CHANGED=changed)
    assert code == 1 and len(calls) == 1 and wrote == {}
    assert "release pull request" in summary and "1 schema" in summary
    assert "take the label release off" in summary
    code, calls, wrote, _ = audited(tmp_path, FULL_VALIDATION="false", CHANGED=changed)
    assert code == 0 and len(calls) == 1 and wrote == {"has_bench_paths": "true"}


def test_a_release_fails_when_a_schema_the_change_did_not_touch_fails_the_audit(tmp_path):
    code, calls, wrote, _ = audited(tmp_path, FULL_VALIDATION="true", EVERY_EXIT="4")
    assert code == 4 and len(calls) == 2 and wrote == {}


def test_the_bots_measured_edits_are_allowed_against_the_base_only(tmp_path):
    _, calls, _, _ = audited(tmp_path, FULL_VALIDATION="true", MEASURED_BY_BOT="true")
    assert ["--allow-measured-edits" in call for call in calls] == [True, False]


def test_only_a_pull_request_carrying_the_scripts_release_label_is_validated_without_a_base():
    job = lint()
    label = release_label()
    assert label == "release"
    assert " ".join(job["env"]["FULL_VALIDATION"].split()) == "${{ " + LABELED.format(label) + " }}"
    assert job["outputs"]["validation_base"] == (
        "${{ env.FULL_VALIDATION != 'true' && steps.lint.outputs.validation_base || '' }}"
    )
    (audit,) = [step for step in job["steps"] if step.get("id") == "audit"]
    assert audit["env"]["BASE"] == "${{ steps.lint.outputs.validation_base }}"
    assert (
        label not in job["env"]["GPU_ENABLED"] and LABELED.format("ci:gpu")[-40:] in job["env"]["GPU_ENABLED"]
    )
    script = (REPOSITORY / ".github/scripts/select_lint_range.sh").read_text()
    assert "FULL_VALIDATION" not in script
