import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
RELEASE = REPOSITORY / "harness/automations/shepherd/scripts/release.py"
SELECT = REPOSITORY / ".github/scripts/select_lint_range.sh"
LABELED = "github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, '{}')"


def release_script():
    spec = importlib.util.spec_from_file_location("release", RELEASE)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def lint():
    return yaml.safe_load((REPOSITORY / ".github/workflows/ci.yaml").read_text())["jobs"]["code-lint"]


def held():
    (step,) = [step for step in lint()["steps"] if step.get("id") == "release"]
    return step


def git(root, *command):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    done = subprocess.run(["git", "-C", str(root), *identity, *command], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def merge_commit(root, change, main_moves=True, takes_main=False):
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "aklr").mkdir()
    for name in ("RELEASE-NOTES.md", "aklr/kernel.py", "stack.json"):
        (root / name).write_text(f"{name} on main\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "checkout", "-q", "-b", "release/v27.1.0")
    change(root)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "release")
    git(root, "checkout", "-q", "main")
    if main_moves:
        (root / "aklr/kernel.py").write_text("a fix on main\n")
        git(root, "commit", "-q", "-am", "fix")
    if takes_main:
        git(root, "checkout", "-q", "release/v27.1.0")
        git(root, "merge", "-q", "--no-ff", "-m", "take main", "main")
        git(root, "checkout", "-q", "main")
    git(root, "merge", "-q", "--no-ff", "-m", "the pull request's merge commit", "release/v27.1.0")
    return root


def notes(root):
    (root / "RELEASE-NOTES.md").write_text("## v27.1.0\n")


def ran(root, script, tmp_path, **given):
    env = {
        "PATH": "/usr/bin:/bin",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GPU_ENABLED": "true",
        **given,
    }
    for name in ("output", "summary"):
        (tmp_path / name).write_text("")
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script], env=env, cwd=root, capture_output=True, text=True
    )
    wrote = dict(line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines())
    return done.returncode, wrote, (tmp_path / "summary").read_text() + done.stdout


@pytest.mark.parametrize("takes_main", [False, True], ids=["behind-main", "merged-main"])
def test_a_release_pull_request_that_changes_its_notes_alone_passes(tmp_path, takes_main):
    root = merge_commit(tmp_path / "repo", notes, takes_main=takes_main)
    code, _, said = ran(root, held()["run"], tmp_path)
    assert (code, said) == (0, "")


def more_code(root):
    notes(root)
    (root / "aklr/new.py").write_text("new\n")
    (root / "stack.json").write_text("{}\n")


def renamed_onto_the_notes(root):
    (root / "RELEASE-NOTES.md").unlink()
    (root / "aklr/kernel.py").rename(root / "RELEASE-NOTES.md")


def deleted(root):
    notes(root)
    (root / "stack.json").unlink()


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (more_code, ["aklr/new.py", "stack.json"]),
        (renamed_onto_the_notes, ["aklr/kernel.py"]),
        (deleted, ["stack.json"]),
    ],
    ids=["more-code", "renamed", "deleted"],
)
def test_a_release_pull_request_that_changes_another_file_fails_code_lint(tmp_path, change, named):
    root = merge_commit(tmp_path / "repo", change, main_moves=False)
    code, _, said = ran(root, held()["run"], tmp_path)
    assert code == 1 and all(name in said for name in named)
    assert "RELEASE-NOTES.md" in said and "take the label release off" in said


def test_a_release_pull_request_whose_gpu_jobs_would_not_run_fails_code_lint(tmp_path):
    root = merge_commit(tmp_path / "repo", notes)
    code, _, said = ran(root, held()["run"], tmp_path, GPU_ENABLED="false")
    assert code == 1 and "ci:gpu" in said


@pytest.mark.parametrize("full", ["true", "false", None])
def test_a_release_is_validated_with_no_base_and_linted_from_its_base(tmp_path, full):
    root = merge_commit(tmp_path / "repo", notes)
    given = {"GITHUB_EVENT_NAME": "pull_request", "AKLR_BOT_PR": "false"}
    code, wrote, _ = ran(
        root, f"bash {SELECT}", tmp_path, **given, **({"FULL_VALIDATION": full} if full else {})
    )
    base, head = git(root, "rev-parse", "HEAD^1"), git(root, "rev-parse", "HEAD")
    assert code == 0 and wrote["validation_base"] == ("" if full == "true" else base)
    assert wrote["args"] == f"--from-ref {base} --to-ref {head} --show-diff-on-failure"
    assert wrote["measured_by_bot"] == "false"


def test_only_a_pull_request_carrying_the_scripts_release_label_is_held_and_validated_in_full():
    job, script = lint(), release_script()
    assert script.RELEASE_LABEL == "release" and script.NOTES in held()["run"]
    assert " ".join(job["env"]["FULL_VALIDATION"].split()) == (
        "${{ " + LABELED.format(script.RELEASE_LABEL) + " }}"
    )
    assert script.RELEASE_LABEL not in job["env"]["GPU_ENABLED"]
    assert held()["if"] == "env.FULL_VALIDATION == 'true'"
    ids = [step.get("id") for step in job["steps"]]
    assert ids.index("release") < ids.index("lint") < ids.index("audit")
    (audit,) = [step for step in job["steps"] if step.get("id") == "audit"]
    assert "FULL_VALIDATION" not in audit["run"]
    assert (
        audit["env"]["BASE"]
        == job["outputs"]["validation_base"]
        == ("${{ steps.lint.outputs.validation_base }}")
    )
    jobs = yaml.safe_load((REPOSITORY / ".github/workflows/ci.yaml").read_text())["jobs"]
    for name in script.GPU_JOBS:
        assert jobs[name]["if"] == "needs.code-lint.outputs.gpu_enabled == 'true'", name
