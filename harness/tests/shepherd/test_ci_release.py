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


def load_code_lint_job():
    return yaml.safe_load((REPOSITORY / ".github/workflows/ci.yaml").read_text())["jobs"]["code-lint"]


def get_release_check_step():
    (step,) = [step for step in load_code_lint_job()["steps"] if step.get("id") == "validate-release-pr"]
    return step


def git(root, *command):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    done = subprocess.run(["git", "-C", str(root), *identity, *command], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def create_pr_merge_repo(root, change, main_moves=True, takes_main=False, has_notes=True):
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "aklr").mkdir()
    for name in ("RELEASE-NOTES.md", "aklr/kernel.py", "stack.json")[not has_notes :]:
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


def edit_notes_only(root):
    (root / "RELEASE-NOTES.md").write_text("## v27.1.0\n")


def run_shell(root, script, tmp_path, **given):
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


@pytest.mark.parametrize(
    ("takes_main", "has_notes"),
    [(False, True), (True, True), (False, False)],
    ids=["behind-main", "merged-main", "first-release"],
)
def test_a_release_pull_request_that_changes_its_notes_alone_passes(tmp_path, takes_main, has_notes):
    root = create_pr_merge_repo(
        tmp_path / "repo", edit_notes_only, takes_main=takes_main, has_notes=has_notes
    )
    code, _, output = run_shell(root, get_release_check_step()["run"], tmp_path)
    assert (code, output) == (0, "")


def edit_notes_and_code(root):
    edit_notes_only(root)
    (root / "aklr/new.py").write_text("new\n")
    (root / "stack.json").write_text("{}\n")


def rename_code_to_notes(root):
    (root / "RELEASE-NOTES.md").unlink(missing_ok=True)
    (root / "aklr/kernel.py").rename(root / "RELEASE-NOTES.md")


def delete_stack_file(root):
    edit_notes_only(root)
    (root / "stack.json").unlink()


def add_files_named_like_the_notes(root):
    edit_notes_only(root)
    (root / "docs").mkdir()
    (root / "docs/RELEASE-NOTES.md").write_text("another\n")
    (root / "RELEASE-NOTES.md.bak").write_text("another\n")


@pytest.mark.parametrize(
    ("change", "named", "has_notes"),
    [
        (edit_notes_and_code, ["aklr/new.py", "stack.json"], True),
        (rename_code_to_notes, ["aklr/kernel.py"], True),
        (rename_code_to_notes, ["aklr/kernel.py"], False),
        (delete_stack_file, ["stack.json"], True),
        (add_files_named_like_the_notes, ["docs/RELEASE-NOTES.md", "RELEASE-NOTES.md.bak"], True),
    ],
    ids=["more-code", "renamed-over-the-notes", "renamed-to-the-notes", "deleted", "named-like-the-notes"],
)
def test_a_release_pull_request_that_changes_another_file_fails_code_lint(tmp_path, change, named, has_notes):
    root = create_pr_merge_repo(tmp_path / "repo", change, main_moves=False, has_notes=has_notes)
    code, _, output = run_shell(root, get_release_check_step()["run"], tmp_path)
    assert code == 1 and f"also changes {len(named)} file(s): {' '.join(sorted(named))}." in output
    assert "RELEASE-NOTES.md" in output and "take the label release off" in output


def test_a_release_pull_request_whose_change_cannot_be_read_fails_code_lint(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    edit_notes_only(root)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "a commit with no parent")
    code, _, _ = run_shell(root, get_release_check_step()["run"], tmp_path)
    assert code != 0


def test_a_release_pull_request_whose_gpu_jobs_would_not_run_fails_code_lint(tmp_path):
    root = create_pr_merge_repo(tmp_path / "repo", edit_notes_only)
    code, _, output = run_shell(root, get_release_check_step()["run"], tmp_path, GPU_ENABLED="false")
    assert code == 1 and "ci:gpu" in output


@pytest.mark.parametrize("full", ["true", "false", None])
def test_a_release_is_validated_with_no_base_and_linted_from_its_base(tmp_path, full):
    root = create_pr_merge_repo(tmp_path / "repo", edit_notes_only)
    given = {"GITHUB_EVENT_NAME": "pull_request", "AKLR_BOT_PR": "false"}
    code, wrote, _ = run_shell(
        root, f"bash {SELECT}", tmp_path, **given, **({"IS_RELEASE_PR": full} if full else {})
    )
    base, head = git(root, "rev-parse", "HEAD^1"), git(root, "rev-parse", "HEAD")
    assert code == 0 and wrote["validation_base"] == ("" if full == "true" else base)
    assert wrote["args"] == f"--from-ref {base} --to-ref {head} --show-diff-on-failure"
    assert wrote["measured_by_bot"] == "false"


def test_only_a_pull_request_carrying_the_scripts_release_label_is_held_and_validated_in_full():
    job, script = load_code_lint_job(), release_script()
    assert script.RELEASE_LABEL == "release" and script.RELEASE_NOTES_FILE in get_release_check_step()["run"]
    assert " ".join(job["env"]["IS_RELEASE_PR"].split()) == (
        "${{ " + LABELED.format(script.RELEASE_LABEL) + " }}"
    )
    assert script.RELEASE_LABEL not in job["env"]["GPU_ENABLED"]
    assert get_release_check_step()["if"] == "env.IS_RELEASE_PR == 'true'"
    ids = [step.get("id") for step in job["steps"]]
    assert ids.index("validate-release-pr") < ids.index("lint") < ids.index("audit")
    (audit,) = [step for step in job["steps"] if step.get("id") == "audit"]
    assert "IS_RELEASE_PR" not in audit["run"]
    assert (
        audit["env"]["BASE"]
        == job["outputs"]["validation_base"]
        == ("${{ steps.lint.outputs.validation_base }}")
    )
    jobs = yaml.safe_load((REPOSITORY / ".github/workflows/ci.yaml").read_text())["jobs"]
    for name in script.GPU_JOBS:
        assert jobs[name]["if"] == "needs.code-lint.outputs.gpu_enabled == 'true'", name
