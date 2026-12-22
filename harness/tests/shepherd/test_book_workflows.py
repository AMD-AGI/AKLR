"""The shell of the weekly book change's two workflows, run as GitHub would with gh stood in for."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
WEEKLY = yaml.safe_load((ROOT / ".github/workflows/weekly-book-update.lock.yml").read_text())["jobs"]
CHECK_FILE = yaml.safe_load((ROOT / ".github/workflows/book-gpu-verify.yaml").read_text())
CHECK = CHECK_FILE["jobs"]
CLAIMS = {"claims": [{"id": "c1", "page": "gemm/b.md"}, {"id": "c2", "page": "gemm/c.md"}]}


def step(job, name):
    (found,) = [step for step in job["steps"] if step.get("name") == name]
    return found


def run_step(job, name, tmp_path, gh="exit 1", env=(), **values):
    """A step's script with its expressions filled in from `values`, by the last word of each, and `gh` a script."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "gh").write_text(f"#!/bin/bash\n{gh}\n")
    (bin_dir / "gh").chmod(0o755)
    found = step(job, name)

    def fill(text):
        return re.sub(
            r"\$\{\{(.*?)\}\}", lambda m: str(values.get(re.findall(r"\w+", m[1])[-1], "")), str(text)
        )

    env = {key: fill(value) for key, value in found.get("env", {}).items()} | dict(env)
    output = tmp_path / "output"
    output.write_text("")
    env |= {
        **CHECK_FILE["env"],
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GITHUB_RUN_ID": "77",
    }
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", fill(found["run"])],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    return done, dict(line.split("=", 1) for line in output.read_text().splitlines())


def bundle(tmp_path, claims=CLAIMS, **phase):
    folder = tmp_path / "book-verify"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(claims))
    (folder / "phase.json").write_text(json.dumps({"phase": "open", "round": 1, **phase}))
    return folder


def test_the_agent_waits_for_no_job_an_opening_run_skips():
    # a job skipped skips every job that needs it: gh-aw adds each job that does not wait for the agent to its needs
    assert set(WEEKLY["agent"]["needs"]) == {"activation", "gate"}
    assert "recheck" not in WEEKLY["agent"]["if"]


def test_a_recheck_hands_on_the_same_claims_as_the_next_attempt(tmp_path):
    folder = bundle(tmp_path, pr=None, branch="book-weekly/a_b", attempt=1, claims_run=70)
    decided = {
        "phase": "recheck",
        "pr": 5,
        "branch": "book-weekly/a_b",
        "round": 1,
        "attempt": 2,
        "claims_run": 70,
    }
    done, _ = run_step(WEEKLY["gate"], "Count the attempt", tmp_path, decided=json.dumps(decided))
    assert done.returncode == 0, done.stderr
    # still the opening run's claims for the check: a claim list may be empty only for an opening run
    assert json.loads((folder / "phase.json").read_text()) == {**decided, "phase": "open"}
    for name in ("Take the claims no GPU ran", "Count the attempt", "Hand them to the GPU check again"):
        assert step(WEEKLY["gate"], name)["if"] == "steps.phase.outputs.phase == 'recheck'"


def test_the_gpu_check_takes_the_pull_request_of_the_claims_branch(tmp_path):
    bundle(tmp_path, branch="book-weekly/a_b")
    head = "a" * 40
    gh = f'[[ "$*" == *"--head book-weekly/a_b"* ]] && echo \'{{"number": 7, "headRefOid": "{head}"}}\''
    done, out = run_step(CHECK["plan"], "Decide what to run", tmp_path, gh=gh, temp=tmp_path)
    assert done.returncode == 0, done.stderr
    assert out == {"claims": "2", "pr": "7", "head": head, "round": "1"}
    # its pull request was not opened: an older draft's is not taken for it
    done, out = run_step(CHECK["plan"], "Decide what to run", tmp_path, gh="exit 0", temp=tmp_path)
    assert (done.returncode, out) == (0, {"claims": "none"})


def test_a_gpu_job_that_left_no_results_is_the_infrastructures_failure(tmp_path):
    bundle(tmp_path, attempt=2, claims_run=70)
    done, _ = run_step(
        CHECK["fallback"], "Write every claim NOT_RUN", tmp_path, result="cancelled", round=1, pr=7
    )
    assert done.returncode == 0, done.stderr
    results = json.loads((tmp_path / "results/results.json").read_text())
    assert (results["outcome"], results["attempt"], results["claims_run"]) == ("infrastructure", 2, 70)
    assert {entry["cause"] for entry in results["claims"].values()} == {"infrastructure"}
    # an opening run with no claim has nothing to measure, which is not a failure to measure
    done, _ = run_step(CHECK["plan"], "Hand on that nothing ran", tmp_path, round=1, pr=7)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "results/results.json").read_text())["outcome"] == "none"


@pytest.mark.parametrize(
    ("phase", "ready", "types", "refused"),
    [
        ("update", "true", "push_to_pull_request_branch,mark_pull_request_as_ready_for_review", None),
        ("update", "false", "push_to_pull_request_branch,update_pull_request", None),
        (
            "update",
            "false",
            "push_to_pull_request_branch,mark_pull_request_as_ready_for_review",
            "no GPU measured",
        ),
        ("update", "", "mark_pull_request_as_ready_for_review", "no GPU measured"),
        ("update", "true", "create_pull_request", "not one of its outputs"),
        ("open", "false", "create_pull_request", None),
        ("open", "false", "create_pull_request,report_incomplete", "incomplete"),
    ],
)
def test_nothing_measured_is_never_made_ready(tmp_path, phase, ready, types, refused):
    values = {"phase": phase, "ready": ready, "output_types": types}
    done, _ = run_step(WEEKLY["residue"], "Write only what this phase writes", tmp_path, **values)
    assert (done.returncode, refused is None or refused in done.stdout) == (int(refused is not None), True)


# gh for the hand-over: the last opening run is 70, and the newest GPU checks are 82, of another run, and 81, its own
HANDED_OVER = """
case "$*" in
  *name=book-weekly-decisions*) echo 70 ;;
  *name=book-verify-results*) printf '82\\n81\\n' ;;
  "run download"*)
    folder="${@: -1}"; mkdir -p "$folder"
    [[ $3 == 70 ]] || echo "{\\"claims_run\\": $([[ $3 == 81 ]] && echo 70 || echo 60), \\"run\\": $3}" > "$folder/results.json" ;;
  *) exit 1 ;;
esac
"""


@pytest.mark.parametrize("kept", [True, False])
def test_an_opening_run_takes_up_what_the_last_one_and_its_own_gpu_check_left_open(tmp_path, kept):
    state = tmp_path / "week"
    (tmp_path / "bin").mkdir()
    # the book's tools stood in for: each call is written down, and the tables the step reads on are made
    (tmp_path / "bin/python3").write_text(
        f'#!/bin/bash\necho "$*" >> {tmp_path}/calls\ntouch {state}/{{todo.tsv,drift.tsv,prs.jsonl}}\n'
    )
    (tmp_path / "bin/python3").chmod(0o755)
    decided = json.dumps({"phase": "open", "since": "2027-01-10", "until": "2027-01-16"})
    gh = HANDED_OVER if kept else "exit 1"
    env = {"STATE_DIR": str(state)}
    done, out = run_step(WEEKLY["agent"], "Hand the week over", tmp_path, gh=gh, env=env, decided=decided)
    assert done.returncode == 0, done.stderr
    assert len(out["handed"]) == 64 and (state / "carried.jsonl").read_text() == ""
    carried = [line for line in (tmp_path / "calls").read_text().splitlines() if " carry " in line]
    if kept:
        assert len(carried) == 1 and carried[0].endswith(
            f"carry {state}/earlier --results {state}/earlier/results --out {state}"
        )
        assert json.loads((state / "earlier/results/results.json").read_text())["run"] == 81
    else:
        # a record that cannot be had is no reason to stop the week
        assert carried == [] and "could not be listed" in done.stdout
