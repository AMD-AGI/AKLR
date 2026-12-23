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


def run_step(job, name, tmp_path, gh="exit 1", env=(), cwd=ROOT, **values):
    """A step's script with its expressions filled in from `values`, by the last word of each, `gh` a script, and the
    run's own folder, /tmp/gh-aw, one of the test's."""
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
        ["bash", "-eo", "pipefail", "-c", fill(found["run"]).replace("/tmp/gh-aw", f"{tmp_path}/gh-aw")],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    return done, dict(line.split("=", 1) for line in output.read_text().splitlines())


def bundle(tmp_path, claims=CLAIMS, **phase):
    folder = tmp_path / "book-verify"
    folder.mkdir(exist_ok=True)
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


def test_book_gpu_call_allows_the_nested_jobs_but_keeps_gpu_execution_read_only():
    # GitHub checks every job of the called workflow before it evaluates a job's condition.
    caller = CHECK["gpu"]
    called = yaml.safe_load((ROOT / caller["uses"]).read_text())["jobs"]
    levels = {"none": 0, "read": 1, "write": 2}
    for name, job in called.items():
        for scope, access in job["permissions"].items():
            allowed = caller["permissions"].get(scope, "none")
            assert levels[access] <= levels[allowed], (name, scope, access, allowed)
            if access == "write":
                assert (name, scope) == ("problems-report", "issues")
    assert caller["with"]["task"] == "book-verify"
    assert "inputs.task == 'set-problems'" in called["problems-report"]["if"]


def test_the_gpu_check_takes_the_pull_request_of_the_claims_branch(tmp_path):
    bundle(tmp_path, branch="book-weekly/a_b")
    head = "a" * 40
    gh = f'[[ "$*" == *"--head book-weekly/a_b"* ]] && echo \'{{"number": 7, "headRefOid": "{head}"}}\''
    done, out = run_step(CHECK["plan"], "Decide what to run", tmp_path, gh=gh, temp=tmp_path)
    assert done.returncode == 0, done.stderr
    assert out == {"claims": "2", "pr": "7", "head": head, "round": "1"}
    # A retry belongs to a particular draft. Reusing the branch for another PR must not run the old claims.
    bundle(tmp_path, branch="book-weekly/a_b", pr=8, attempt=2)
    done, out = run_step(CHECK["plan"], "Decide what to run", tmp_path, gh=gh, temp=tmp_path)
    assert (done.returncode, out) == (0, {"claims": "none"})
    bundle(tmp_path, branch="book-weekly/a_b", pr=7, attempt=2)
    done, out = run_step(CHECK["plan"], "Decide what to run", tmp_path, gh=gh, temp=tmp_path)
    assert (done.returncode, out["pr"], out["claims"]) == (0, "7", "2")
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


# gh for the hand-over: the newest opening run, 71, failed after it left its decisions, the one before it, 70, did not,
# and the newest GPU checks are 82, of another run, and 81, its own
HANDED_OVER = """
case "$*" in
  *name=book-weekly-decisions*) printf '71\\n70\\n' ;;
  "run view 71"*) echo failure ;;
  "run view"*) echo success ;;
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
        assert not (state / "earlier/results/results.json").read_text().count("71")
        assert len(carried) == 1 and carried[0].endswith(
            f"carry {state}/earlier --results {state}/earlier/results --out {state}"
        )
        assert json.loads((state / "earlier/results/results.json").read_text())["run"] == 81
    else:
        # a record that cannot be had is no reason to stop the week
        assert carried == [] and "could not be listed" in done.stdout


BOOK = "harness/skills/kernel-optimization-book"
VERIFY = "harness/automations/shepherd/scripts/book_verify.py"
PAGE, OTHER = "gemm/tile.md", "gemm/other.md"
LESSON = "Shared memory one stage reads and the next refills needs a barrier after the last read."
QUOTE = "the stage now ends with a barrier after its last read"
DECIDED = "learned: 1 candidates decided to change the book: "


class Window:
    """A repository with the book's tools and two pages, and a week's one candidate: what an opening run is given."""

    def __init__(self, tmp_path):
        self.tmp, self.repo, self.week = tmp_path, tmp_path / "repo", tmp_path / "week"
        self.out, self.reply = tmp_path / "gh-aw", ""
        for folder in (
            self.repo / BOOK / "gemm",
            self.week,
            self.out,
            tmp_path / "decisions",
            tmp_path / "claims",
        ):
            folder.mkdir(parents=True)
        for path in (f"{BOOK}/maintenance/book_weekly.py", f"{BOOK}/maintenance/book_gaps.py", VERIFY):
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_text((ROOT / path).read_text())
        for page in (PAGE, OTHER):
            (self.repo / BOOK / page).write_text(
                f"# {page}\n\nA tile of sixteen rows takes one wave of its workgroup.\n"
            )
        (tmp_path / "claims/manifest.json").write_text('{"claims": []}')
        self.git("init", "-q", "-b", "main")
        self.base = self.commit()
        self.git("update-ref", "refs/remotes/origin/main", self.base)

    def git(self, *args):
        command = ["git", "-C", str(self.repo), "-c", "user.name=a", "-c", "user.email=a@b", *args]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "change")
        return self.git("rev-parse", "HEAD")

    def tool(self, *args):
        command = ["python3", "-B", f"{BOOK}/maintenance/book_weekly.py", *map(str, args)]
        return subprocess.run(command, cwd=self.repo, capture_output=True, text=True)

    def decide(self, page=PAGE, written=LESSON, decision="changed"):
        """The agent's decision and the check of it, whose record the patch is held against."""
        row = {
            "source": "pr", "kind": "review-thread", "where": "u", "id": "abc", "pr": 1, "state": "accepted",
            "signals": ["race"], "path": "aklr/plugins/x/impls/k.json",
            "text": "The first stage reads shared memory that the next one refills.\n\nAuthor: Fixed in 0aca6bf45: "
            f"{QUOTE} of that memory. {self.reply}",
        }  # fmt: skip
        (self.week / "prs.jsonl").write_text(json.dumps(row) + "\n")
        assert self.tool("digest", self.week).returncode == 0
        (self.week / "decisions.tsv").write_text(f"abc\t{decision}\t{page}\ta barrier after the last read\n")
        line = {"id": "abc", "status": "fixed", "quote": QUOTE, "written": written}
        (self.week / "evidence.jsonl").write_text(json.dumps(line) + "\n")
        return self.tool(
            "decisions", self.week, "--base", self.base, "--taken", self.tmp / "decisions/taken.jsonl"
        )

    def patch(self, **pages):
        """The agent's commit, as the patch the residue job applies to a checkout that has none of it."""
        self.git("reset", "-q", "--hard", self.base)
        for page, text in {PAGE: pages.get("page"), OTHER: pages.get("other")}.items():
            path = self.repo / BOOK / page
            path.write_text(text(path.read_text()) if text else path.read_text())
        self.commit()
        (self.out / "aw-book.patch").write_text(self.git("format-patch", "-1", "--stdout", "HEAD"))
        self.git("reset", "-q", "--hard", self.base)

    def residue(self, body, phase="open", gh="exit 1", **item):
        """The two steps of the residue job that read the change: it is applied, then each lesson is looked for. An
        update with no `body` pushes alone."""
        types = (
            "create_pull_request" if phase == "open" else "push_to_pull_request_branch,update_pull_request"
        )
        items = [
            {"type": "push_to_pull_request_branch", "message": body or "the count in a commit's message"}
        ]
        items += [{"type": types.split(",")[-1], "body": body, **item}] if body else []
        (self.out / "agent_output.json").write_text(json.dumps({"items": items}))
        env = {"GITHUB_SHA": self.base, "VERIFY": VERIFY}
        for name in (
            "Take nothing unconfirmed and no test into the pull request",
            "Hold each lesson against the change",
        ):
            values = {"phase": phase, "output_types": types, "verify_run": 82}
            done, _ = run_step(WEEKLY["residue"], name, self.tmp, gh, env, self.repo, **values)
            if done.returncode:
                break
        return done


@pytest.fixture
def window(tmp_path):
    return Window(tmp_path)


def add(text):
    return lambda page: f"{page}\n{text}\n"


def test_a_lesson_the_patch_writes_is_counted_as_written(window):
    decided = window.decide()
    assert decided.returncode == 0, decided.stdout
    window.patch(page=add(LESSON))
    head = f"{DECIDED}1 written, 0 not written; 1 texts on 1 pages"
    done = window.residue(f"## Learned\n\n{head}\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert head in (window.tmp / "summary").read_text()
    # the body gives the count of what is written, and no other
    done = window.residue("## Learned\n\n26 lessons changed the book\n")
    assert done.returncode == 1 and "body does not hold this count" in done.stdout


@pytest.mark.parametrize(
    ("pages", "why"),
    [
        ({"other": add("A page of another op gains a sentence.")}, f"the change leaves {PAGE} as it was"),
        ({"other": add(LESSON)}, f"the change leaves {PAGE} as it was"),
        (
            {"page": add("The workgroup takes the remaining columns of the output in the same pass.")},
            "does not say",
        ),
        ({"page": lambda text: text.replace("sixteen", "thirty two")}, "does not say"),
    ],
)
def test_a_patch_without_the_lesson_opens_no_pull_request(window, pages, why):
    # the decision reads well, and the page is there: only the patch shows that nothing of it was written
    assert window.decide().returncode == 0
    window.patch(**pages)
    done = window.residue(f"{DECIDED}1 written, 0 not written; 1 texts on 1 pages")
    assert done.returncode == 1 and why in done.stdout
    assert "0 written, 1 not written" in done.stdout


def test_words_the_page_had_are_no_lesson_written(window):
    had = "A tile of sixteen rows takes one wave of its workgroup."
    window.decide(written=had)
    window.patch(page=add("The workgroup takes the remaining columns of the output in the same pass."))
    done = window.residue(f"{DECIDED}1 written")
    assert done.returncode == 1 and "said it before" in done.stdout


def test_a_page_that_is_not_there_is_refused_before_and_after_the_patch(window):
    decided = window.decide(page="gemm/none.md")
    assert decided.returncode == 1 and "gemm/none.md is no page of the book" in decided.stdout
    window.patch(page=add(LESSON))
    done = window.residue(f"{DECIDED}1 written")
    assert done.returncode == 1 and "gemm/none.md is no page of the book" in done.stdout


@pytest.mark.parametrize(
    ("status", "page", "code", "count"),
    [
        ("PASS", add(LESSON), 0, "1 written, 0 rewritten, 0 taken back, 0 not written; 1 texts on 1 pages"),
        ("NOT_RUN", None, 0, "0 written, 0 rewritten, 1 taken back, 0 not written; 0 texts on 0 pages"),
        ("PASS", None, 1, "0 written, 0 rewritten, 0 taken back, 1 not written"),
    ],
)
def test_an_update_counts_what_it_took_back_apart(window, status, page, code, count):
    window.decide()
    claims = [{"id": "c1", "page": PAGE, "new": LESSON, "candidates": ["abc"]}]
    results = {"claims_run": 70, "claims": {"c1": {"status": status}}}
    (window.tmp / "r").mkdir()
    (window.tmp / "r/manifest.json").write_text(json.dumps({"claims": claims}))
    (window.tmp / "r/results.json").write_text(json.dumps(results))
    window.patch(
        page=page or add("The workgroup takes the remaining columns of the output in the same pass.")
    )
    # the GPU check's results are run 82's, and the lessons are those of the run it names, 70
    gh = f"""folder="${{@: -1}}"; mkdir -p "$folder"
[[ $3 != 82 ]] || cp {window.tmp}/r/*.json "$folder"
[[ $3 != 70 ]] || cp {window.tmp}/decisions/taken.jsonl "$folder" 2> /dev/null || true"""
    done = window.residue(DECIDED + count, phase="update", gh=gh)
    assert done.returncode == code and count in done.stdout, done.stdout + done.stderr


def test_an_update_that_takes_something_back_gives_the_body_its_new_count(window):
    window.decide()
    (window.tmp / "r").mkdir()
    claims = [{"id": "c1", "page": PAGE, "new": LESSON, "candidates": ["abc"]}]
    (window.tmp / "r/manifest.json").write_text(json.dumps({"claims": claims}))
    (window.tmp / "r/results.json").write_text(
        json.dumps({"claims_run": 70, "claims": {"c1": {"status": "FAIL"}}})
    )
    window.patch(page=add("The workgroup takes the remaining columns of the output in the same pass."))
    gh = f"""folder="${{@: -1}}"; mkdir -p "$folder"
[[ $3 != 82 ]] || cp {window.tmp}/r/*.json "$folder"
true"""
    head = f"{DECIDED}0 written, 0 rewritten, 1 taken back, 0 not written; 0 texts on 0 pages"
    before = f"{DECIDED}1 written, 0 not written; 1 texts on 1 pages"
    # no body, the count anywhere but in it, the old count, both, and the new one added to the old body
    for body, item, why in (
        ("", {}, "no update_pull_request gives a body"),
        ("## Learned", {"title": head}, "does not hold this count"),
        (f"## Learned\n\n{before}", {}, "does not hold this count"),
        (f"{head}\n\n{before}", {}, "and it alone"),
        (head, {"operation": "append"}, "replace it whole"),
    ):
        done = window.residue(body, phase="update", gh=gh, **item)
        assert done.returncode == 1 and why in done.stdout, (body, done.stdout, done.stderr)
    done = window.residue(f"## Learned\n\n{head}\n", phase="update", gh=gh)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_correction_and_a_repeated_sentence_go_through_the_patch_as_what_they_are(window):
    was, now = (
        "A tile of sixteen rows takes one wave",
        "A tile of eight rows takes one wave of its workgroup.",
    )
    (window.week / "corrections.tsv").write_text(f"{PAGE}\tcorrect\t{was} of its workgroup.\t{now}\n")
    count = f"{DECIDED}1 written, 0 not written; 1 texts on 1 pages"
    window.reply = "A tile of eight rows takes one wave of its workgroup, not sixteen."
    assert window.decide(written=now, decision="corrected").returncode == 0
    window.patch(page=lambda text: text.replace("sixteen", "eight"))
    done = window.residue(count)
    assert done.returncode == 0, done.stdout + done.stderr
    # a sentence of the book put there once more is written by no one
    window.decide(written=f"{was} of its workgroup.")
    window.patch(page=add(f"{was} of its workgroup."))
    done = window.residue(count)
    assert done.returncode == 1 and "said it before" in done.stdout


def test_the_lessons_step_reads_the_tool_of_the_runs_commit():
    run = step(WEEKLY["residue"], "Hold each lesson against the change")["run"]
    assert 'git show "$GITHUB_SHA:$BOOK/maintenance/$name"' in run
    names = [entry.get("name") for entry in WEEKLY["residue"]["steps"]]
    assert names.index("Hold each lesson against the change") > names.index(
        "Take nothing unconfirmed and no test into the pull request"
    )
    # nothing is written before both are over
    assert (
        "residue" in WEEKLY["safe_outputs"]["needs"]
        and "needs.residue.result == 'success'" in WEEKLY["safe_outputs"]["if"]
    )


def test_every_call_to_a_model_is_one_model_with_a_price():
    text = (ROOT / ".github/workflows/weekly-book-update.lock.yml").read_text()
    source = (ROOT / "harness/automations/shepherd/workflows/weekly-book-update.md").read_text()
    front = yaml.safe_load(source.split("\n---\n")[0].removeprefix("---\n"))
    model = front["model"]
    called = {
        name: {
            entry["env"]["ANTHROPIC_MODEL"]
            for entry in job["steps"]
            if "ANTHROPIC_MODEL" in entry.get("env", {})
        }
        for name, job in WEEKLY.items()
        if "ANTHROPIC_API_KEY" in str(job)
    }
    # an opening run and an update are the agent job, and its output is read by the detection job
    assert called == {"agent": {model}, "detection": {model}}
    # none is replaced by another when it does not answer, and its credits count by its own price, not an estimate
    assert text.count('modelFallback\\":{\\"enabled\\":false}') == 2 and "GH_AW_MODEL_FALLBACK" not in text
    assert list(front["models"]["providers"]["anthropic"]["models"]) == [model.lower()]
    assert text.count(f'\\"providers\\":{{\\"anthropic\\":{{\\"models\\":{{\\"{model.lower()}\\"') == 2
    # a script decides what a run is for and hands claims on again, and the GPU check has no model
    assert "ANTHROPIC" not in str(WEEKLY["gate"]) + str(WEEKLY["residue"]) + str(CHECK_FILE)
