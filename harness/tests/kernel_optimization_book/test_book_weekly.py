from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BOOK = Path(__file__).resolve().parents[2] / "skills/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_weekly  # noqa: E402

REPO = "o/r"
UNDER = "aklr/plugins/"  # the kernels' folder of the repository the workflow reads


def merged(number, title, author, body="", at="2027-01-12T02:00:00Z", path="aklr/plugins/x/k.py"):
    return {
        "number": number,
        "title": title,
        "author": {"login": author, "is_bot": author.startswith("app/")},
        "mergedAt": at,
        "body": body,
        "files": [{"path": path}],
    }


@pytest.fixture
def github(monkeypatch):
    seen = {"list": None, "pulls": [], "comments": {}, "commits": {}, "files": {}, "paged": []}

    def gh_json(*args, cwd=None):
        assert args[:2] == ("pr", "list")
        seen["list"] = args
        return seen["pulls"]

    def gh_paged(path):
        seen["paged"].append(path)
        number = int(path.split("/pulls/")[1].split("/")[0])
        kind = path.rsplit("/", 1)[1].split("?")[0]
        return seen[kind].get(number, [])

    monkeypatch.setattr(book_weekly, "gh_json", gh_json)
    monkeypatch.setattr(book_weekly, "gh_paged", gh_paged)
    monkeypatch.setattr(book_weekly, "follow_ups", lambda *args: [])
    return seen


def test_a_window_reads_the_pull_requests_merged_into_main_alone(github):
    book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    args = github["list"]
    assert args[args.index("--base") + 1] == "main" and args[args.index("--state") + 1] == "merged"
    # one range: GitHub's older search takes `merged:>=X merged:<=Y` as either, and lists every merged pull request
    assert args[args.index("--search") + 1] == "merged:2027-01-10..2027-01-16"
    assert args[args.index("--limit") + 1] == str(book_weekly.PR_LIMIT)
    assert book_weekly.search_window("2027-01-10", None) == "merged:>=2027-01-10"


def test_a_pull_request_gh_lists_from_outside_the_window_is_left_out(github, tmp_path, capsys):
    github["pulls"] += [
        merged(1, "feat: before", "ann", "## Tradeoffs\n\nA.\n", at="2027-01-09T23:59:59Z"),
        merged(2, "feat: in", "ann", "## Tradeoffs\n\nB.\n", at="2027-01-10T00:00:00Z"),
        merged(3, "feat: last day", "ann", "## Tradeoffs\n\nC.\n", at="2027-01-16T23:59:59Z"),
        merged(4, "feat: after", "ann", "## Tradeoffs\n\nD.\n", at="2027-01-17T00:00:01Z"),
    ]
    rows, read, outside = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert [entry["pr"] for entry in read] == [2, 3] and {row["pr"] for row in rows} == {2, 3}
    assert [pr["number"] for pr in outside] == [1, 4]
    assert "gh listed 2 pull requests merged outside 2027-01-10 to 2027-01-16" in capsys.readouterr().err
    assert all(row["merged"].startswith(("2027-01-10", "2027-01-16")) for row in rows)
    assert (
        book_weekly.main(
            ["prs", "--since", "2027-01-10", "--until", "2027-01-16", "--repo", REPO, "--out", str(tmp_path)]
        )
        == 0
    )
    window = json.loads((tmp_path / "window.json").read_text())
    assert [entry["pr"] for entry in window["outside"]] == [1, 4] and len(window["prs"]) == 2


def test_a_window_gh_may_have_listed_in_part_is_refused(github, tmp_path, capsys):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in range(book_weekly.PR_LIMIT)]
    with pytest.raises(book_weekly.WindowTooFull):
        book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert book_weekly.main(["prs", "--since", "2027-01-10", "--repo", REPO, "--out", str(tmp_path)]) == 1
    assert "read a shorter window" in capsys.readouterr().err
    assert not (tmp_path / "prs.jsonl").exists()


def test_the_measurement_bots_and_those_with_no_kernel_plugin_file_are_listed_not_read(github):
    body = "## Tradeoffs\n\nThe fold waits on other workgroups.\n"
    github["pulls"] += [
        {
            **merged(7, "perf: measurements on MI355X (run 1) [skip ci]", "app/aklr-perf", body),
            "mergeCommit": {"oid": "0123456789abcdef"},
        },
        merged(8, "feat(gemm): a kernel from a shepherd campaign", "app/aklr-shepherd", body),
        merged(9, "ci: a longer timeout", "ann", body, path=".github/workflows/ci.yml"),
    ]
    github["comments"][8] = [
        {
            "id": 1,
            "body": "This wait has no bound.",
            "user": {"login": "rev"},
            "path": "aklr/plugins/x/k.py",
            "html_url": "u1",
            "created_at": "2027-01-11T01:00:00Z",
        },
        {
            "id": 2,
            "in_reply_to_id": 1,
            "body": "Fixed in abc: bounded.",
            # REST's login of an app, where gh writes the pull request's author as `app/aklr-shepherd`
            "user": {"login": "aklr-shepherd[bot]"},
            "created_at": "2027-01-11T02:00:00Z",
        },
    ]
    rows, read, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None, under=UNDER)
    assert {(row["pr"], row["kind"], row["skip"]) for row in rows} == {
        (8, "description", ""),
        (8, "review-thread", ""),
    }
    assert [(entry["pr"], bool(entry["skip"])) for entry in read] == [(7, True), (8, False), (9, True)]
    assert "drifted pages" in read[0]["skip"] and read[2]["skip"] == "no file under aklr/plugins/"
    assert json.dumps(rows)


def test_a_pull_request_past_ghs_first_files_is_read_by_all_of_them_however_it_was_merged(github, tmp_path):
    git = git_repo(tmp_path)
    (tmp_path / "base.md").write_text("main\n")
    git("add", "-A")
    git("commit", "-q", "-m", "main")
    git("checkout", "-q", "-b", "side")
    # its one kernel file is past gh's first 100, and it is merged with a merge commit, which diff-tree lists nothing of
    names = [f"docs/m{i}.md" for i in range(book_weekly.GH_FILES)] + ["aklr/plugins/x/k.py"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    git("add", "-A")
    git("commit", "-q", "-m", "feat: many files")
    git("checkout", "-q", "-")
    git("merge", "-q", "--no-ff", "side", "-m", "Merge pull request #7")
    oid = git("rev-parse", "HEAD").strip()
    listed = [{"path": name} for name in names[: book_weekly.GH_FILES]]
    github["pulls"] += [
        {
            **merged(7, "feat: many files", "ann", "## Tradeoffs\n\nA.\n"),
            "files": listed,
            "mergeCommit": {"oid": oid},
        },
        {**merged(8, "perf: measurements on MI355X (run 1) [skip ci]", "app/aklr-perf"), "files": listed},
        {**merged(9, "feat: a few files", "ann", "## Tradeoffs\n\nB.\n"), "files": listed[:3]},
    ]
    github["files"][7] = [{"filename": name} for name in names]
    rows, read, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, tmp_path, None, under=UNDER)
    assert [(entry["pr"], entry["skip"]) for entry in read] == [
        (7, ""),
        (8, "the measurement bot's: what it measured reaches the book through the drifted pages"),
        (9, "no file under aklr/plugins/"),
    ]
    assert [row["text"] for row in rows] == ["A."]
    # the REST list, paged, only past gh's 100, and never for the measurement bot's
    assert [path for path in github["paged"] if "/files" in path] == [
        f"repos/{REPO}/pulls/7/files?per_page=100"
    ]


def test_a_later_fix_of_several_pull_requests_files_is_one_candidate(github, monkeypatch):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in (3, 4, 5)]
    fix = ("1745bb91d1", "fix(gemm): the waits of three kernels are bounded")
    monkeypatch.setattr(
        book_weekly, "follow_ups", lambda repo_dir, at, files, number: [fix] if number > 3 else []
    )
    rows, _, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert [(row["kind"], row["follows"], row["skip"]) for row in rows] == [("follow-up", [4, 5], "")]


def test_a_gh_call_that_fails_now_and_then_is_asked_again(monkeypatch):
    answers = [
        subprocess.CompletedProcess([], 1, "", "HTTP 502"),
        subprocess.CompletedProcess([], 0, "[1]", ""),
    ]
    monkeypatch.setattr(book_weekly.subprocess, "run", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(book_weekly.time, "sleep", lambda seconds: None)
    assert book_weekly.gh_json("pr", "list") == [1]


def test_a_gh_call_that_keeps_failing_says_what_gh_said(monkeypatch):
    failed = subprocess.CompletedProcess([], 1, "", "GraphQL: something went wrong")
    monkeypatch.setattr(book_weekly.subprocess, "run", lambda *a, **k: failed)
    monkeypatch.setattr(book_weekly.time, "sleep", lambda seconds: None)
    with pytest.raises(subprocess.CalledProcessError) as error:
        book_weekly.gh_json("pr", "list")
    assert error.value.stderr == "GraphQL: something went wrong"


def thread(cid, body, path="aklr/plugins/x/k.py", reply=None, author="ann"):
    root = {"id": cid, "body": body, "user": {"login": "rev"}, "path": path, "html_url": f"u{cid}"}
    root["created_at"] = "2027-01-11T01:00:00Z"
    if reply is None:
        return [root]
    answer = {"id": cid + 1000, "in_reply_to_id": cid, "body": reply, "user": {"login": author}}
    return [root, {**answer, "created_at": "2027-01-11T02:00:00Z"}]


def test_the_week_decides_what_a_change_gave_up_answered_threads_and_its_fixes(github, monkeypatch):
    body = "## Tradeoffs\n\nA.\n\n## Not run\n\nThe e2e.\n\n## Risk\n\nLow.\n\n## Known limits\n\nB.\n"
    github["pulls"] += [merged(5, "feat: five", "ann", body), merged(6, "feat: six, on five", "ann")]
    github["comments"][5] = [
        *thread(1, "This wait has no bound.", reply="Fixed in 1745bb91d: bounded."),
        *thread(2, "This offset wraps past 4 GiB.", reply="Kept: the contract stops at 2^24 pages."),
        *thread(3, "A nit."),
        # accepted, on a file outside the kernels: it names no fix away
        *thread(4, "The table entry is stale.", path="aklr/core/env.py", reply="Fixed in 4444444444."),
        *thread(5, "The split-K path races on its counter.", reply="Fixed: reverted in 5555555555."),
    ]
    commit = lambda sha, message: {"sha": sha, "commit": {"message": message}}  # noqa: E731
    github["commits"][5] = [
        commit("1745bb91d1aa", "fix(gemm): bound the wait"),
        commit("2222222222bb", "fix(gemm): the fold reads its counter after the barrier"),
        commit("3333333333cc", "fix: ruff formatting"),
        commit("4444444444dd", "fix(gemm): the fold's table is regenerated"),
        commit("5555555555ee", 'Revert "feat(gemm): a split-K path"'),
    ]
    # stacked on five: its commits, by their SHAs, a revert's and one five's accepted thread names among them
    github["commits"][6] = [
        commit("2222222222bb", "fix(gemm): the fold reads its counter after the barrier"),
        commit("1745bb91d1aa", "fix(gemm): bound the wait"),
        commit("5555555555ee", 'Revert "feat(gemm): a split-K path"'),
    ]
    shared = ("aaaaaaaaaa", "fix(stack): pin a newer compiler")
    revert = ("bbbbbbbbbb", 'Revert "feat: five"')
    monkeypatch.setattr(book_weekly, "follow_ups", lambda repo_dir, at, files, number: [shared, revert])
    many = [merged(n, f"feat: {n}", "ann") for n in range(10, 15)]
    github["pulls"] += many
    # another commit of the same message, not the same commit
    github["commits"][10] = [
        commit("7777777777ff", "fix(gemm): the fold reads its counter after the barrier")
    ]
    rows, _, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None, under=UNDER)
    skip = {(row["pr"], row["kind"], row["text"].splitlines()[0]): row["skip"] for row in rows}
    assert skip[(5, "description", "A.")] == "" and skip[(5, "description", "B.")] == ""
    assert skip[(5, "description", "The e2e.")] == "its Not run section"
    assert skip[(5, "description", "Low.")] == "its Risk section"
    assert skip[(5, "review-thread", "This wait has no bound.")] == ""
    assert skip[(5, "review-thread", "This offset wraps past 4 GiB.")] == ""  # declined: answered
    assert skip[(5, "review-thread", "A nit.")] == "its author did not answer it"
    assert skip[(5, "review-thread", "The table entry is stale.")] == "on a file outside aklr/plugins/"
    assert skip[(5, "fix-commit", "fix(gemm): bound the wait")] == "the fix an accepted review thread names"
    assert skip[(5, "fix-commit", "fix: ruff formatting")] == "a housekeeping commit"
    assert skip[(5, "fix-commit", "fix(gemm): the fold reads its counter after the barrier")] == ""
    assert skip[(6, "fix-commit", "fix(gemm): the fold reads its counter after the barrier")] == (
        "an earlier pull request of the window carries it too (#5)"
    )
    assert skip[(10, "fix-commit", "fix(gemm): the fold reads its counter after the barrier")] == ""
    # five decided it through its thread: six does not decide it again
    assert skip[(6, "fix-commit", "fix(gemm): bound the wait")] == (
        "an earlier pull request of the window carries it too (#5)"
    )
    assert skip[(5, "fix-commit", "fix(gemm): the fold's table is regenerated")] == ""
    # a revert of the pull request's own is decided, though an accepted thread names it; once, where it is first
    assert skip[(5, "revert", 'Revert "feat(gemm): a split-K path"')] == ""
    assert skip[(6, "revert", 'Revert "feat(gemm): a split-K path"')] == (
        "an earlier pull request of the window carries it too (#5)"
    )
    assert all("skip" in row for row in rows)
    # a later change to the files of seven of the window's pull requests is a shared file's; a revert is decided
    assert skip[(5, "follow-up", shared[1])].startswith("it changes the files of 7")
    assert skip[(5, "revert", revert[1])] == ""


def git_repo(tmp_path):
    def git(*args, when=None):
        env = {**os.environ}
        if when:
            env.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
        return subprocess.run(
            ["git", "-C", str(tmp_path), "-c", "user.name=a", "-c", "user.email=a@b", *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout

    git("init", "-q")
    return git


DRIFT_REPORT = """DRIFT cases/a.md E1: 3 of its 4 speedup (µs) pairs are not stored with the kernels the page covers: 1.0 (2.0)
DRIFT cases/a.md the text: 2 of its 2 speedup (µs) pairs are not stored with the kernels the page covers: 1.0 (2.0)
DRIFT cases/b.md E2: 9 of its 9 speedup (µs) pairs are not stored with the kernels the page covers: 1.0 (2.0)
DRIFT cases/c.md E3: 1 of its 1 speedup (µs) pairs are not stored with the kernels the page covers: 1.0 (2.0)
3 case pages listed, 0 wrong entries, 0 pages not listed, 0 with excerpts no longer delivered, 4 Evidence lines
"""


def test_a_drifted_page_is_new_when_main_stored_its_kernels_again_after_the_stack_changed(tmp_path):
    git = git_repo(tmp_path)
    cases = tmp_path / "cases"
    cases.mkdir()
    for page, folder in (("a", "k/old"), ("b", "k/new"), ("c", None)):
        sources = {"kernel_1": {"kernel": {"dir": folder, "anchor": ["x"]}}} if folder else {}
        (cases / f"{page}.json").write_text(json.dumps({"sources": sources}))
    for when, path in (
        ("2027-01-01T00:00:00Z", "k/old/d.json"),
        ("2027-01-05T00:00:00Z", "stack.json"),
        ("2027-01-08T00:00:00Z", "k/new/d.json"),
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(when)
        git("add", "-A")
        git("commit", "-q", "-m", path, when=when)
    rows = book_weekly.drifted_pages(DRIFT_REPORT, tmp_path, cases, "stack.json")
    assert [(row["id"], row["stack"], row["lines"], row["pairs"]) for row in rows] == [
        ("drift:b", "new", 1, 9),
        ("drift:c", "-", 1, 1),
        ("drift:a", "old", 2, 5),
    ]
    assert rows[0]["kernels"] == "1/1" and rows[0]["changed"] == "2027-01-08"
    with pytest.raises(book_weekly.ReportCut):
        book_weekly.drifted_pages(DRIFT_REPORT.rsplit("3 case pages", 1)[0], tmp_path, cases, "stack.json")


def week(tmp_path, rows, drift=()):
    book_weekly.write_rows(tmp_path / "prs.jsonl", rows)
    book_weekly.write_tsv(tmp_path / "drift.tsv", book_weekly.DRIFT_COLUMNS, list(drift))
    text, table, outside = book_weekly.digest(tmp_path, "2027-01-10", "2027-01-16")
    book_weekly.write_tsv(tmp_path / "todo.tsv", book_weekly.TODO_COLUMNS, table)
    return text, table, outside


def row(pr, kind, text, skip="", merged_at="2027-01-12T00:00:00Z", **extra):
    found = book_weekly.candidate("pr", kind, f"https://x/pull/{pr}", text, pr=pr, **extra)
    return {**found, "skip": skip, "merged": merged_at}


def drifted(page, stack="new", reviewed="-"):
    return {
        "id": f"drift:{page}",
        "page": f"cases/{page}.md",
        "stack": stack,
        "lines": 1,
        "pairs": 2,
        "kernels": "1/1",
        "changed": "2027-01-12",
        "fingerprint": f"f{page}",
        "reviewed": reviewed,
    }


def test_the_digest_groups_the_candidates_to_decide_by_pull_request(tmp_path):
    rows = [
        row(9, "review-thread", "Second.\n## Not a heading", state="accepted", path="aklr/plugins/k.py"),
        row(9, "description", "First.", section="Tradeoffs"),
        row(3, "fix-commit", "fix: third"),
        row(3, "description", "Dropped.", skip="its Not run section", section="Not run"),
    ]
    text, table, outside = week(tmp_path, rows, [drifted("a")])
    assert outside == []
    assert [(entry["pr"], entry["kind"]) for entry in table] == [
        (3, "fix-commit"),
        (9, "description"),
        (9, "review-thread"),
    ]
    assert text.index("## #3") < text.index("## #9") < text.index("## Drifted case pages")
    assert "> ## Not a heading" in text and "| description | its Not run section | 1 |" in text
    assert (tmp_path / "todo.tsv").read_text().splitlines()[0] == "id\tpr\tkind\tstate\tsummary"


def test_a_candidate_merged_outside_the_window_stops_the_digest(tmp_path):
    rows = [row(3, "fix-commit", "fix: third", merged_at="2027-01-09T23:00:00Z")]
    _, _, outside = week(tmp_path, rows)
    assert len(outside) == 1 and "outside 2027-01-10 to 2027-01-16" in outside[0]
    assert book_weekly.main(["digest", str(tmp_path), "--since", "2027-01-10", "--until", "2027-01-16"]) == 1


def decide(tmp_path, lines):
    (tmp_path / "decisions.tsv").write_text("".join("\t".join(line) + "\n" for line in lines))
    return book_weekly.check_decisions(tmp_path)


def test_every_candidate_is_decided_and_few_are_deferred_each_for_its_own_reason(tmp_path):
    rows = [row(n, "fix-commit", f"fix: {n}") for n in range(10)]
    _, table, _ = week(tmp_path, rows, [drifted(page) for page in "abcdefg"])
    ids = [entry["id"] for entry in table]
    pages = [(f"drift:{page}", "not-drifted", "-", "its pairs moved 3.1% at most") for page in "abcde"]
    pages += [
        (f"drift:{page}", "cannot-check-alone", "-", "a second definition stores its sizes") for page in "fg"
    ]
    done = [(ident, "not-kernel-knowledge", "-", "a CI timeout") for ident in ids[1:]]
    last = len(done) + len(pages) + 1  # the line after them
    report, wrong = decide(
        tmp_path, [*done, *pages, (ids[0], "changed", "gemm/fold.md", "the wait is bounded")]
    )
    assert wrong == [] and report[0].startswith("candidates: 10, decided 10")
    # no page moved enough to refresh, and every one was taken: none is due any more
    assert report[1].startswith("drifted pages: 7, 5 due, 7 taken, 0 refreshed")
    assert book_weekly.main(["decisions", str(tmp_path)]) == 0
    # the same table with no pull request opened: its change to the book went nowhere
    assert book_weekly.main(["decisions", str(tmp_path), "--no-pull-request"]) == 1

    _, wrong = decide(tmp_path, [*done[1:], *pages])
    assert wrong == [f"2 of the 10 candidates have no decision: {ids[0]}, {ids[1]}"]
    _, wrong = decide(tmp_path, [*done, *pages, (ids[0], "changed", "-", "the wait")])
    assert wrong == [f"line {last}: {ids[0]} is changed: name the page"]
    _, wrong = decide(tmp_path, [*done, *pages[:4], (ids[0], "skimmed", "-", "x")])
    assert any("'skimmed' is not one of" in line for line in wrong)
    assert any(
        "0 drifted pages refreshed, 5 due" in line
        and "drift:e, drift:f, drift:g (3) have no decision" in line
        for line in wrong
    )
    _, wrong = decide(
        tmp_path,
        [*done, *pages[1:], ("drift:a", "not-drifted", "-", "small"), (ids[0], "changed", "a.md", "x")],
    )
    assert "line 16: drift:a is not-drifted: give the largest move it found, in %" in wrong
    late = [(ident, "deferred", "-", "not read one by one this round") for ident in ids[:3]]
    _, wrong = decide(tmp_path, [*late, *done[2:], *pages])
    assert sum("deferred with no reason of its own" in line for line in wrong) == 3
    assert "3 of the 10 candidates are deferred: at most 20%" in wrong
    same = [(ident, "deferred", "-", "needs a GPU run nobody scheduled yet") for ident in ids[:2]]
    assert decide(tmp_path, [*same, *done[1:], *pages])[1] == []
    _, wrong = decide(
        tmp_path, [*done, *pages, (ids[1], "changed", "a.md", "x"), ("zzz", "changed", "a.md", "x")]
    )
    assert f"line {last}: {ids[1]} is decided twice" in wrong and any(
        "zzz is no candidate" in line for line in wrong
    )


def test_a_drifted_page_waits_for_the_stack_only_when_main_did_not_measure_it_since(tmp_path):
    _, _, _ = week(tmp_path, [], [drifted("a"), drifted("b", "old")])
    _, wrong = decide(
        tmp_path, [("drift:a", "old-stack", "-", "the stack changed"), ("drift:b", "old-stack", "-", "x")]
    )
    assert wrong == ["line 1: drift:a: main stored its kernels' values again after the stack last changed"]
    assert decide(tmp_path, [("drift:a", "refreshed", "-", "claim c1")])[1] == []
    # nothing handed: nothing to decide, and no table is needed
    empty = tmp_path / "empty"
    week(empty, [])
    assert book_weekly.check_decisions(empty)[1] == []


def claim(ident, page, under, copies=()):
    test = {"kind": "validate", "under": under, "where": {"m": 1}}
    return {"id": ident, "page": page, "new": "x", "test": test, "copies": [{"page": p} for p in copies]}


def test_drifted_pages_are_refreshed_until_five_are_and_each_kernel_has_its_claim(tmp_path):
    week(tmp_path, [], [drifted(page) for page in "abcdef"])
    cases = tmp_path / "cases"
    cases.mkdir()
    for page in "abcdef":
        sources = {f"k{n}": {"kernel": {"dir": f"k/{page}{n}"}} for n in (1, 2)}
        (cases / f"{page}.json").write_text(json.dumps({"sources": sources}))
    manifest = tmp_path / "manifest.json"
    claims = [claim(f"c{page}", f"cases/{page}.md", f"k/{page}1") for page in "abcde"]
    claims.append(claim("cb2", "gemm/other.md", "k/b2/", copies=["cases/b.md"]))  # on the page through a copy
    manifest.write_text(json.dumps({"claims": claims}))
    refreshed = [(f"drift:{page}", "refreshed", f"k/{page}1", "claims below") for page in "acde"]
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1, k/b2", "claims cb, cb2")]
    report, wrong = decide_with(tmp_path, lines, manifest, cases)
    assert wrong == [] and report[1].startswith("drifted pages: 6, 5 due, 5 taken, 5 refreshed")
    args = ["decisions", str(tmp_path), "--manifest", str(manifest), "--cases", str(cases)]
    assert book_weekly.main(args) == 0

    # four refreshed and one left to take: the fifth is due
    _, wrong = decide_with(tmp_path, refreshed, manifest, cases)
    assert wrong == [
        "4 drifted pages refreshed, 5 due: take pages from the top of drift.tsv until 5 are refreshed or none is "
        "left; before them, drift:b, drift:f (2) have no decision"
    ]
    # a folder with no claim of its own, one the page does not map, and a refreshed page that names none
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1,k/b3", "x"), ("drift:f", "refreshed", "-", "x")]
    _, wrong = decide_with(tmp_path, lines, manifest, cases)
    assert wrong == [
        "line 5: drift:b: k/b3 is no kernel folder cases/b.md maps",
        "line 6: drift:f is refreshed: name in its page column the kernel folders it refreshed",
    ]
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1", "x"), ("drift:f", "refreshed", "k/f2", "x")]
    assert decide_with(tmp_path, lines, manifest, cases)[1] == [
        "line 6: drift:f: no validate claim measures k/f2 on cases/f.md"
    ]


def decide_with(tmp_path, lines, manifest, cases):
    (tmp_path / "decisions.tsv").write_text("".join("\t".join(line) + "\n" for line in lines))
    return book_weekly.check_decisions(tmp_path, True, manifest, cases)


def test_the_first_pages_of_drift_tsv_are_taken_and_only_an_old_one_waits_for_the_stack(tmp_path):
    week(tmp_path, [], [drifted(page) for page in "abcdefg"] + [drifted("u", "-"), drifted("o", "old")])
    # the last five refreshed, the first two not taken: the first five are due
    late = [(f"drift:{page}", "refreshed", "-", "x") for page in "cdefg"]
    _, wrong = decide(tmp_path, late)
    assert wrong == [
        "5 drifted pages refreshed, 5 due: take pages from the top of drift.tsv until 5 are refreshed or none is "
        "left; before them, drift:a, drift:b (2) have no decision"
    ]
    first = [(f"drift:{page}", "refreshed", "-", "x") for page in "abcde"]
    assert decide(tmp_path, first)[1] == []
    # a page whose stack drift.tsv does not know may not wait for one; an old page may
    waits = [("drift:u", "old-stack", "-", "x"), ("drift:o", "old-stack", "-", "x")]
    _, wrong = decide(tmp_path, [*first, *waits])
    assert wrong == [
        "line 6: drift:u: drift.tsv does not know its stack: old-stack is for a page it calls old"
    ]


def test_a_page_found_with_nothing_to_refresh_is_taken_last_until_its_drift_changes(tmp_path):
    week(tmp_path, [], [drifted(page, reviewed="not-drifted" if page in "ab" else "-") for page in "abcdef"])
    # a and b were found with nothing to refresh, the same drift since: c to f are taken, and four are due
    first = [(f"drift:{page}", "refreshed", "-", "x") for page in "cdef"]
    report, wrong = decide(tmp_path, first)
    assert wrong == [] and report[1].startswith("drifted pages: 6, 4 due, 4 taken, 4 refreshed")
    # what marks them: an earlier run's fingerprint and decision
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    rows = [drifted("a"), drifted("b"), drifted("c")]
    book_weekly.write_tsv(earlier / "drift.tsv", book_weekly.DRIFT_COLUMNS, rows)
    (earlier / "decisions.tsv").write_text(
        "drift:a\tnot-drifted\t-\tmoved 3%\ndrift:b\trefreshed\tk/b\tc1\ndrift:c\tcannot-check-alone\t-\tx\n"
    )
    assert book_weekly.reviewed_before(earlier) == {
        "drift:a": ("fa", "not-drifted"),
        "drift:c": ("fc", "cannot-check-alone"),
    }
    assert book_weekly.reviewed_before(tmp_path / "none") == {}


def test_a_page_is_new_by_its_own_definitions_not_by_a_sibling_in_their_folder(tmp_path):
    git = git_repo(tmp_path)
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "a.json").write_text(
        json.dumps({"sources": {"k1": {"kernel": {"dir": "k/x", "anchor": ["one"]}}}})
    )
    for when, path in (
        ("2027-01-01T00:00:00Z", "k/x/one.json"),
        ("2027-01-05T00:00:00Z", "stack.json"),
        ("2027-01-08T00:00:00Z", "k/x/two.json"),  # another definition of the folder, measured since
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(when)
        git("add", "-A")
        git("commit", "-q", "-m", path, when=when)
    report = DRIFT_REPORT.replace("cases/b.md", "cases/a.md").replace("cases/c.md", "cases/a.md")
    one = lambda top, entry: "k/x/one.json"  # noqa: E731 - the definition the page's anchor resolves to
    (row,) = book_weekly.drifted_pages(report, tmp_path, cases, "stack.json", resolve=one)
    assert (row["stack"], row["kernels"], row["changed"]) == ("old", "0/1", "2027-01-01")
    lines = [line for line in report.splitlines() if line.startswith("DRIFT")]
    assert row["fingerprint"] == book_weekly.fingerprint(lines)
    # the same drift an earlier run found nothing to refresh on is marked, a changed one is not
    (row,) = book_weekly.drifted_pages(
        report, tmp_path, cases, "stack.json", {"drift:a": (row["fingerprint"], "not-drifted")}, one
    )
    assert row["reviewed"] == "not-drifted"
    (row,) = book_weekly.drifted_pages(
        report, tmp_path, cases, "stack.json", {"drift:a": ("0" * 12, "not-drifted")}, one
    )
    assert row["reviewed"] == "-"
