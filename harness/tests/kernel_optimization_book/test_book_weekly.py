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


def test_a_pull_request_gh_lists_from_outside_the_window_is_left_out(github, tmp_path, capsys):
    github["pulls"] += [
        merged(1, "feat: before", "ann", "## Tradeoffs\n\nA.\n", at="2027-01-09T23:59:59Z"),
        merged(2, "feat: in", "ann", "## Tradeoffs\n\nB.\n", at="2027-01-10T00:00:00Z"),
        merged(3, "feat: last day", "ann", "## Tradeoffs\n\nC.\n", at="2027-01-16T23:59:59Z"),
        merged(4, "feat: after", "ann", "## Tradeoffs\n\nD.\n", at="2027-01-17T00:00:01Z"),
    ]
    rows, read = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert [entry["pr"] for entry in read] == [2, 3] and {row["pr"] for row in rows} == {2, 3}
    assert "gh listed 2 pull requests merged outside 2027-01-10 to 2027-01-16" in capsys.readouterr().err
    assert all(row["merged"].startswith(("2027-01-10", "2027-01-16")) for row in rows)
    assert (
        book_weekly.main(
            ["prs", "--since", "2027-01-10", "--until", "2027-01-16", "--repo", REPO, "--out", str(tmp_path)]
        )
        == 0
    )
    window = json.loads((tmp_path / "window.json").read_text())
    assert [entry["pr"] for entry in window["prs"]] == [2, 3]


def test_a_window_gh_may_have_listed_in_part_is_refused(github, tmp_path, capsys):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in range(book_weekly.PR_LIMIT)]
    with pytest.raises(book_weekly.WindowTooFull):
        book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert book_weekly.main(["prs", "--since", "2027-01-10", "--repo", REPO, "--out", str(tmp_path)]) == 1
    assert "read a shorter window" in capsys.readouterr().err
    assert not (tmp_path / "prs.jsonl").exists()


def test_a_later_fix_of_several_pull_requests_files_is_one_candidate(github, monkeypatch):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in (3, 4, 5)]
    fix = ("1745bb91d1", "fix(gemm): the waits of three kernels are bounded")
    monkeypatch.setattr(
        book_weekly, "follow_ups", lambda repo_dir, at, files, number: [fix] if number > 3 else []
    )
    rows, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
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
    for page, anchor in (("a", "one"), ("b", "two"), ("c", None)):
        sources = {"k1": {"kernel": {"dir": "k/x", "anchor": [anchor]}}} if anchor else {}
        (cases / f"{page}.json").write_text(json.dumps({"sources": sources}))
    for when, path in (
        ("2027-01-01T00:00:00Z", "k/x/one.json"),
        ("2027-01-05T00:00:00Z", "stack.json"),
        ("2027-01-08T00:00:00Z", "k/x/two.json"),  # b's definition, beside a's, measured since
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(when)
        git("add", "-A")
        git("commit", "-q", "-m", path, when=when)
    # by the definition an entry's anchor resolves to, not its folder: a is old though its folder changed since
    by_anchor = lambda top, entry: f"k/x/{entry['kernel']['anchor'][0]}.json"  # noqa: E731
    where = (tmp_path, cases, "stack.json")
    rows = book_weekly.drifted_pages(DRIFT_REPORT, *where, resolve=by_anchor)
    assert [
        (row["id"], row["stack"], row["kernels"], row["changed"], row["lines"], row["pairs"]) for row in rows
    ] == [
        ("drift:b", "new", "1/1", "2027-01-08", 1, 9),
        ("drift:c", "-", "0/0", "-", 1, 1),
        ("drift:a", "old", "0/1", "2027-01-01", 2, 5),
    ]
    lines = [line for line in DRIFT_REPORT.splitlines() if line.startswith("DRIFT cases/b.md")]
    assert rows[0]["fingerprint"] == book_weekly.fingerprint(lines)
    # a page an earlier run found nothing to refresh on is taken last while its drift is the same
    again = book_weekly.drifted_pages(DRIFT_REPORT, *where, {"drift:b": rows[0]["fingerprint"]}, by_anchor)
    assert [(row["id"], row["reviewed"]) for row in again] == [
        ("drift:c", "-"),
        ("drift:a", "-"),
        ("drift:b", "not-drifted"),
    ]
    assert book_weekly.drifted_pages(DRIFT_REPORT, *where, {"drift:b": "0" * 12}, by_anchor) == rows
    # a report cut short, or with a DRIFT line in a form not read, would drop pages
    for report in (DRIFT_REPORT.rsplit("3 case pages", 1)[0], DRIFT_REPORT.replace(" speedup", " time", 1)):
        with pytest.raises(book_weekly.ReportCut):
            book_weekly.drifted_pages(report, *where, resolve=by_anchor)


def week(tmp_path, rows, drift=()):
    book_weekly.write_rows(tmp_path / "prs.jsonl", rows)
    book_weekly.write_tsv(tmp_path / "drift.tsv", book_weekly.DRIFT_COLUMNS, list(drift))
    text, table = book_weekly.digest(tmp_path)
    book_weekly.write_tsv(tmp_path / "todo.tsv", book_weekly.TODO_COLUMNS, table)
    return text, table


def row(pr, kind, text, skip="", **extra):
    return {**book_weekly.candidate("pr", kind, f"https://x/pull/{pr}", text, pr=pr, **extra), "skip": skip}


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


def decide(tmp_path, lines, manifest=None, cases=None):
    (tmp_path / "decisions.tsv").write_text("".join("\t".join(line) + "\n" for line in lines))
    return book_weekly.check_decisions(tmp_path, True, manifest, cases)


def test_every_candidate_is_decided_and_few_are_deferred_each_for_its_own_reason(tmp_path):
    rows = [row(n, "fix-commit", f"fix: {n}") for n in range(10)]
    _, table = week(tmp_path, rows, [drifted(page) for page in "abcdefg"])
    ids = [entry["id"] for entry in table]
    pages = [(f"drift:{page}", "not-drifted", "-", "its pairs moved 3.1% at most") for page in "abcde"]
    pages += [
        (f"drift:{page}", "cannot-check-alone", "-", "a second definition stores its sizes") for page in "fg"
    ]
    done = [
        (ident, "not-kernel-knowledge", "-", f"a CI timeout of job {n}") for n, ident in enumerate(ids[1:])
    ]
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
    # every decision that leaves the book as it is gives its own reason, not one copied onto many
    same = [(ident, "not-kernel-knowledge", "-", "a change to CI alone") for ident in ids[:4]]
    _, wrong = decide(tmp_path, [*same, (ids[4], "repo-rule", "-", "a rule"), *done[4:], *pages])
    assert wrong == [
        f"line 5: {ids[4]} is repo-rule with no reason of its own: 'a rule'",
        "4 decisions share one reason ('a change to ci alone'): each gives its own",
    ]
    _, wrong = decide(
        tmp_path, [*done, *pages, (ids[1], "changed", "a.md", "x"), ("zzz", "changed", "a.md", "x")]
    )
    assert f"line {last}: {ids[1]} is decided twice" in wrong and any(
        "zzz is no candidate" in line for line in wrong
    )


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
    report, wrong = decide(tmp_path, lines, manifest, cases)
    assert wrong == [] and report[1].startswith("drifted pages: 6, 5 due, 5 taken, 5 refreshed")
    args = ["decisions", str(tmp_path), "--manifest", str(manifest), "--cases", str(cases)]
    assert book_weekly.main(args) == 0

    # four refreshed and one left to take: the fifth is due
    _, wrong = decide(tmp_path, refreshed, manifest, cases)
    assert wrong == [
        "4 drifted pages refreshed, 5 due: take pages from the top of drift.tsv until 5 are refreshed or none is "
        "left; before them, drift:b, drift:f (2) have no decision"
    ]
    # a folder with no claim of its own, one the page does not map, and a refreshed page that names none
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1,k/b3", "x"), ("drift:f", "refreshed", "-", "x")]
    _, wrong = decide(tmp_path, lines, manifest, cases)
    assert wrong == [
        "line 5: drift:b: k/b3 is no kernel folder cases/b.md maps",
        "line 6: drift:f is refreshed: name in its page column the kernel folders it refreshed",
    ]
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1", "x"), ("drift:f", "refreshed", "k/f2", "x")]
    assert decide(tmp_path, lines, manifest, cases)[1] == [
        "line 6: drift:f: no validate claim measures k/f2 on cases/f.md"
    ]
