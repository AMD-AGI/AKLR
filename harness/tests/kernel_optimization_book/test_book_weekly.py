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


@pytest.mark.parametrize(
    "failure", ["HTTP 504: Gateway Timeout", "GraphQL: Something went wrong while executing your query"]
)
def test_large_window_recovers_the_same_file_scope_after_a_timeout(github, monkeypatch, failure):
    def small_only(*args):
        calls.append(args)
        if "files" in args[-1].split(","):
            raise subprocess.CalledProcessError(1, args, stderr=failure)
        return [
            {k: v for k, v in merged(n, "fix: fused GEMM", "ann").items() if k != "files"} for n in (2, 3, 4)
        ]

    calls, seen = [], []
    monkeypatch.setattr(book_weekly, "gh_json", small_only)
    monkeypatch.setattr(book_weekly, "follow_ups", lambda _, at, files, n: seen.append((n, files)) or [])
    github["files"].update({2: [{"filename": "aklr/plugins/a.py"}], 3: [{"filename": "docs/a.md"}]})
    rows, read = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None, under=UNDER)
    assert len(calls) == 2 and calls[0][:-1] == calls[1][:-1]
    assert [r["pr"] for r in read if not r["skip"]] == [2]
    assert seen == [(2, ["aklr/plugins/a.py"])]
    assert all(f"repos/o/r/pulls/{n}/files?per_page=100" in github["paged"] for n in (2, 3, 4))


def test_failed_window_does_not_retry_with_fewer_fields_for_auth_errors(github, monkeypatch):
    calls = []

    def refused(*args):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args, stderr="HTTP 403: Forbidden")

    monkeypatch.setattr(book_weekly, "gh_json", refused)
    with pytest.raises(subprocess.CalledProcessError):
        book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert len(calls) == 1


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
        tmp_path, [*done, *pages, (ids[0], "changed", "gemm/small_m.md", "the wait is bounded")]
    )
    assert wrong == [] and report[0].startswith("candidates: 10, decided 10")
    # no page moved enough to refresh, and every one was taken: none is due any more
    assert report[-1].startswith("drifted pages: 7, 5 due, 7 taken, 0 refreshed")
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
        [
            *done,
            *pages[1:],
            ("drift:a", "not-drifted", "-", "small"),
            (ids[0], "changed", "gemm/small_m.md", "x"),
        ],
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


def claim(ident, page, under, copies=(), candidates=()):
    test = {"kind": "validate", "under": under, "where": {"m": 1}}
    return {
        "id": ident,
        "page": page,
        "new": "x",
        "test": test,
        "copies": [{"page": p} for p in copies],
        "candidates": list(candidates),
    }


def test_drifted_pages_are_refreshed_until_five_are_and_each_kernel_has_its_claim(tmp_path):
    week(tmp_path, [], [drifted(page) for page in "abcdef"])
    cases = tmp_path / "cases"
    cases.mkdir()
    for page in "abcdef":
        sources = {f"k{n}": {"kernel": {"dir": f"k/{page}{n}"}} for n in (1, 2)}
        (cases / f"{page}.json").write_text(json.dumps({"sources": sources}))
    manifest = tmp_path / "manifest.json"
    claims = [claim(f"c{page}", f"cases/{page}.md", f"k/{page}1", (), [f"drift:{page}"]) for page in "abcde"]
    claims.append(
        claim("cb2", "gemm/other.md", "k/b2/", ["cases/b.md"], ["drift:b"])
    )  # on the page through a copy
    manifest.write_text(json.dumps({"claims": claims}))
    refreshed = [(f"drift:{page}", "refreshed", f"k/{page}1", "claims below") for page in "acde"]
    lines = [*refreshed, ("drift:b", "refreshed", "k/b1, k/b2", "claims cb, cb2")]
    report, wrong = decide(tmp_path, lines, manifest, cases)
    assert wrong == [] and report[-1].startswith("drifted pages: 6, 5 due, 5 taken, 5 refreshed")
    args = ["decisions", str(tmp_path), "--manifest", str(manifest), "--cases", str(cases)]
    assert book_weekly.main(args) == 0

    # four refreshed and one left to take: the fifth is due, and its claims are for a page nobody decided
    _, wrong = decide(tmp_path, refreshed, manifest, cases)
    assert [line.split(":")[0] for line in wrong[:2]] == ["claim cb", "claim cb2"]
    assert wrong[2:] == [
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


KERNEL = "aklr/plugins/x/impls/flydsl/op/0.json"  # a kernel's own definition
# Threads as the weekly run meets them: the reviewer's question does not hold the lesson, its author's answer does
REUSED = (
    "The first stage reads the weights from LDS without a barrier before the next stage fills that storage again.",
    "Confirmed, and fixed in `b40d888fc`: the stage now ends with a barrier after its last read. A race detector "
    "reports the old kernel and not the new one; validation passed with both.",
)
PADDED = (
    "The matrix loads read rows of LDS this launch never wrote when fewer than 16 rows are live.",
    "They do, and those rows reach only the output columns past the last row, which are not stored, so zeroing them "
    "would add stores and change no result. No change here.",
)
KEPT = (
    "The scale is applied after a sum that overflows for an accepted input.",
    "Not changed in this pull request: main's kernel has the same source, and a fix belongs there.",
)


def thread(pr, question, reply, path=KERNEL, state="replied", **more):
    return row(pr, "review-thread", f"{question}{book_weekly.ANSWER}{reply}", path=path, state=state, **more)


def evidence(tmp_path, *lines):
    (tmp_path / "evidence.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


ABSTRACT = {
    "condition": "LDS one stage reads is filled again by the next",
    "counter": "the next stage writes other bytes of it",
    "detect": "a race detector; an accuracy check passes",
}


def test_all_an_author_answered_is_kept_and_the_last_word_is_the_state():
    said = [{"user": {"login": who}, "body": body} for who, body in
            (("a", "Not run yet."), ("b", "Fixed?"), ("a", "Fixed in 0aca6bf45: a barrier."), ("a", "Thanks."))]  # fmt: skip
    assert book_weekly.reply_state("a", said) == (
        "accepted",
        "Not run yet.\n\nFixed in 0aca6bf45: a barrier.\n\nThanks.",
    )
    assert book_weekly.reply_state("c", said) == ("unanswered", "")


def test_a_candidate_on_how_a_kernel_is_written_is_told_from_the_rest(tmp_path):
    rows = [
        thread(1, *REUSED),
        thread(2, *PADDED),
        thread(3, "The route lacks a test.", "Fixed in 0aca6bf45: added.", path="aklr/plugins/x/api.py"),
        thread(3, "The epoch is a race between ranks.", "It is taken once.", path="aklr/plugins/x/api.py"),
        row(4, "fix-commit", "fix: no LDS race between the two waves"),
        row(4, "fix-commit", "fix: the exchange of two streams changes the default"),
    ]
    text, table = week(tmp_path, rows)
    assert [entry["look"] for entry in table] == ["fixed", "answered", "-", "answered", "unanswered", "-"]
    # the summary is the question's: how much was answered shows, and what was not is not taken for the whole
    assert table[0]["answer"] == len(REUSED[1].split()) and "race detector" not in table[0]["summary"]
    assert "(second look: fixed)" in text and "> Author: Confirmed, and fixed" in text
    # a pull request's candidates are a file of their own
    assert book_weekly.main(["digest", str(tmp_path)]) == 0
    files = {path.name: path.read_text() for path in (tmp_path / "digest").iterdir()}
    assert sorted(files) == ["1.md", "2.md", "3.md", "4.md"]
    assert "race detector" in files["1.md"] and "race detector" not in files["2.md"]


def test_a_fix_or_a_rebuttal_is_not_dropped_by_a_category(tmp_path):
    rows = [thread(1, *REUSED), thread(2, *PADDED), thread(3, *KEPT)]
    reused, padded, kept = (entry["id"] for entry in week(tmp_path, rows)[1])
    lines = [
        (ident, "serving-defect", "-", f"a defect of the kernel of pull request {n}")
        for n, ident in enumerate((reused, padded, kept))
    ]
    # as the run that read one line of each wrote them
    _, wrong = decide(tmp_path, lines)
    assert len(wrong) == 3 and all("no line in evidence.jsonl" in line for line in wrong)
    # a quote of the question is no sign that the answer was read, and the answer refuses the category
    shown = {
        "id": reused,
        "status": "live",
        "quote": "without a barrier before the next stage fills that storage",
    }
    left = {
        "id": kept,
        "status": "live",
        "quote": "Not changed in this pull request: main's kernel has the same source",
    }
    rebuts = {"id": padded, "status": "refuted", "quote": "reach only the output columns past the last row"}
    evidence(tmp_path, shown, rebuts, left)
    _, wrong = decide(tmp_path, lines)
    assert [line.split(": ", 2)[2].split(":")[0] for line in wrong] == [
        "its quote is not 6 words or more in a row of its author's answer",
        "its author's answer names a fix",
        "serving-defect and refuted",
    ]
    # what is still live is not listed for a test in the pull request's body, nor passed off as another kind
    evidence(tmp_path, left)
    for other in ("no-general-lesson", "needs-claim-no-test", "repo-rule"):
        _, wrong = decide(tmp_path, [(kept, other, "-", "measure: the scaled sum missing: a driver for it")])
        assert any("and live: a defect still live is a serving-defect" in line for line in wrong)
    fixed = {
        "id": reused,
        "status": "fixed",
        "quote": "the stage now ends with a barrier after its last read",
    }
    evidence(tmp_path, fixed, rebuts, left)
    taken = [(reused, "changed", "gemm/small_m.md", "a barrier after the last read"), lines[2]]
    _, wrong = decide(tmp_path, [*taken, (padded, "no-general-lesson", "-", "one tile's own padding rule")])
    assert wrong == [
        f"line 3: {padded}: no-general-lesson: its evidence gives no condition, no counter, no detect"
    ]
    evidence(tmp_path, fixed, {**rebuts, **ABSTRACT}, left)
    report, wrong = decide(
        tmp_path, [*taken, (padded, "no-general-lesson", "-", "one tile's own padding rule")]
    )
    assert wrong == []
    assert report[1] == (
        "second look: 3 on how a kernel is written, 1 decided to change the book: fixed 1 (changed 1); "
        "refuted 1 (no-general-lesson 1); live 1 (serving-defect 1)"
    )


def test_a_window_whose_evidence_says_why_may_teach_nothing_new(tmp_path):
    (ident,) = (entry["id"] for entry in week(tmp_path, [thread(1, *REUSED)])[1])
    (tmp_path / "evidence.jsonl").write_text(f'{{"id": "{ident}", "quote": "a "b""}}\n["{ident}"]\n')
    _, wrong = decide(tmp_path, [(ident, "no-general-lesson", "-", "its storage is one kernel's own")])
    assert [line.split(":")[0] for line in wrong[:2]] == [
        f"evidence.jsonl line {n} is no JSON object" for n in (1, 2)
    ]
    evidence(
        tmp_path,
        {"id": ident, "status": "fixed", "quote": "ends with a barrier after its last read", **ABSTRACT},
    )
    report, wrong = decide(tmp_path, [(ident, "no-general-lesson", "-", "its storage is one kernel's own")])
    assert wrong == [] and "0 decided to change the book" in report[1]


def test_what_the_book_says_already_is_quoted_from_the_page_before_the_change(tmp_path):
    book = tmp_path / "repo/book"
    (book / "gemm").mkdir(parents=True)
    git = git_repo(tmp_path / "repo")
    page = book / "gemm/fold.md"
    page.write_text("**A leftover word** equal to\nthis launch's `tag` is taken as this call's partial.\n")
    git("add", "-A")
    git("commit", "-qm", "book")
    page.write_text(page.read_text() + "A barrier orders the last read of a slot before its refill.\n")
    (ident,) = (entry["id"] for entry in week(tmp_path, [row(1, "fix-commit", "fix: the tag is wider")])[1])

    def wrong(reason, base="HEAD", where="gemm/fold.md"):
        (tmp_path / "decisions.tsv").write_text(f"{ident}\talready-in-book\t{where}\t{reason}\n")
        return book_weekly.check_decisions(tmp_path, book=book, base=base)[1]

    assert wrong('it says "a leftover word equal to this launch\'s tag is taken"') == []
    assert "quote gemm/fold.md's own words" in wrong("it covers leftover words equal to the tag")[0]
    assert "does not say" in wrong('it says "a leftover word ... is taken as this call\'s partial"')[0]
    assert "does not say" in wrong('it says "a leftover word equal"')[0]  # too few to be found by design
    assert (
        "is no page of the book"
        in wrong('it says "a leftover word equal to this launch\'s tag"', where="a.md")[0]
    )
    # what this change adds was not there already
    added = 'it says "a barrier orders the last read of a slot"'
    assert "does not say" in wrong(added)[0] and wrong(added, base=None) == []


def test_the_candidates_are_checked_before_the_drifted_pages_are_due(tmp_path):
    _, table = week(tmp_path, [row(1, "fix-commit", "fix: a")], [drifted("a")])
    line = f"{table[0]['id']}\tnot-kernel-knowledge\t-\ta change to CI alone\n"
    (tmp_path / "decisions.tsv").write_text(line)
    assert book_weekly.main(["decisions", str(tmp_path)]) == 1
    assert book_weekly.main(["decisions", str(tmp_path), "--candidates-only"]) == 0


def test_what_a_window_leaves_open_goes_to_the_next_ones_and_not_for_ever(tmp_path):
    first, results = tmp_path / "first", tmp_path / "results"
    results.mkdir()
    rows = [row(1, "fix-commit", "fix: a ring of four"), row(2, "fix-commit", "fix: b")]
    asked, other = (entry["id"] for entry in week(first, rows, [drifted("a")])[1])
    no_test = (asked, "needs-claim-no-test", "-", "the ring of four is faster than two")
    done = [
        (other, "not-kernel-knowledge", "-", "a change to CI alone"),
        ("drift:a", "refreshed", "k/a", "claim c1"),
    ]
    assert "its reason says `measure:" in decide(first, [no_test, *done])[1][0]
    no_test = (*no_test[:3], "measure: a ring of 4 against 2 at m 64 missing: a driver that sets the ring")
    decide(first, [no_test, *done])
    assert book_weekly.main(["decisions", str(first), "--open", str(first / "open.jsonl")]) == 0

    # its GPU check: a refreshed page (`drift` finds it again), a claim no GPU ran, one two GPUs measured and differ on
    claims = [
        claim("c1", "cases/a.md", "k/a"),
        claim("c2", "gemm/small_m.md", "k/b"),
        claim("c3", "gemm/correctness.md", "k/c"),
    ]
    (results / "manifest.json").write_text(json.dumps({"claims": claims}))
    causes = {"c1": "infrastructure", "c2": "infrastructure", "c3": "undecided"}
    checked = {cid: {"status": "NOT_RUN", "cause": cause, "reason": "why"} for cid, cause in causes.items()}
    (results / "results.json").write_text(json.dumps({"run_url": "https://x/runs/9", "claims": checked}))

    earlier = first
    for window in range(1, book_weekly.CARRIES + 2):
        folder = tmp_path / f"window{window}"
        assert book_weekly.main(["carry", str(earlier), "--results", str(results), "--out", str(folder)]) == 0
        text, table = week(folder, [])
        if window > book_weekly.CARRIES:
            break
        assert [(entry["id"] == asked, entry["kind"]) for entry in table] == [
            (True, "fix-commit"),
            (False, "unmeasured-claim"),
        ]
        assert f"Carried, window {window} of 3: measure: a ring of 4 against 2" in text
        assert (
            "infrastructure: why" in text
            and '"page": "gemm/small_m.md"' in text
            and "gemm/correctness.md" not in text
        )
        # the claim is written again and once more not measured: its windows go on counting
        assert (
            decide(folder, [no_test, (table[1]["id"], "changed", "gemm/small_m.md", "claim c2 again")])[1]
            == []
        )
        assert book_weekly.main(["decisions", str(folder), "--open", str(folder / "open.jsonl")]) == 0
        (results / "manifest.json").write_text(json.dumps({"claims": claims[1:]}))
        earlier = folder
    assert table == [] and "left open in 3 windows, still missing: measure: a ring of 4" in text
    # a claim measured by a script takes it along: the run that wrote it is over
    script = {"id": "c9", "page": "gemm/d.md", "new": "x", "test": {"kind": "script", "file": "c9.py"}}
    (first / "verify").mkdir()
    (first / "verify/c9.py").write_text("print('BOOK_VERIFY a race')\n")
    # and a manifest the GPU check refused is passed over where it cannot be read, not a week that stops
    (results / "manifest.json").write_text(
        json.dumps({"claims": ["c1", {"id": "c2"}, {**script, "test": 3}, script]})
    )
    left = {"c9": {"status": "NOT_RUN", "cause": "run-failed", "reason": "exited 1"}, "c2": None}
    (results / "results.json").write_text(json.dumps({"claims": left}))
    (carried,) = book_weekly.unmeasured_claims(first, results)
    assert json.loads(carried["text"])["script"] == "print('BOOK_VERIFY a race')\n"
    assert book_weekly.second_look(carried) == "-"
    (results / "results.json").write_text('{"claims": []}')
    assert book_weekly.unmeasured_claims(first, results) == []
    # nothing kept of an earlier run, or of its GPU check, is no failure
    assert (
        book_weekly.main(["carry", str(tmp_path / "none"), "--results", str(tmp_path), "--out", str(folder)])
        == 0
    )
    assert (folder / "carried.jsonl").read_text() == ""


def test_a_mark_is_no_word_of_a_quote(tmp_path):
    (tmp_path / "gemm").mkdir()
    (tmp_path / "gemm/tile.md").write_text(
        "| a | b |\n|---|---|\nA barrier orders the last read of a slot.\n"
    )
    for empty in (
        "| | | | | |",
        "- - - - - -",
        "** ** ** ** ** **",
        "\u200b \u200b \u200b \u200b \u200b \u200b",
        "a | | | | |",
    ):
        assert "does not say" in book_weekly.check_coverage(
            f'it says "{empty}"', "gemm/tile.md", tmp_path, None
        )
        (ident,) = (entry["id"] for entry in week(tmp_path, [thread(1, *REUSED)])[1])
        evidence(tmp_path, {"id": ident, "status": "fixed", "quote": empty})
        _, wrong = decide(tmp_path, [(ident, "changed", "gemm/small_m.md", "a barrier after the last read")])
        assert len(wrong) == 1 and "its quote is not 6 words or more" in wrong[0]
    # nor is a part of one: `fold` is not `unfold`
    assert not book_weekly.quotes(
        "rrier orders the last read of a slot", "A barrier orders the last read of a slot"
    )


def test_a_short_answer_is_quoted_whole_and_shown_by_what_it_stands_on(tmp_path):
    message = "fix: the stage ends with a barrier after its last read of the shared weights"
    question = "The first stage reads the weights from LDS without a barrier before the next one."
    fixed = thread(1, question, "Fixed in abc1234.", commits={"abc1234def": message})
    asked = thread(2, question, "Done.")
    text, table = week(tmp_path, [fixed, asked])
    ids = [entry["id"] for entry in table]
    # the digest shows the commit such an answer stands on, and that alone
    assert (
        f"The commit it names, `abc1234def`:\n\n> {message}" in text
        and text.count("The commit it names") == 1
    )

    def wrong(n, **line):
        evidence(tmp_path, {"id": ids[n], "status": "fixed", **line})
        lines = [
            (ids[n], "changed", "gemm/small_m.md", "a barrier"),
            (ids[1 - n], "deferred", "-", "which commit it is"),
        ]
        return decide(tmp_path, lines)[1]

    whole = {"quote": "Fixed in abc1234", "context": "ends with a barrier after its last read"}
    assert (
        wrong(0, **whole) == []
        and wrong(1, quote="Done.", context="reads the weights from LDS without") == []
    )
    assert "quote all of it, 'Fixed in abc1234.'" in wrong(0, **{**whole, "quote": "Fixed in"})[0]
    assert "quote all of it" in wrong(0, **{**whole, "quote": "| |"})[0]
    # the question is not what says how it was fixed, when there is a commit that does
    for context in (
        "",
        "| | | | | |",
        "reads the weights from LDS without a barrier",
        "ends with a fence after its last read",
    ):
        assert "is shown by what it stands on" in wrong(0, **{**whole, "context": context})[0]
    # one of a small window may be deferred, and no more than that
    late = [
        (ident, "deferred", "-", f"the commit of thread {n} is not on main") for n, ident in enumerate(ids)
    ]
    evidence(tmp_path)
    assert decide(tmp_path, late)[1] == ["2 of the 2 candidates are deferred: at most 20%"]


def test_the_commits_an_answer_names_come_with_it(github):
    github["pulls"] = [merged(7, "perf: a kernel", "a", path=KERNEL)]
    root = {"id": 1, "body": "A race.", "path": KERNEL, "html_url": "u", "user": {"login": "r"}}
    reply = {
        "id": 2,
        "in_reply_to_id": 1,
        "body": "Fixed in abc1234.",
        "user": {"login": "a"},
        "created_at": "1",
    }
    github["comments"][7] = [root, reply]
    commits = {
        "abc1234" + "0" * 33: "fix: a barrier after the last read",
        "fff1234" + "0" * 33: "perf: a tile",
    }
    github["commits"][7] = [{"sha": sha, "commit": {"message": message}} for sha, message in commits.items()]
    rows, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None, under=UNDER)
    (found,) = [row for row in rows if row["kind"] == "review-thread"]
    assert (
        found["commits"] == {"abc1234000": "fix: a barrier after the last read"}
        and found["title"] == "perf: a kernel"
    )


@pytest.fixture
def book(tmp_path):
    """A repository whose book has two pages, and a function that commits a page's new text."""
    root = tmp_path / "repo/book"
    (root / "gemm").mkdir(parents=True)
    git = git_repo(tmp_path / "repo")
    filler = "A tile of sixteen rows takes one wave and reads its operand once from memory.\n"
    (root / "gemm/tile.md").write_text(
        f"# Tiles\n\n{filler}\nAn old rule says to drain every load\nbefore the barrier of a stage.\n"
    )
    (root / "gemm/other.md").write_text(f"# Other\n\n{filler}")
    git("add", "-A")
    git("commit", "-qm", "book")
    base = git("rev-parse", "HEAD").strip()

    def change(page, text):
        (root / page).write_text(text((root / page).read_text()))
        git("commit", "-qam", "change")

    return root, base, change


LESSON = "Shared memory one stage reads and the next refills needs a barrier after the last read."


def test_a_lesson_is_counted_when_the_change_wrote_it(tmp_path, book):
    root, base, change = book
    row = {"id": "a", "decision": "changed", "page": "gemm/tile.md", "written": LESSON}

    def held(**more):
        report, wrong = book_weekly.written([{**row, **more}], root, base)
        assert ("1 written, 0 not written" in report[0]) == (wrong == [])
        return wrong[0].split(": ", 1)[1] if wrong else ""

    # nothing of the page changed, and then only what has nothing to do with it
    change("gemm/other.md", lambda text: text + LESSON + "\n")
    assert held() == "the change leaves gemm/tile.md as it was"
    change("gemm/tile.md", lambda text: text.replace("sixteen rows", "thirty two rows"))
    assert held().startswith("gemm/tile.md does not say")
    assert held(page="gemm/none.md") == "gemm/none.md is no page of the book"
    assert held(page="../book/gemm/tile.md").endswith("is no page of the book")
    assert held(written="").startswith("it names no words it wrote")
    assert held(written="| | | | | | |").startswith("it names no words it wrote")
    # a sentence the page had, wrapped anew and with its neighbour cut, is not one the change wrote
    old = "An old rule says to drain every load before the barrier of a stage."
    change(
        "gemm/tile.md",
        lambda text: text.replace("load\nbefore", "load before").replace(
            "reads its operand once from memory.\n", ""
        ),
    )
    assert held(written=old).startswith("gemm/tile.md said it before")
    # nor is a run that only the cut brought together
    assert "the change added 0 of these 10 words" in held(
        written="takes one wave and An old rule says to drain"
    )
    # written, on lines of its own width
    change(
        "gemm/tile.md",
        lambda text: (
            text
            + "\n- **Shared memory** one stage reads and the next\n  refills needs a barrier after the last read.\n"
        ),
    )
    assert held() == ""
    # and a sentence changed in part, by half of its words or more
    change(
        "gemm/tile.md",
        lambda text: text.replace(
            "before the barrier of a stage", "and then wait for the last read of the slot"
        ),
    )
    assert held(written="drain every load and then wait for the last read") == ""


def test_what_is_taken_back_is_told_from_what_is_written(tmp_path, book):
    root, base, change = book
    change("gemm/tile.md", lambda text: text + LESSON + "\n")
    rows = [
        {"id": "kept", "decision": "changed", "page": "gemm/tile.md", "written": LESSON},
        {
            "id": "gone",
            "decision": "changed",
            "page": "gemm/tile.md",
            "written": "The split is faster from m 64 on by a tenth.",
        },
        {
            "id": "anew",
            "decision": "qualified",
            "page": "gemm/other.md",
            "written": "The fold ties at every size that was timed here.",
        },
    ]
    change("gemm/other.md", lambda text: text + "The fold is slower at every size that was timed here.\n")
    results = tmp_path / "results"
    results.mkdir()
    claims = [
        {"id": "c1", "candidates": ["gone"]},
        {"id": "c2", "candidates": ["anew"]},
        {"id": "c3", "candidates": ["kept"]},
    ]
    (results / "manifest.json").write_text(json.dumps({"claims": claims}))

    def held(gone="NOT_RUN", rewritten=None):
        statuses = {"c1": {"status": gone}, "c2": {"status": "FAIL"}, "c3": {"status": "PASS"}}
        (results / "results.json").write_text(json.dumps({"claims": statuses}))
        return book_weekly.written(rows, root, base, results, rewritten)

    report, wrong = held()
    counts = "1 written, 0 rewritten, 2 taken back, 0 not written; 1 texts on 1 pages"
    assert wrong == [] and report[0] == f"learned: 3 candidates decided to change the book: {counts}"
    assert "- gone changed gemm/tile.md: taken back (c1 NOT_RUN)" in report
    report, wrong = held(rewritten={"anew": "The fold is slower at every size that was timed here."})
    assert (
        wrong == [] and "1 written, 1 rewritten, 1 taken back, 0 not written; 2 texts on 2 pages" in report[0]
    )
    # a lesson whose claim passed, or that no claim names, is not the update's to drop
    report, wrong = held(gone="PASS")
    assert (
        "1 taken back, 1 not written" in report[0]
        and "no claim that names it failed, so it stays" in wrong[0]
    )
    filler = "A tile of sixteen rows takes one wave of its workgroup's storage."
    change("gemm/other.md", lambda text: text + filler + "\n")
    assert "is not that lesson" in held(rewritten={"anew": filler})[1][0]
    assert held(rewritten={"anew": "The fold wins at every size that was timed here."})[1][0].startswith(
        "anew (qualified"
    )


def test_what_a_candidate_wrote_is_about_it_and_not_about_another(tmp_path, book):
    root, *_ = book
    other = (
        "The epilogue's exponent rounds a tie away from zero.",
        "Fixed in abc1234: the cast to fp8 now rounds half to even.",
    )
    ids = [entry["id"] for entry in week(tmp_path, [thread(1, *REUSED), thread(2, *other)])[1]]

    def wrong(first, second):
        quote = {"status": "fixed", "quote": "ends with a barrier after its last read"}
        rounds = {"status": "fixed", "quote": "the cast to fp8 now rounds half to even"}
        evidence(
            tmp_path, {"id": ids[0], **quote, "written": first}, {"id": ids[1], **rounds, "written": second}
        )
        lines = "".join(f"{ident}\tchanged\tgemm/tile.md\ta lesson\n" for ident in ids)
        (tmp_path / "decisions.tsv").write_text(lines)
        return book_weekly.check_decisions(tmp_path, book=root)[1]

    rounding = "A cast to fp8 rounds a tie to even, not away from zero."
    assert (
        wrong("The next stage fills storage again only behind a barrier after the last read.", rounding) == []
    )
    crossed = wrong(rounding, rounding)
    assert len(crossed) == 1 and crossed[0].startswith(f"{ids[0]} is changed: what it wrote is not about it")


def test_a_claim_names_what_it_was_written_for(tmp_path):
    rows = [row(1, "fix-commit", "fix: a"), row(2, "fix-commit", "fix: b")]
    taken, left = (entry["id"] for entry in week(tmp_path, rows)[1])
    lines = [
        (taken, "changed", "gemm/small_m.md", "x"),
        (left, "not-kernel-knowledge", "-", "a change to CI alone"),
    ]
    manifest = tmp_path / "manifest.json"

    def wrong(page="gemm/small_m.md", **named):
        manifest.write_text(json.dumps({"claims": [{**claim("c1", page, "k/a"), **named}]}))
        return decide(tmp_path, lines, manifest)[1]

    assert wrong(candidates=[taken]) == []
    for none in ([], None, "x", [3]):
        assert "names none of todo.tsv or drift.tsv" in wrong(candidates=none)[0]
    assert "a claim is for what changes the book" in wrong(candidates=[taken, left])[0]
    assert "a claim is for what changes the book" in wrong(candidates=["nobody"])[0]
    assert "which the claim is not about" in wrong(page="gemm/correctness.md", candidates=[taken])[0]


def unmeasured(folder, results, claims, scripts, run):
    """An earlier window's run as its artifacts leave it: the claims, none measured, and their scripts."""
    for path in (folder / "verify", results):
        path.mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        (folder / "verify" / name).write_text(text)
    failed = {"status": "NOT_RUN", "cause": "infrastructure", "reason": "no GPU"}
    (results / "manifest.json").write_text(json.dumps({"claims": claims}))
    (results / "results.json").write_text(
        json.dumps({"run_url": f"https://x/runs/{run}", "claims": {claim["id"]: failed for claim in claims}})
    )


def scripted(ident, text, file, candidates=()):
    test = {"kind": "script", "file": file}
    return {"id": ident, "page": "gemm/small_m.md", "new": text, "test": test, "candidates": list(candidates)}


def test_two_claims_that_open_alike_stay_two_and_age_apart(tmp_path):
    alike = "The kernel gains from a pipeline over a group of interleaved tiles of one device. " * 6
    folder = tmp_path / "week0"
    claims = [scripted(f"c{n}", f"{alike}At m {n}.", f"c{n}.py") for n in (1, 2)]
    unmeasured(folder, tmp_path / "r0", claims, {f"c{n}.py": f"print({n})\n" for n in (1, 2)}, 0)
    assert (
        book_weekly.main(
            ["carry", str(folder), "--results", str(tmp_path / "r0"), "--out", str(tmp_path / "week1")]
        )
        == 0
    )
    _, table = week(tmp_path / "week1", [])
    assert len({entry["id"] for entry in table}) == 2
    # the first is written again and the second is not; a new one on the same page starts at one
    claims = [scripted("c9", f"{alike}At m 1.", "other.py"), scripted("c1", f"{alike}At m 3.", "c1.py")]
    unmeasured(
        tmp_path / "week1", tmp_path / "r1", claims, {"other.py": "print(1)\n\n", "c1.py": "print(3)\n"}, 1
    )
    rows = book_weekly.carry(tmp_path / "week1", tmp_path / "r1")
    assert [row["carried"] for row in rows] == [2, 1]


@pytest.mark.parametrize("named", [True, False])
def test_a_claim_written_again_ages_whatever_its_file_or_its_words_are_called(tmp_path, named):
    earlier, about = tmp_path / "week0", set()
    unmeasured(earlier, tmp_path / "r0", [scripted("c1", "x", "a.py")], {"a.py": "print(1)\n"}, 0)
    for n in range(1, book_weekly.CARRIES + 2):
        folder = tmp_path / f"week{n}"
        results = tmp_path / f"r{n - 1}"
        assert book_weekly.main(["carry", str(earlier), "--results", str(results), "--out", str(folder)]) == 0
        ((carried),) = map(json.loads, (folder / "carried.jsonl").read_text().splitlines())
        about.add(carried["about"])
        assert carried["carried"] == n and bool(carried["skip"]) == (n > book_weekly.CARRIES)
        # another file name every window, and, where the claim says what it comes from, another script and other words
        script = f"print(1)\nprint({n})\n" if named else "print(1)\n"
        again = scripted(f"c{n + 1}", f"words of window {n}", f"w{n}.py", [carried["id"]] if named else [])
        unmeasured(folder, tmp_path / f"r{n}", [again], {f"w{n}.py": script}, n)
        earlier = folder
    assert len(about) == 1  # one claim in every window, by what does not change
    assert week(folder, [])[1] == []  # past the last window it is listed, not decided


def test_a_claim_taken_up_again_has_one_of_its_own(tmp_path):
    unmeasured(tmp_path / "week0", tmp_path / "r0", [scripted("c1", "x", "a.py")], {"a.py": "print(1)\n"}, 0)
    folder = tmp_path / "week1"
    book_weekly.main(
        ["carry", str(tmp_path / "week0"), "--results", str(tmp_path / "r0"), "--out", str(folder)]
    )
    (ident,) = (entry["id"] for entry in week(folder, [])[1])
    manifest = tmp_path / "manifest.json"
    line = [(ident, "changed", "gemm/small_m.md", "written again")]
    manifest.write_text('{"claims": []}')
    assert "changes the book only with a claim that names it" in decide(folder, line, manifest)[1][0]
    manifest.write_text(json.dumps({"claims": [scripted("c1", "x", "b.py", [ident])]}))
    assert decide(folder, line, manifest)[1] == []


def test_a_statement_the_book_made_is_not_new_wherever_it_is_put(book):
    root, base, change = book
    old = "An old rule says to drain every load before the barrier of a stage."

    def held(page, decision="changed", **more):
        row = {"id": "a", "decision": decision, "page": page, "written": old, **more}
        return book_weekly.written([row], root, base)[1]

    # once more on its own page, where every one of its words is one the change added, and on another
    change("gemm/tile.md", lambda text: text + "\n" + old + "\n")
    change("gemm/other.md", lambda text: text + "\n" + old + "\n")
    assert "gemm/tile.md said it before" in held("gemm/tile.md")[0]
    assert "gemm/tile.md said it before" in held("gemm/other.md")[0]
    # a copy that was wrong is brought in line with the page that was right: a correction there, not on its own page
    assert held("gemm/other.md", "corrected") == []
    assert "said it before" in held("gemm/tile.md", "corrected")[0]


def test_a_correction_is_held_against_what_it_replaced(book):
    root, base, change = book
    was = "A tile of sixteen rows takes one wave and reads its operand once from memory."
    now = was.replace("sixteen", "eight")
    change("gemm/tile.md", lambda text: text.replace(was, now))

    def held(decision, written=now, old=was, **more):
        row = {
            "id": "a",
            "decision": decision,
            "page": "gemm/tile.md",
            "written": written,
            "old": old,
            **more,
        }
        return book_weekly.written([row], root, base)[1]

    assert held("corrected") == held("qualified") == held("corrected", old=None) == []
    # one word is a correction and no new statement, and it corrects what stood there, not something else
    assert "a changed one is corrected or qualified" in held("changed")[0]
    assert (
        "nor its correction in place"
        in held("corrected", old="The fold of a split reads each partial of every tile")[0]
    )
    # an old sentence beside the correction is still an old sentence
    assert "said it before" in held("corrected", written="An old rule says to drain every load")[0]
    # words the change took out alone, and words a cut brought together
    change(
        "gemm/tile.md", lambda text: text.replace("says to drain every load\nbefore", "says to drain\nbefore")
    )
    assert held("qualified", written="An old rule says to drain before the barrier", old=None) == []
    change(
        "gemm/tile.md",
        lambda text: text.replace(
            " takes one wave and reads its operand once from memory.\n\nAn old rule", ""
        ),
    )
    assert held("corrected", written="A tile of eight rows says to drain", old=None) != []


def test_a_retraction_is_counted_by_what_is_gone(tmp_path, book):
    root, base, change = book
    old = "An old rule says to drain every load before the barrier of a stage."
    (ident,) = (
        entry["id"] for entry in week(tmp_path, [row(1, "fix-commit", f"fix: {old} It never held.")])[1]
    )
    shown = {"status": "refuted", "quote": "before the barrier of a stage. It never held."}
    evidence(tmp_path, {"id": ident, **shown, "removed": "says to drain every load before the barrier"})
    (tmp_path / "decisions.tsv").write_text(f"{ident}\tcorrected\tgemm/tile.md\tthe rule never held\n")

    def decided(table):
        (tmp_path / "corrections.tsv").write_text(table)
        return book_weekly.check_decisions(tmp_path, book=root)[1], book_weekly.taken_rows(tmp_path, root)

    wrong, _ = decided(f"gemm/other.md\tretract\t{old}\t\n")
    assert wrong == [f"{ident} is corrected: no line of corrections.tsv on gemm/tile.md has those words"]
    wrong, rows = decided(f"gemm/tile.md\tretract\t{old}\t\n")
    assert wrong == [] and rows[0]["old"] == old
    assert "still says what it retracts" in book_weekly.written(rows, root, base)[1][0]
    change(
        "gemm/tile.md",
        lambda text: text.replace(
            "An old rule says to drain every load\nbefore the barrier of a stage.\n", ""
        ),
    )
    report, wrong = book_weekly.written(rows, root, base)
    assert wrong == [] and "1 written, 0 not written" in report[0]


def test_a_place_among_candidates_that_all_hold_nothing_is_no_nearness(tmp_path):
    rows = {
        str(n): {"text": f"Kernel {n} needs a barrier to protect its reads of shared memory."}
        for n in range(30)
    }
    rows["7"]["text"] += " The epilogue rounds subnormal results, a case division meets."

    def far(ident, text):
        near = book_weekly.nearness({ident: text}, rows, tmp_path)[ident]
        return near, book_weekly.far_from({"near": near, "of": len(rows), "written": text})

    unrelated = "Round subnormal operands towards positive infinity before division."
    (share, place), problem = far("0", unrelated)
    assert (share, place) == (0, 30) and "is not about it" in problem  # all of them hold as much: nothing
    # nor does the first place among few words in common, while a larger share and that place do
    assert far(
        "7", "Division by zero towards positive infinity needs another flag of the mode register entirely."
    )[1]
    assert far("7", unrelated)[1] == ""


def test_claims_that_share_a_test_age_by_what_they_name(tmp_path):
    bench = "print('BOOK_VERIFY latency 12, bandwidth 400')\n"

    def measured(ident, value, candidates=()):
        expect = [{"value": value, "op": "==", "bound": 1}]
        return {**scripted(ident, f"the {value}", "bench.py", candidates), "expect": expect}

    def ages(claims):
        unmeasured(tmp_path, tmp_path / "r", claims, {"bench.py": bench}, 1)
        return [row["carried"] for row in book_weekly.carry(tmp_path, tmp_path / "r")]

    before = [("young", "latency", 1), ("old", "bandwidth", 3)]
    taken_up = [
        {"id": i, "about": i, "carried": n, "test": book_weekly.same_test(measured("c", value), bench)}
        for i, value, n in before
    ]
    (tmp_path / "carried.jsonl").write_text("".join(json.dumps(line) + "\n" for line in taken_up))
    named = [measured("c1", "latency", ["young"]), measured("c2", "bandwidth", ["old"])]
    assert ages(named) == [2, 4]
    # by its test when it names none: that of the value it expects, and none that another claim names
    assert ages([measured("c1", "latency"), measured("c2", "bandwidth")]) == [2, 4]
    assert ages([measured("c1", "bandwidth"), named[1]]) == [1, 4]
    # one that names a candidate of this window is new, whatever script it shares
    assert ages([measured("c1", "bandwidth", ["this week's"])]) == [1]


def test_what_no_gpu_check_reported_on_is_carried_from_the_run_that_wrote_it(tmp_path):
    folder, results = tmp_path / "first", tmp_path / "none"
    unmeasured(folder, tmp_path / "r", [scripted("c1", "x", "a.py")], {"a.py": "print(1)\n"}, 0)
    (folder / "verify/manifest.json").write_text((tmp_path / "r/manifest.json").read_text())
    for missing in (results, folder):  # no folder, and one with no results in it
        (carried,) = book_weekly.carry(folder, missing)
        assert (
            carried["open"] == "infrastructure: no GPU check of it left results" and carried["carried"] == 1
        )
        assert json.loads(carried["text"])["script"] == "print(1)\n"
    # with its results, what a GPU measured is not
    measured = {"claims": {"c1": {"status": "PASS", "cause": None}}}
    (tmp_path / "r/results.json").write_text(json.dumps(measured))
    assert book_weekly.carry(folder, tmp_path / "r") == []


def test_a_lessons_claim_is_carried_whole_from_beside_a_refresh(tmp_path):
    folder, results = tmp_path / "first", tmp_path / "r"
    week(folder, [], [drifted("a")])
    (folder / "decisions.tsv").write_text("drift:a\trefreshed\tk/a\tclaims below\n")
    lesson = {**claim("c2", "cases/a.md", "k/a", (), ["abc"]), "tolerance": 0.08}
    claims = [claim("c1", "cases/a.md", "k/a", (), ["drift:a"]), lesson, claim("c3", "cases/a.md", "k/a")]
    unmeasured(folder, results, claims, {}, 1)
    # `drift` finds the page's old numbers again, and neither the lesson nor the bounds it is judged by
    (carried,) = book_weekly.carry(folder, results)
    assert json.loads(carried["text"])["tolerance"] == 0.08
    both = {**lesson, "candidates": ["drift:a", "abc"]}
    unmeasured(folder, results, [both], {}, 2)
    assert len(book_weekly.carry(folder, results)) == 1


def test_only_a_page_of_the_book_says_what_the_book_says(tmp_path):
    git = git_repo(tmp_path)
    book = tmp_path / "book"
    (book / "gemm").mkdir(parents=True)
    said = "a rule of six words or more"
    for path in (tmp_path / "README.md", book / "CONTRIBUTING.md", book / "gemm/a.py", book / "gemm/tile.md"):
        path.write_text(said + "\n")
    git("add", "-A")
    git("commit", "-qm", "book")
    for base in ("HEAD", None):
        assert book_weekly.check_coverage(f'"{said}"', "gemm/tile.md", book, base) == ""
        for other in (
            "../README.md",
            str(tmp_path / "README.md"),
            "gemm/../../README.md",
            "CONTRIBUTING.md",
            "gemm/a.py",
        ):
            assert "is no page of the book" in book_weekly.check_coverage(f'"{said}"', other, book, base), (
                other
            )
    assert not book_weekly.is_page(book, str(book / "gemm/tile.md"))


@pytest.mark.parametrize(
    ("reply", "look"),
    [
        ("Not run yet.\n\nDone.", "fixed"),
        ("Kept for now.\n\n**Fixed**: the wait is bounded.", "fixed"),
        ("The kernel now waits, in `b40d888fc`.", "fixed"),
        ("I took it up in feedback to the owner; the kernel is as it was.", "answered"),
        ("It is defaced by effaced decade facade.", "answered"),
        ("Not changed: what is done here is right.", "answered"),
    ],
)
def test_a_fix_is_told_by_a_reply_that_opens_with_it_or_a_commit(reply, look):
    assert book_weekly.second_look(thread(1, "A race.", reply)) == look


def test_the_digest_holds_the_last_reply_however_long_the_first(tmp_path):
    first = "Not changed, and here is why. " * 120
    text, _ = week(
        tmp_path, [thread(1, "A question of a reviewer. " * 200, f"{first}\n\nFixed after all in 0aca6bf45.")]
    )
    assert "Fixed after all in 0aca6bf45." in text and " …" in text  # the question is cut, the answer is not


def test_a_lesson_may_come_from_the_commit_a_short_answer_names(tmp_path, book):
    root, *_ = book
    message = "fix: the stage ends with a barrier after its last read of the shared weights"
    rows = [
        thread(1, "A race.", "Fixed in abc1234.", commits={"abc1234def": message}),
        thread(
            2,
            "The epilogue's exponent rounds a tie away from zero.",
            "It rounds half to even, as the cast does.",
        ),
    ]
    first, second = (entry["id"] for entry in week(tmp_path, rows)[1])
    shown = {
        "id": first,
        "status": "fixed",
        "quote": "Fixed in abc1234.",
        "context": "a barrier after its last read",
    }
    kept = {"id": second, "status": "refuted", "quote": "It rounds half to even, as the cast does"}

    def wrong(written):
        evidence(tmp_path, {**shown, "written": written}, {**kept, **ABSTRACT})
        lines = f"{first}\tchanged\tgemm/tile.md\ta barrier\n{second}\tno-general-lesson\t-\tone cast's own rounding rule\n"
        (tmp_path / "decisions.tsv").write_text(lines)
        return book_weekly.check_decisions(tmp_path, book=root)[1]

    assert wrong("A stage ends with a barrier after its last read of shared weights.") == []
    assert "is not about it" in wrong("The epilogue rounds an exponent's tie to even, not away from zero.")[0]


def test_interrupted_gpu_snapshot_carries_only_unfinished_lessons(tmp_path):
    opening, results = tmp_path / "opening", tmp_path / "results"
    opening.mkdir()
    results.mkdir()
    (opening / "decisions.tsv").write_text("")
    claims = [claim(cid, f"gemm/{cid}.md", f"k/{cid}") for cid in ("c1", "c2", "c3", "c4")]
    (results / "manifest.json").write_text(json.dumps({"claims": claims}))
    progress = {
        "c1": {"status": "PASS", "cause": None},
        "c2": {"status": "NOT_RUN", "cause": "incomplete", "reason": "partial report: 1 of 2 runs recorded"},
        "c3": {"status": "NOT_RUN", "cause": "undecided"},
        "c4": {"status": "NOT_RUN", "cause": "incomplete", "reason": "partial report: 0 of 2 runs recorded"},
    }
    (results / "results.json").write_text(json.dumps({"complete": False, "claims": progress}))
    pending = book_weekly.unmeasured_claims(opening, results)
    assert [json.loads(row["text"])["page"] for row in pending] == ["gemm/c2.md", "gemm/c4.md"]
    assert all(row["open"].startswith("incomplete:") for row in pending)
