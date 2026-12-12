from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

BOOK = Path(__file__).resolve().parents[2] / "skills/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_weekly  # noqa: E402

REPO = "o/r"


def merged(number, title, author, body=""):
    return {
        "number": number,
        "title": title,
        "author": {"login": author, "is_bot": author.startswith("app/")},
        "mergedAt": "2027-01-12T02:00:00Z",
        "body": body,
        "files": [{"path": "aklr/x.py"}],
    }


@pytest.fixture
def github(monkeypatch):
    seen = {"list": None, "pulls": [], "comments": {}, "commits": {}}

    def gh_json(*args, cwd=None):
        assert args[:2] == ("pr", "list")
        seen["list"] = args
        return seen["pulls"]

    def gh_paged(path):
        number = int(path.split("/pulls/")[1].split("/")[0])
        kind = path.rsplit("/", 1)[1]
        return seen[kind].get(number, [])

    monkeypatch.setattr(book_weekly, "gh_json", gh_json)
    monkeypatch.setattr(book_weekly, "gh_paged", gh_paged)
    monkeypatch.setattr(book_weekly, "follow_ups", lambda *args: [])
    return seen


def test_a_window_reads_the_pull_requests_merged_into_main_alone(github):
    book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    args = github["list"]
    assert args[args.index("--base") + 1] == "main" and args[args.index("--state") + 1] == "merged"
    assert args[args.index("--search") + 1] == "merged:>=2027-01-10 merged:<=2027-01-16"
    assert args[args.index("--limit") + 1] == str(book_weekly.PR_LIMIT)


def test_a_window_gh_may_have_listed_in_part_is_refused(github, tmp_path, capsys):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in range(book_weekly.PR_LIMIT)]
    with pytest.raises(book_weekly.WindowTooFull):
        book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert book_weekly.main(["prs", "--since", "2027-01-10", "--repo", REPO, "--out", str(tmp_path)]) == 1
    assert "read a shorter window" in capsys.readouterr().err
    assert not (tmp_path / "prs.jsonl").exists()


def test_only_the_measurement_bots_pull_requests_are_read_by_title_alone(github):
    body = "## Tradeoffs\n\nThe fold waits on other workgroups.\n"
    github["pulls"] += [
        {
            **merged(7, "perf: measurements on MI355X (run 1) [skip ci]", "app/aklr-perf", body),
            "mergeCommit": {"oid": "0123456789abcdef"},
        },
        merged(8, "feat(gemm): a kernel from a shepherd campaign", "app/aklr-shepherd", body),
    ]
    github["comments"][8] = [
        {
            "id": 1,
            "body": "This wait has no bound.",
            "user": {"login": "rev"},
            "path": "k.py",
            "html_url": "u1",
            "created_at": "2027-01-11T01:00:00Z",
        },
        {
            "id": 2,
            "in_reply_to_id": 1,
            "body": "Fixed in abc: bounded.",
            "user": {"login": "app/aklr-shepherd"},
            "created_at": "2027-01-11T02:00:00Z",
        },
    ]
    rows, read = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    kinds = {(row["pr"], row["kind"]) for row in rows}
    assert kinds == {(7, "measurement"), (8, "description"), (8, "review-thread")}
    measured = next(row for row in rows if row["kind"] == "measurement")
    assert measured["files"] == ["aklr/x.py"] and measured["commit"] == "0123456789"
    assert [entry["pr"] for entry in read] == [7, 8]
    assert json.dumps(rows)


def test_a_pull_request_past_ghs_first_files_is_read_from_its_commit_on_main(tmp_path):
    run = lambda *args: subprocess.run(
        ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
    )
    run("init", "-q")
    for i in range(book_weekly.GH_FILES + 5):
        (tmp_path / f"m{i}.json").write_text("{}")
    run("add", ".")
    run("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-m", "perf: measurements")
    oid = run("rev-parse", "HEAD").stdout.strip()
    listed = [{"path": f"m{i}.json"} for i in range(book_weekly.GH_FILES)]
    pr = {"files": listed, "mergeCommit": {"oid": oid}}
    assert len(book_weekly.pr_files(tmp_path, pr)) == book_weekly.GH_FILES + 5
    assert book_weekly.pr_files(tmp_path, {"files": listed[:3], "mergeCommit": {"oid": oid}}) == [
        "m0.json",
        "m1.json",
        "m2.json",
    ]
    # a commit the clone does not have: gh's list
    assert len(book_weekly.pr_files(tmp_path, {"files": listed, "mergeCommit": {"oid": "0" * 40}})) == 100


def test_a_later_fix_of_several_pull_requests_files_is_one_candidate(github, monkeypatch):
    github["pulls"] += [merged(n, f"feat: {n}", "ann") for n in (3, 4, 5)]
    fix = ("1745bb91d1", "fix(gemm): the waits of three kernels are bounded")
    monkeypatch.setattr(
        book_weekly, "follow_ups", lambda repo_dir, at, files, number: [fix] if number > 3 else []
    )
    rows, _ = book_weekly.collect_prs("2027-01-10", "2027-01-16", REPO, Path("."), None)
    assert [(row["kind"], row["follows"]) for row in rows] == [("follow-up", [4, 5])]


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
