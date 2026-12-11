import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/book_week.py"
SUNDAY = date(2027, 1, 17)


@pytest.fixture
def book_week(monkeypatch):
    spec = importlib.util.spec_from_file_location("book_week", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pulls = []

    def gh(*command):
        assert command[:4] == ("pr", "list", "--label", "book-weekly") and "--state" in command
        return json.dumps(pulls)

    monkeypatch.setattr(module, "run_gh", gh)
    module.pulls = pulls
    return module


def pull(number, state, until, merged=None):
    return {"number": number, "state": state, "headRefName": f"book-weekly/{until}", "mergedAt": merged}


def test_the_first_window_is_the_seven_days_before_today(book_week):
    assert book_week.phase(SUNDAY) == {
        "phase": "open",
        "since": "2027-01-10",
        "until": "2027-01-17",
        "branch": "book-weekly/2027-01-17",
        "pr": None,
        "reason": "pull requests merged 2027-01-10 to 2027-01-17; the window starts seven days back",
    }


def test_a_window_starts_the_day_after_the_newest_merged_windows_last_day(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2027-01-03", "2027-01-05T02:00:00Z"),
        pull(5, "MERGED", "2027-01-10", "2027-01-14T02:00:00Z"),
    ]
    decided = book_week.phase(SUNDAY)
    assert (decided["phase"], decided["since"], decided["until"]) == ("open", "2027-01-11", "2027-01-17")


def test_a_window_whose_pull_request_was_closed_unmerged_is_read_again(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2027-01-03", "2027-01-05T02:00:00Z"),
        pull(5, "CLOSED", "2027-01-10"),
    ]
    assert book_week.phase(SUNDAY)["since"] == "2027-01-04"


def test_nothing_is_done_while_a_book_pull_request_is_open(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2027-01-03", "2027-01-05T02:00:00Z"),
        pull(5, "OPEN", "2027-01-10"),
    ]
    decided = book_week.phase(SUNDAY)
    assert (decided["phase"], decided["pr"], decided["branch"]) == ("off", 5, None)
    assert decided["reason"] == "#5 (book-weekly/2027-01-10) is open: its review first"


def test_a_window_given_by_hand_is_taken_as_it_is(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-10", "2027-01-14T02:00:00Z"))
    assert book_week.phase(SUNDAY, since=date(2027, 1, 1))["since"] == "2027-01-01"


def test_a_window_that_would_start_after_today_does_nothing(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-17", "2027-01-17T13:30:00Z"))
    decided = book_week.phase(SUNDAY)
    assert decided["phase"] == "off" and "after today 2027-01-17" in decided["reason"]


def test_a_branch_of_another_name_is_no_book_pull_request(book_week):
    book_week.pulls.append(
        {"number": 9, "state": "OPEN", "headRefName": "book-weekly/draft", "mergedAt": None}
    )
    assert book_week.phase(SUNDAY)["phase"] == "open"


def test_the_command_prints_the_phase_and_fails_when_gh_does(book_week, monkeypatch, capsys):
    assert book_week.main(["phase", "--today", "2027-01-17"]) == 0
    assert json.loads(capsys.readouterr().out)["branch"] == "book-weekly/2027-01-17"

    def refused(*command):
        raise book_week.subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 403")

    monkeypatch.setattr(book_week, "run_gh", refused)
    assert book_week.main(["phase"]) == 1
    assert capsys.readouterr().err == "book_week.py phase: HTTP 403\n"
