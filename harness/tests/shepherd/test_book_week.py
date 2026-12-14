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
    pulls, finished, asked = [], [], []

    def gh(*command):
        asked.append(command[:2])
        if command[:2] == ("pr", "list"):
            assert command[2:4] == ("--label", "book-weekly") and "--state" in command
            return json.dumps(pulls)
        if command[:2] == ("api", "--paginate"):
            assert (
                command[2]
                == f"repos/{{owner}}/{{repo}}/actions/artifacts?name={module.FINISHED}&per_page=100"
            )
            assert command[3:] == ("--jq", ".artifacts[]")
            return "".join(
                json.dumps(
                    {
                        "name": module.FINISHED,
                        "expired": run.get("expired", False),
                        "workflow_run": {"id": run["run"], "head_branch": run.get("branch", "main")},
                    }
                )
                + "\n"
                for run in finished
            )
        if command[:2] == ("run", "view"):
            (run,) = [run for run in finished if str(run["run"]) == command[2]]
            assert command[3:] == ("--json", "conclusion", "--jq", ".conclusion")
            return run.get("conclusion", "success") + "\n"
        if command[:2] == ("run", "download"):
            (run,) = [run for run in finished if str(run["run"]) == command[2]]
            assert command[3:5] == ("-n", module.FINISHED)
            folder = Path(command[command.index("-D") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "window.json").write_text(json.dumps({"since": run["since"], "until": run["until"]}))
            return ""
        raise AssertionError(command)

    monkeypatch.setattr(module, "run_gh", gh)
    module.pulls, module.finished, module.asked = pulls, finished, asked
    return module


def pull(number, state, since, until, merged=None):
    return {
        "number": number,
        "state": state,
        "headRefName": f"book-weekly/{since}_{until}",
        "mergedAt": merged,
    }


def test_the_first_window_is_the_seven_days_before_today(book_week):
    assert book_week.phase(SUNDAY) == {
        "phase": "open",
        "since": "2027-01-10",
        "until": "2027-01-16",
        "branch": "book-weekly/2027-01-10_2027-01-16",
        "pr": None,
        "round": 1,
        "final": False,
        "reason": "pull requests merged 2027-01-10 to 2027-01-16 (UTC); the window starts seven days back",
    }


def test_a_window_ends_on_the_last_day_that_is_over_so_the_run_day_is_read_next_week(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-10", "2027-01-16", "2027-01-18T02:00:00Z"))
    decided = book_week.phase(date(2027, 1, 24))
    assert (decided["since"], decided["until"]) == ("2027-01-17", "2027-01-23")


def test_a_window_starts_the_day_after_the_newest_merged_window_ends(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2026-12-27", "2027-01-02", "2027-01-05T02:00:00Z"),
        pull(5, "MERGED", "2027-01-03", "2027-01-09", "2027-01-14T02:00:00Z"),
    ]
    decided = book_week.phase(SUNDAY)
    assert (decided["phase"], decided["since"], decided["until"]) == ("open", "2027-01-10", "2027-01-16")


def test_a_window_whose_pull_request_was_closed_unmerged_is_read_again(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2026-12-27", "2027-01-02", "2027-01-05T02:00:00Z"),
        pull(5, "CLOSED", "2027-01-03", "2027-01-09"),
    ]
    assert book_week.phase(SUNDAY)["since"] == "2027-01-03"


def test_a_rejected_first_window_is_read_again_whole_before_any_is_merged(book_week):
    book_week.pulls.append(pull(5, "CLOSED", "2027-01-03", "2027-01-09"))
    decided = book_week.phase(SUNDAY)
    # read again from its start, a week at a time
    assert (decided["since"], decided["until"]) == ("2027-01-03", "2027-01-09")
    assert "where the earliest unmerged window started" in decided["reason"]


def test_a_window_after_weeks_of_closed_pull_requests_is_read_a_week_at_a_time(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2026-11-24", "2026-11-30", "2026-12-02T02:00:00Z"),
        pull(5, "CLOSED", "2026-12-01", "2026-12-21"),
    ]
    decided = book_week.phase(SUNDAY)
    assert (decided["since"], decided["until"]) == ("2026-12-01", "2026-12-07")
    assert decided["branch"] == "book-weekly/2026-12-01_2026-12-07"
    assert "ends 7 days on" in decided["reason"]


def test_a_rejected_window_given_by_hand_keeps_its_start(book_week):
    book_week.pulls.append(pull(5, "CLOSED", "2026-12-01", "2027-01-09"))
    assert book_week.phase(SUNDAY)["since"] == "2026-12-01"


def test_nothing_is_done_while_a_book_pull_request_is_open(book_week):
    book_week.pulls += [
        pull(3, "MERGED", "2026-12-27", "2027-01-02", "2027-01-05T02:00:00Z"),
        pull(5, "OPEN", "2027-01-03", "2027-01-09"),
    ]
    decided = book_week.phase(SUNDAY)
    assert (decided["phase"], decided["pr"], decided["branch"]) == ("off", 5, None)
    assert decided["reason"] == "#5 (book-weekly/2027-01-03_2027-01-09) is open: its review first"


def test_a_window_an_opening_run_finished_with_nothing_to_change_is_not_read_again(book_week):
    book_week.pulls.append(pull(3, "MERGED", "2026-12-27", "2027-01-02", "2027-01-05T02:00:00Z"))
    # the run of 2027-01-10 decided every candidate of 01-03 to 01-09 and changed nothing: its noop opens no pull
    # request, and the window it read is finished all the same
    book_week.finished.append({"run": 41, "since": "2027-01-03", "until": "2027-01-09"})
    decided = book_week.phase(SUNDAY)
    assert (decided["since"], decided["until"]) == ("2027-01-10", "2027-01-16")
    assert "the day after 2027-01-09" in decided["reason"] and "run 41" in decided["reason"]
    # a merged window newer than it starts the next one, as before
    book_week.pulls.append(pull(5, "MERGED", "2027-01-10", "2027-01-16", "2027-01-17T02:00:00Z"))
    assert book_week.phase(date(2027, 1, 24))["since"] == "2027-01-17"


def test_a_window_is_finished_only_by_an_opening_run_on_main_that_ended_in_success(book_week):
    book_week.pulls.append(pull(3, "MERGED", "2026-12-27", "2027-01-02", "2027-01-05T02:00:00Z"))
    book_week.finished += [
        # a run whose safe outputs or doctor failed after its decisions were checked
        {"run": 41, "since": "2027-01-03", "until": "2027-01-09", "conclusion": "failure"},
        # one dispatched on another ref, to try a change to the workflow
        {"run": 42, "since": "2027-01-03", "until": "2027-01-09", "branch": "kyle/book"},
        # one whose record GitHub no longer keeps
        {"run": 43, "since": "2027-01-03", "until": "2027-01-09", "expired": True},
    ]
    assert book_week.phase(SUNDAY)["since"] == "2027-01-03"
    # a window read again by hand that finished an older one leaves the newest where it was
    book_week.finished += [
        {"run": 44, "since": "2027-01-03", "until": "2027-01-09"},
        {"run": 45, "since": "2026-12-20", "until": "2026-12-26"},
    ]
    assert book_week.phase(SUNDAY)["since"] == "2027-01-10"


def test_the_finished_windows_are_not_asked_for_while_a_pull_request_is_open_or_with_a_window_given(
    book_week,
):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-03", "2027-01-09"))
    assert book_week.phase(SUNDAY)["phase"] == "off"
    book_week.pulls[0]["state"] = "CLOSED"
    assert book_week.phase(SUNDAY, since=date(2027, 1, 1))["since"] == "2027-01-01"
    assert set(book_week.asked) == {("pr", "list")}


def test_a_window_given_by_hand_is_taken_as_it_is(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-03", "2027-01-09", "2027-01-14T02:00:00Z"))
    decided = book_week.phase(SUNDAY, since=date(2027, 1, 1))
    assert (decided["since"], decided["branch"]) == ("2027-01-01", "book-weekly/2027-01-01_2027-01-07")


def test_a_window_that_would_start_after_its_end_does_nothing(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-10", "2027-01-16", "2027-01-17T01:00:00Z"))
    decided = book_week.phase(SUNDAY)
    assert decided["phase"] == "off" and "after 2027-01-16, the last day over" in decided["reason"]


def test_a_branch_of_another_name_is_no_book_pull_request(book_week):
    book_week.pulls.append(
        {"number": 9, "state": "OPEN", "headRefName": "book-weekly/draft", "mergedAt": None}
    )
    assert book_week.phase(SUNDAY)["phase"] == "open"


def test_the_command_prints_the_phase_and_fails_when_gh_does(book_week, monkeypatch, capsys):
    assert book_week.main(["phase", "--today", "2027-01-17"]) == 0
    assert json.loads(capsys.readouterr().out)["branch"] == "book-weekly/2027-01-10_2027-01-16"

    def refused(*command):
        raise book_week.subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 403")

    monkeypatch.setattr(book_week, "run_gh", refused)
    assert book_week.main(["phase"]) == 1
    assert capsys.readouterr().err == "book_week.py phase: HTTP 403\n"


def test_a_gpu_check_starts_the_update_of_its_open_pull_request(book_week):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-10", "2027-01-16"))
    results = {
        "pr": 5,
        "round": 1,
        "run_url": "https://x/runs/9",
        "claims": {"c1": {"status": "PASS"}, "c2": {"status": "FAIL"}},
    }
    decided = book_week.update_phase(results)
    assert decided["check_run"] == "https://x/runs/9"
    assert (decided["phase"], decided["pr"], decided["round"], decided["final"]) == ("update", 5, 2, True)
    assert (decided["since"], decided["until"]) == ("2027-01-10", "2027-01-16")
    assert decided["branch"] == "book-weekly/2027-01-10_2027-01-16"
    assert decided["reason"] == "round 1 of #5 checked: 1 PASS, 1 FAIL"


def test_the_update_after_the_last_gpu_check_is_final(book_week):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-10", "2027-01-16"))
    decided = book_week.update_phase({"pr": 5, "round": book_week.MAX_ROUNDS, "claims": {}})
    assert decided["final"] is True and decided["reason"].endswith("no claim")


def test_a_gpu_check_of_a_pull_request_no_longer_open_does_nothing(book_week):
    book_week.pulls.append(pull(5, "CLOSED", "2027-01-10", "2027-01-16"))
    assert book_week.update_phase({"pr": 5, "round": 1, "claims": {}})["phase"] == "off"


def test_the_command_reads_the_results_file(book_week, tmp_path, capsys):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-10", "2027-01-16"))
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"pr": 5, "round": 1, "claims": {}}))
    assert book_week.main(["phase", "--results", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "update"
