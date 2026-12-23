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
    pulls, finished, checks = [], [], []

    def gh(*command):
        if command[:2] == ("pr", "list"):
            assert command[2:4] == ("--label", "book-weekly") and "--state" in command
            return json.dumps(pulls)
        if command[:2] == ("api", "--paginate"):
            name = command[2].split("?name=")[1].removesuffix("&per_page=100")
            assert command[2].startswith("repos/{owner}/{repo}/actions/artifacts?")
            assert command[3:] == ("--jq", ".artifacts[]")
            return "".join(
                json.dumps(
                    {
                        "name": name,
                        "expired": run.get("expired", False),
                        "workflow_run": {"id": run["run"], "head_branch": run.get("branch", "main")},
                    }
                )
                + "\n"
                for run in {module.FINISHED: finished, module.RESULTS: checks, "book-verify": []}[name]
            )
        if command[:2] == ("run", "view"):
            (run,) = [run for run in finished if str(run["run"]) == command[2]]
            assert command[3:] == ("--json", "conclusion", "--jq", ".conclusion")
            return run.get("conclusion", "success") + "\n"
        if command[:2] == ("run", "download"):
            (run,) = [run for run in finished + checks if str(run["run"]) == command[2]]
            folder = Path(command[command.index("-D") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            if run in checks:
                assert command[3:5] == ("-n", module.RESULTS)
                (folder / "results.json").write_text(json.dumps(run["results"]))
                return ""
            assert command[3:5] == ("-n", module.FINISHED)
            (folder / "window.json").write_text(json.dumps({"since": run["since"], "until": run["until"]}))
            return ""
        raise AssertionError(command)

    monkeypatch.setattr(module, "run_gh", gh)
    module.pulls, module.finished, module.checks = pulls, finished, checks
    return module


def pull(number, state, since, until, merged=None, draft=False, created=None):
    return {
        "number": number,
        "state": state,
        "headRefName": f"book-weekly/{since}_{until}",
        "createdAt": f"{created or until}T14:00:00Z",
        "mergedAt": merged,
        "isDraft": draft,
    }


def check(run, pr, outcome, attempt=1, claims_run=70):
    """A GPU check's run and the results it left."""
    results = {"pr": pr, "round": 1, "outcome": outcome, "attempt": attempt, "claims_run": claims_run}
    return {"run": run, "results": {**results, "claims": {"c1": {"status": "NOT_RUN"}}}}


def test_the_first_window_is_the_seven_days_before_today(book_week):
    assert book_week.phase(SUNDAY) == {
        "phase": "open",
        "since": "2027-01-10",
        "until": "2027-01-16",
        "branch": "book-weekly/2027-01-10_2027-01-16",
        "pr": None,
        "round": 1,
        "final": False,
        "ready": False,
        "attempt": 1,
        "reason": "pull requests merged 2027-01-10 to 2027-01-16 (UTC); the window starts seven days back",
    }


def test_a_window_ends_on_the_last_day_that_is_over_so_the_run_day_is_read_next_week(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-10", "2027-01-16", "2027-01-18T02:00:00Z"))
    decided = book_week.phase(date(2027, 1, 24))
    assert (decided["since"], decided["until"]) == ("2027-01-17", "2027-01-23")
    # a day earlier the week is not over: the daily timer waits for it
    decided = book_week.phase(date(2027, 1, 23))
    assert decided["phase"] == "off" and decided["reason"].startswith("the week is not over")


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


def test_a_window_given_by_hand_is_taken_as_it_is(book_week):
    book_week.pulls.append(pull(5, "MERGED", "2027-01-03", "2027-01-09", "2027-01-14T02:00:00Z"))
    decided = book_week.phase(SUNDAY, since=date(2027, 1, 1))
    assert (decided["since"], decided["branch"]) == ("2027-01-01", "book-weekly/2027-01-01_2027-01-07")
    # however short
    decided = book_week.phase(SUNDAY, since=date(2027, 1, 14))
    assert (decided["phase"], decided["until"]) == ("open", "2027-01-16")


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


def test_timer_recovers_a_verification_rejected_before_the_first_job(book_week, monkeypatch):
    draft = pull(17, "OPEN", "2027-01-03", "2027-01-09", draft=True, created="2027-01-10")
    book_week.pulls.append(draft)
    handoff = dict(phase="open", branch=draft["headRefName"], pr=None, round=1, attempt=1, claims_run=70)
    sent = [70]
    receipt = dict(type="create_pull_request", status="success", number=17)
    opening = dict(
        path=".github/workflows/weekly-book-update.lock.yml",
        head_branch="main",
        conclusion="success",
        updated_at="2027-01-10T14:05:00Z",
    )
    failed = dict(event="workflow_run", created_at="2027-01-10T14:05:03Z", conclusion="startup_failure")
    runs = [failed]
    real_gh = book_week.run_gh

    def gh(*args):
        if args[:2] == ("api", "--paginate") and "name=book-verify&" in args[2]:
            return "\n".join(json.dumps({"workflow_run": {"id": run, "head_branch": "main"}}) for run in sent)
        if args[0] == "api" and args[1].endswith(("/actions/runs/70", "/actions/runs/80")):
            return json.dumps(opening)
        if args[0] == "api" and "workflows/book-gpu-verify.yaml/runs" in args[1]:
            return json.dumps({"workflow_runs": runs})
        if args[:2] == ("run", "download") and args[2] in ("70", "80"):
            folder = Path(args[args.index("-D") + 1])
            if args[4] == "book-verify":
                (folder / "phase.json").write_text(json.dumps(handoff))
            else:
                assert args[2] == "70" and args[4] == "safe-outputs-items"
                (folder / "safe-output-items.jsonl").write_text(json.dumps(receipt) + "\n")
            return ""
        return real_gh(*args)

    monkeypatch.setattr(book_week, "run_gh", gh)
    day = date(2027, 1, 11)
    next_run = book_week.phase(day)
    assert next_run["phase"] == "recheck"
    assert (next_run["claims_run"], next_run["pr"]) == (70, 17)
    assert (next_run["attempt"], next_run["round"], next_run["ready"]) == (2, 1, False)

    # A closed draft may have used the same branch. Only the actual PR creation receipt counts.
    receipt["number"] = 16
    assert book_week.phase(day)["phase"] == "off"
    receipt["number"] = 17
    for key, value in (("head_branch", "other"), ("conclusion", "failure"), ("path", "another.yml")):
        with monkeypatch.context() as patch:
            patch.setitem(opening, key, value)
            assert book_week.phase(day)["phase"] == "off"
    for key, value in (("branch", "book-weekly/other"), ("claims_run", 71), ("attempt", 3), ("round", 0)):
        with monkeypatch.context() as patch:
            patch.setitem(handoff, key, value)
            assert book_week.phase(day)["phase"] == "off"
    for conclusion in ("success", "cancelled", None):
        runs[:] = [dict(failed, conclusion=conclusion)]
        assert book_week.phase(day)["phase"] == "off"
    runs[:] = [dict(failed, created_at="2027-01-10T13:00:00Z")]
    assert book_week.phase(day)["phase"] == "off"
    runs[:] = [dict(failed, event="workflow_dispatch", conclusion=None), failed]
    assert book_week.phase(day)["phase"] == "off"
    runs[:] = [failed]
    # A second startup failure uses the original claims and receipt. Do not retry a fourth time.
    sent.append(80)
    handoff.update(pr=17, attempt=2)
    third = book_week.phase(day)
    assert (third["phase"], third["claims_run"], third["attempt"]) == ("recheck", 70, 3)
    # An older infrastructure result must not reset a rejected retry's count.
    book_week.checks.append(check(77, 17, "infrastructure"))
    assert book_week.phase(day)["attempt"] == 3
    handoff.update(attempt=3)
    assert book_week.phase(day)["phase"] == "off"
    handoff.update(attempt=2)
    book_week.checks.append(check(88, 17, "measured"))
    assert book_week.phase(day)["phase"] == "off"


def test_a_check_that_could_use_no_gpu_is_tried_again_a_day_and_then_given_up(book_week):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-03", "2027-01-09", draft=True, created="2027-01-10"))
    # another pull request's check, a newer one, is not this one's
    book_week.checks += [check(80, 5, "infrastructure"), check(81, 4, "measured")]
    # the check that failed starts no update: nothing is taken back for a reason that is not the claims'
    decided = book_week.update_phase(book_week.checks[0]["results"])
    assert (decided["phase"], decided["pr"]) == ("off", 5) and "GPU check 1 of 3" in decided["reason"]
    decided = book_week.phase(date(2027, 1, 11))
    assert (decided["phase"], decided["pr"], decided["round"]) == ("recheck", 5, 1)
    assert (decided["attempt"], decided["claims_run"]) == (2, 70)
    book_week.checks.append(check(82, 5, "infrastructure", attempt=2))
    assert book_week.phase(date(2027, 1, 12))["attempt"] == 3
    # the last one: an update that takes back what was not measured and leaves the draft a draft; no fourth check
    book_week.checks.append(check(83, 5, "infrastructure", attempt=book_week.MAX_ATTEMPTS))
    decided = book_week.update_phase(book_week.checks[-1]["results"])
    assert (decided["phase"], decided["final"], decided["ready"]) == ("update", True, False)
    decided = book_week.phase(date(2027, 1, 13))
    assert decided["phase"] == "off" and "infrastructure" in decided["reason"]


@pytest.mark.parametrize("outcome", ["measured", "unmeasured", None])
def test_only_a_check_with_no_gpu_to_use_is_tried_again(book_week, outcome):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-03", "2027-01-09", draft=True))
    book_week.checks.append(check(80, 5, outcome))
    assert book_week.phase(date(2027, 1, 11))["phase"] == "off"
    book_week.checks[:] = []  # none kept
    assert book_week.phase(date(2027, 1, 11))["phase"] == "off"


def test_a_pull_request_is_made_ready_only_when_a_claim_was_measured_or_it_had_none(book_week):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-10", "2027-01-16", draft=True))
    ready = {
        outcome: book_week.update_phase({"pr": 5, "round": 1, "outcome": outcome, "claims": {}})["ready"]
        for outcome in ("measured", "none", "unmeasured", None)
    }
    assert ready == {"measured": True, "none": True, "unmeasured": False, None: False}


def test_a_stuck_draft_holds_the_next_window_only_until_it_is_over(book_week):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-03", "2027-01-09", draft=True, created="2027-01-10"))
    book_week.checks.append(check(80, 5, "infrastructure", attempt=book_week.MAX_ATTEMPTS))
    assert book_week.phase(date(2027, 1, 16))["phase"] == "off"
    decided = book_week.phase(SUNDAY)
    assert (decided["phase"], decided["since"], decided["until"]) == ("open", "2027-01-10", "2027-01-16")
    assert "#5, left a draft" in decided["reason"]
    # its successor holds the one after it in turn, and a pull request in review holds it however long
    book_week.pulls.append(pull(7, "OPEN", "2027-01-10", "2027-01-16", draft=True, created="2027-01-17"))
    assert book_week.phase(date(2027, 1, 18))["pr"] == 7
    book_week.pulls[:] = [pull(5, "OPEN", "2027-01-03", "2027-01-09")]
    assert book_week.phase(date(2027, 2, 17))["reason"].endswith("its review first")


def test_a_draft_of_an_old_window_has_the_days_of_its_gpu_checks(book_week):
    # a window read late: the week after it is over before its pull request is opened
    book_week.pulls.append(pull(5, "OPEN", "2026-12-20", "2026-12-26", draft=True, created="2027-01-14"))
    book_week.checks.append(check(80, 5, "infrastructure"))
    assert book_week.phase(date(2027, 1, 15))["phase"] == "recheck"
    assert book_week.phase(date(2027, 1, 17))["phase"] == "recheck"
    assert book_week.phase(date(2027, 1, 18))["phase"] == "open"


@pytest.mark.parametrize(
    "said",
    [
        {"claims_run": None},
        {"claims_run": "70\nphase=open"},
        {"claims_run": "70"},
        {"claims_run": True},
        {"claims_run": -1},
        {"attempt": "1"},
        {"attempt": 0},
        {"attempt": None},
        {"round": "1"},
    ],
)
def test_a_check_there_is_no_going_on_from_has_its_last_update(book_week, said):
    book_week.pulls.append(pull(5, "OPEN", "2027-01-03", "2027-01-09", draft=True, created="2027-01-10"))
    results = {**check(80, 5, "infrastructure")["results"], **said}
    book_week.checks.append({"run": 80, "results": results})
    # the timer has nothing to hand on, and no value of a test's machine becomes an output of the workflow
    decided = book_week.phase(date(2027, 1, 11))
    assert decided["phase"] == "off" and "\n" not in json.dumps(decided)
    if "round" not in said:
        # so its update does not wait for a check that will not come
        decided = book_week.update_phase(results)
        assert (decided["phase"], decided["final"], decided["ready"]) == ("update", True, False)


def test_a_window_passed_over_and_closed_later_is_read_again(book_week):
    stuck = pull(5, "OPEN", "2027-01-03", "2027-01-09", draft=True, created="2027-01-10")
    later = pull(7, "MERGED", "2027-01-10", "2027-01-16", "2027-01-19T02:00:00Z")
    book_week.pulls += [stuck, later]
    assert book_week.phase(date(2027, 1, 24))["since"] == "2027-01-17"
    # closed unmerged, it is no draft any more, and the later window's end would hide it
    stuck.update(state="CLOSED", isDraft=False)
    decided = book_week.phase(date(2027, 1, 24))
    assert (decided["phase"], decided["since"], decided["until"]) == ("open", "2027-01-03", "2027-01-09")
    assert decided["branch"] == stuck["headRefName"] and "#5 did, closed unmerged" in decided["reason"]
    # and once: by its pull request's merge, or by a run that found nothing to change in it
    book_week.pulls.append(pull(9, "MERGED", "2027-01-03", "2027-01-09", "2027-01-26T02:00:00Z"))
    assert book_week.phase(date(2027, 1, 27))["since"] == "2027-01-17"
    book_week.pulls.pop()
    book_week.finished.append({"run": 90, "since": "2027-01-03", "until": "2027-01-09"})
    assert book_week.phase(date(2027, 1, 27))["since"] == "2027-01-17"


def test_tries_of_a_window_that_was_merged_in_the_end_are_not_read_again(book_week):
    book_week.pulls += [
        pull(3, "CLOSED", "2027-01-03", "2027-01-09"),
        pull(4, "CLOSED", "2027-01-03", "2027-01-09"),
        pull(5, "MERGED", "2027-01-03", "2027-01-09", "2027-01-14T02:00:00Z"),
        pull(7, "MERGED", "2027-01-10", "2027-01-16", "2027-01-19T02:00:00Z"),
    ]
    assert book_week.phase(date(2027, 1, 24))["since"] == "2027-01-17"
