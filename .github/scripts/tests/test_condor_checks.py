import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "condor_checks.py"
SHA = "a" * 40

# Stands in for `gh api`: records each call and keeps the check runs in state/checks.json.
FAKE_GH = """
import json, os, signal, sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

state = Path(__file__).parents[1] / "state"
args = sys.argv[1:]
with (state / "gh.jsonl").open("a") as log:
    log.write(json.dumps(args) + "\\n")
method, fields, path = "GET", {}, None
words = iter(args[1:])
for word in words:
    if word in ("--method", "-X"):
        method = next(words)
    elif word in ("-f", "-F", "--raw-field", "--field"):
        key, value = next(words).split("=", 1)
        fields[key] = value
    elif not word.startswith("--"):
        path = word
if fields and method == "GET":
    method = "POST"
store = state / "checks.json"
checks = json.loads(store.read_text()) if store.exists() else []
if method == "POST" and path.endswith("/check-runs"):
    check = {"id": len(checks) + 1, "conclusion": None, **fields}
    checks.append(check)
    store.write_text(json.dumps(checks))
    print(json.dumps(check))
    if (state / "kill-after-create").exists():
        (state / "kill-after-create").unlink()
        os.kill(os.getppid(), signal.SIGKILL)
elif method == "PATCH":
    check = checks[int(path.rsplit("/", 1)[1]) - 1]
    check.update(fields)
    store.write_text(json.dumps(checks))
    print(json.dumps(check))
elif "/commits/" in path:
    url = urlsplit(path)
    sha = url.path.split("/commits/")[1].split("/")[0]
    name = parse_qs(url.query)["check_name"][0]
    found = [check for check in checks if check["head_sha"] == sha and check["name"] == name]
    print(json.dumps([{"total_count": len(found), "check_runs": found}]))
elif "/actions/runs/" in path:
    run = state / "run.json"
    print(run.read_text() if run.exists() else '{"status": "in_progress", "conclusion": null}')
else:
    sys.exit(f"unexpected gh call {args}")
"""

# Stands in for condor_job.py: records each call with its environment; status reads DIR/fake-status.json.
FAKE_CONDOR_JOB = """
import json, os, signal, sys
from pathlib import Path

state = Path(__file__).parents[1] / "state"
command, directory = sys.argv[1], Path(sys.argv[2])
with (state / "condor_job.jsonl").open("a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ)}) + "\\n")
if command == "submit":
    directory.mkdir(parents=True, exist_ok=True)
    if (state / "kill-submitter").exists():
        (state / "kill-submitter").unlink()
        os.kill(os.getppid(), signal.SIGKILL)
    sys.exit(1 if (state / "reject-submit").exists() else 0)
if command == "status":
    print((directory / "fake-status.json").read_text())
if command == "cancel":
    if (state / "reject-cancel").exists():
        sys.exit(1)
    if directory.exists():
        (directory / "cancelled").touch()
"""


class CondorChecksTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        for name in ("scripts", "bin", "state", "spool", "repo/.github/scripts", "runner-temp"):
            (self.root / name).mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/condor_checks.py")
        (self.root / "scripts/condor_job.py").write_text(FAKE_CONDOR_JOB)
        gh = self.root / "bin/gh"
        gh.write_text(f"#!{sys.executable}\n{FAKE_GH}")
        gh.chmod(0o755)
        (self.root / "repo/.github/scripts/gpu_tests.sh").write_text("echo tests\n")
        self.spool = self.root / "spool"
        self.temp = self.root / "runner-temp"
        self.output = self.root / "github-output"
        self.environment = {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "HOME": str(self.root),
            "GH_TOKEN": "ghs_secret_token",
            "ACTIONS_RUNTIME_TOKEN": "runtime_secret_token",
            "HOST_ONLY": "not for workers",
            "AKLR_CONDOR_SPOOL": str(self.spool),
            "AKLR_CONDOR_POOL": "mi355x-pool",
            "GITHUB_REPOSITORY": "AMD-AGI/AKLR",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_SHA": SHA,
            "GITHUB_RUN_ID": "100",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_JOB": "submit",
            "IMAGE": "registry.example/aklr@sha256:" + "b" * 64,
            "TIMEOUT_MINUTES": "150",
            "AKLR_GPU_PRIORITY": "high",
            "PASS_ENV": "GITHUB_JOB TESTS VALIDATE BASE MEASURED_BY_BOT AKLR_BASELINE_AITER PLUGINS",
            "TESTS": "tests/plugins/sglang",
            "PLUGINS": "--under aklr/plugins/sglang",
            "RUNNER_TEMP": str(self.temp),
            "GITHUB_OUTPUT": str(self.output),
        }

    def command(self, *args):
        return [sys.executable, str(self.root / "scripts/condor_checks.py"), *args]

    def run_cli(self, *args, **changes):
        return subprocess.run(
            self.command(*args),
            cwd=self.root / "repo",
            env=dict(self.environment, **changes),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def submit(self, job="aiter-test", **changes):
        return self.run_cli("submit", job, ".github/scripts/gpu_tests.sh", **changes)

    def checks(self):
        store = self.root / "state/checks.json"
        return json.loads(store.read_text()) if store.exists() else []

    def gh_calls(self):
        log = self.root / "state/gh.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def condor_calls(self, command=None):
        log = self.root / "state/condor_job.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [call for call in calls if command in (None, call["argv"][0])]

    def job_directory(self, job="aiter-test"):
        [directory] = {
            call["argv"][1] for call in self.condor_calls("submit") if call["env"]["GITHUB_JOB"] == job
        }
        return Path(directory)

    def set_status(self, state, conclusion=None, job="aiter-test"):
        status = {"state": state, "conclusion": conclusion}
        (self.job_directory(job) / "fake-status.json").write_text(json.dumps(status))

    def ready(self):
        return self.output.read_text().splitlines()[-1]

    def test_submit_creates_a_queued_check_and_passes_only_the_listed_variables(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stderr)

        [check] = self.checks()
        self.assertEqual(check["name"], "HTCondor / aiter-test")
        self.assertEqual(check["head_sha"], SHA)
        self.assertEqual(check["external_id"], "AMD-AGI/AKLR/100/1/aiter-test")
        self.assertEqual(check["status"], "queued")
        self.assertNotIn("details_url", check)
        [call] = self.condor_calls()
        self.assertEqual(call["argv"][0], "submit")
        self.assertEqual(call["argv"][2], ".github/scripts/gpu_tests.sh")
        self.assertTrue(Path(call["argv"][1]).is_relative_to(self.spool))
        self.assertEqual(call["env"]["GITHUB_JOB"], "aiter-test")
        self.assertEqual(call["env"]["TESTS"], "tests/plugins/sglang")
        self.assertEqual(call["env"]["AKLR_GPU_PRIORITY"], "high")
        for name in ("GH_TOKEN", "ACTIONS_RUNTIME_TOKEN", "HOST_ONLY"):
            self.assertNotIn(name, call["env"])
        self.assertNotIn("ghs_secret_token", result.stdout + result.stderr)

    def test_submit_never_reports_a_terminal_result(self):
        self.assertEqual(self.submit().returncode, 0)

        self.assertFalse([call for call in self.gh_calls() if any("conclusion" in word for word in call)])
        self.assertEqual(self.checks()[0]["conclusion"], None)

    def test_submit_rejects_bad_input_before_creating_anything(self):
        for job, changes in [
            ("other-test", {}),
            ("aiter-test", {"PASS_ENV": "GITHUB_JOB GH_TOKEN"}),
            ("aiter-test", {"AKLR_GPU_PRIORITY": "urgent"}),
            ("aiter-test", {"TIMEOUT_MINUTES": "0"}),
            ("aiter-test", {"AKLR_CONDOR_SPOOL": "relative/spool"}),
        ]:
            with self.subTest(job=job, changes=changes):
                self.assertNotEqual(self.submit(job, **changes).returncode, 0)
        self.assertEqual(self.checks(), [])
        self.assertEqual(self.condor_calls(), [])

    def test_interrupted_submit_resumes_without_a_second_check(self):
        (self.root / "state/kill-after-create").touch()
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertEqual(self.submit().returncode, 0)
        (self.root / "state/kill-submitter").touch()
        self.assertNotEqual(self.submit("sglang-test").returncode, 0)
        self.assertEqual(self.submit("sglang-test").returncode, 0)
        self.assertEqual(self.submit("sglang-test").returncode, 0)

        names = [check["name"] for check in self.checks()]
        self.assertEqual(names, ["HTCondor / aiter-test", "HTCondor / sglang-test"])
        # The retry submits the same directory again, then a submitted job is not submitted a third time.
        submits = [call["argv"][1] for call in self.condor_calls("submit")]
        self.assertEqual(submits[1:], [str(self.job_directory("sglang-test"))] * 2)

    def test_submit_resumes_after_a_crash_before_its_first_record(self):
        (self.spool / "100-1-aiter-test").mkdir()

        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.checks()[0]["status"], "queued")
        self.assertEqual(len(self.condor_calls("submit")), 1)

    def test_rejected_submission_fails_its_check_and_a_retry_starts_a_new_one(self):
        (self.root / "state/reject-submit").touch()
        self.assertNotEqual(self.submit().returncode, 0)
        [cancelled] = self.condor_calls("cancel")
        self.assertEqual(cancelled["argv"][1], str(self.job_directory()))
        (self.root / "state/reject-submit").unlink()
        self.assertEqual(self.submit().returncode, 0)

        first, second = self.checks()
        self.assertEqual((first["status"], first["conclusion"]), ("completed", "failure"))
        self.assertEqual((second["status"], second["conclusion"]), ("queued", None))

    def test_a_rejected_submission_is_kept_until_its_job_is_removed(self):
        (self.root / "state/reject-submit").touch()
        (self.root / "state/reject-cancel").touch()
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertEqual(self.checks()[0]["status"], "queued")
        self.assertTrue(self.job_directory().exists())

        (self.root / "state/reject-cancel").unlink()
        (self.root / "state/run.json").write_text('{"status": "completed", "conclusion": "success"}')
        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["conclusion"], "failure")
        self.assertFalse(self.job_directory().exists())

    def test_reconcile_stages_results_until_finish_links_the_artifact(self):
        self.assertEqual(self.submit().returncode, 0)
        self.set_status("in_progress")
        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["status"], "in_progress")
        self.assertEqual(self.ready(), "ready=false")

        job = self.job_directory()
        reports = job / "gpu-reports"
        (reports / "test-reports").mkdir(parents=True)
        (reports / "report.md").write_text("validation failed\n")
        (reports / "test-reports/aklr.xml").write_text("<testsuite/>\n")
        (reports / "escape").symlink_to("/etc/passwd")
        (reports / "linked-directory").symlink_to(self.root / "state")
        (reports / "bad:name").write_text("upload-artifact rejects this name\n")
        os.mkfifo(reports / "pipe")
        (job / "job.err").write_text("pytest failed\n")
        self.set_status("completed", "failure")

        for _upload_failed in range(2):
            result = self.run_cli("reconcile")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.ready(), "ready=true")
            self.assertEqual(self.checks()[0]["status"], "in_progress")
        staged = self.temp / "condor-results/100-1/aiter-test"
        self.assertEqual((staged / "gpu-reports/report.md").read_text(), "validation failed\n")
        self.assertTrue((staged / "gpu-reports/test-reports/aklr.xml").is_file())
        self.assertEqual((staged / "logs/job.err").read_text(), "pytest failed\n")
        staged_reports = sorted(path.name for path in (staged / "gpu-reports").iterdir())
        self.assertEqual(staged_reports, ["report.md", "test-reports"])

        artifact = "https://github.com/AMD-AGI/AKLR/actions/runs/300/artifacts/7"
        result = self.run_cli("finish", ARTIFACT_URL=artifact)
        self.assertEqual(result.returncode, 0, result.stderr)
        [check] = self.checks()
        self.assertEqual((check["status"], check["conclusion"]), ("completed", "failure"))
        self.assertNotIn("details_url", check)
        self.assertIn(f"[Reports and logs]({artifact})", check["output[summary]"])
        self.assertFalse(job.exists())

        calls = len(self.gh_calls())
        self.assertEqual(self.run_cli("finish", ARTIFACT_URL=artifact).returncode, 0)
        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.ready(), "ready=false")
        self.assertEqual(len(self.gh_calls()), calls)

    def test_success_without_a_report_file_is_a_failure(self):
        for job in ("aiter-test", "sglang-test", "vllm-test"):
            self.assertEqual(self.submit(job).returncode, 0)
            self.set_status("completed", "success", job)
        # aiter-test returns no gpu-reports, sglang-test an empty one, vllm-test only files never staged.
        (self.job_directory("sglang-test") / "gpu-reports").mkdir()
        reports = self.job_directory("vllm-test") / "gpu-reports"
        reports.mkdir()
        (reports / "escape").symlink_to("/etc/passwd")
        (reports / "bad:name").write_text("upload-artifact rejects this name\n")

        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.run_cli("finish", ARTIFACT_URL="https://github.com/a/b").returncode, 0)

        self.assertEqual([check["conclusion"] for check in self.checks()], ["failure"] * 3)

    def test_success_with_a_report_file_succeeds(self):
        self.assertEqual(self.submit().returncode, 0)
        self.set_status("completed", "success")
        (self.job_directory() / "gpu-reports").mkdir()
        (self.job_directory() / "gpu-reports/report.md").write_text("passed\n")

        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.run_cli("finish", ARTIFACT_URL="https://github.com/a/b").returncode, 0)
        self.assertEqual(self.checks()[0]["conclusion"], "success")

    def test_cancel_stops_every_job_of_one_run(self):
        self.assertEqual(self.submit("aiter-test").returncode, 0)
        self.assertEqual(self.submit("sglang-test").returncode, 0)
        self.assertEqual(self.submit("vllm-test", GITHUB_RUN_ID="200").returncode, 0)

        result = self.run_cli("cancel", "100")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([check["conclusion"] for check in self.checks()], ["cancelled", "cancelled", None])
        self.assertEqual(len(self.condor_calls("cancel")), 2)
        self.assertTrue(self.job_directory("vllm-test").exists())

    def test_a_new_attempt_replaces_the_old_one_and_an_old_attempt_is_refused(self):
        self.assertEqual(self.submit().returncode, 0)
        old_job = self.job_directory()
        self.assertEqual(self.submit(GITHUB_RUN_ATTEMPT="2").returncode, 0)
        self.assertNotEqual(self.submit(GITHUB_RUN_ATTEMPT="1").returncode, 0)

        first, second = self.checks()
        self.assertEqual(first["conclusion"], "cancelled")
        self.assertEqual(second["external_id"], "AMD-AGI/AKLR/100/2/aiter-test")
        self.assertEqual(second["status"], "queued")
        self.assertEqual([call["argv"][1] for call in self.condor_calls("cancel")], [str(old_job)])
        self.assertEqual(len(self.condor_calls("submit")), 2)

    def test_reconcile_cancels_the_jobs_of_a_cancelled_run(self):
        self.assertEqual(self.submit().returncode, 0)
        self.set_status("queued")
        (self.root / "state/run.json").write_text('{"status": "completed", "conclusion": "cancelled"}')

        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["conclusion"], "cancelled")
        self.assertEqual(len(self.condor_calls("cancel")), 1)

    def test_reconcile_fails_an_interrupted_submission_once_its_run_has_ended(self):
        (self.root / "state/kill-after-create").touch()
        self.assertNotEqual(self.submit().returncode, 0)
        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["status"], "queued")

        (self.root / "state/run.json").write_text('{"status": "completed", "conclusion": "failure"}')
        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["conclusion"], "failure")
        self.assertEqual([path for path in self.spool.iterdir() if path.is_dir()], [])

    def test_a_job_past_its_deadline_times_out(self):
        self.assertEqual(self.submit().returncode, 0)
        self.set_status("queued")
        [record] = self.spool.glob("*/check.json")
        record.write_text(json.dumps(dict(json.loads(record.read_text()), deadline=0)))

        self.assertEqual(self.run_cli("reconcile").returncode, 0)
        self.assertEqual(self.checks()[0]["conclusion"], "timed_out")
        self.assertEqual(len(self.condor_calls("cancel")), 1)

    def test_commands_wait_for_the_access_point_lock(self):
        with (self.spool / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.Popen(
                self.command("submit", "aiter-test", ".github/scripts/gpu_tests.sh"),
                cwd=self.root / "repo",
                env=self.environment,
            )
            time.sleep(1)
            self.assertEqual(self.gh_calls(), [])
        self.assertEqual(process.wait(timeout=60), 0)
        self.assertEqual(len(self.checks()), 1)


if __name__ == "__main__":
    unittest.main()
