# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).parents[1]
CLI = SCRIPTS / "condor_job.py"
IMAGE = "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "d" * 64
SHA = "a" * 40
OWNER = pwd.getpwuid(os.getuid()).pw_name

# One stub for condor_submit, condor_q, condor_history and condor_rm: it records each call and
# prints the job ads the test put in FAKE_ADS/<tool>.
FAKE_TOOL = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
tool = Path(sys.argv[0]).name
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(json.dumps({"tool": tool, "args": sys.argv[1:], "cwd": os.getcwd()}) + "\\n")
ads = Path(os.environ["FAKE_ADS"], tool)
if ads.exists():
    print(ads.read_text())
if tool == "condor_submit":
    print("7.0 - 7.0")
"""


class CondorJobTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        stub = self.bin / "fake_condor"
        stub.write_text(FAKE_TOOL)
        stub.chmod(0o755)
        for tool in ("condor_submit", "condor_q", "condor_history", "condor_rm"):
            (self.bin / tool).symlink_to(stub)
        self.ads = self.root / "ads"
        self.ads.mkdir()
        self.calls = self.root / "calls.jsonl"
        self.calls.touch()
        self.spool = self.root / "spool" / "run-1-1-aiter-test"
        self.script = self.root / "script.sh"
        self.script.write_text('echo ok > "$REPORTS/ok"\n')
        self.env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "FAKE_CALLS": str(self.calls),
            "FAKE_ADS": str(self.ads),
            "GITHUB_REPOSITORY": "AMD-AGI/AKLR",
            "GITHUB_SHA": SHA,
            "IMAGE": IMAGE,
            "TIMEOUT_MINUTES": "180",
            "AKLR_GPU_PRIORITY": "high",
            "AKLR_CONDOR_POOL": "mi355x-ci",
            "PASS_ENV": "GITHUB_JOB TESTS UNSET_VARIABLE",
            "GITHUB_JOB": "aiter-test",
            "TESTS": "tests/core tests/plugins/aiter",
            "GITHUB_TOKEN": "must-not-pass",
        }

    def run_cli(self, *args, **env):
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )

    def calls_to(self, tool):
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        return [call for call in calls if call["tool"] == tool]

    def set_ads(self, tool, *ads):
        (self.ads / tool).write_text(json.dumps(list(ads)))

    def submit(self, **env):
        result = self.run_cli("submit", str(self.spool), str(self.script), **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return (self.spool / "job.sub").read_text()

    def test_submit_describes_one_vanilla_whole_node_job(self):
        submit = self.submit()
        [call] = self.calls_to("condor_submit")
        self.assertEqual(call["args"], [str(self.spool / "job.sub")])
        lines = submit.splitlines()
        self.assertIn("universe = vanilla", lines)
        self.assertIn("request_Mi355x = 8", lines)
        self.assertIn("priority = 100", lines)
        self.assertIn(f'My.AKLRSpool = "{self.spool}"', lines)
        self.assertIn('My.AKLRPool = "mi355x-ci"', lines)
        self.assertIn(f'My.AKLRImage = "{IMAGE}"', lines)
        self.assertIn("transfer_output_files = gpu-reports", lines)
        self.assertIn("when_to_transfer_output = ON_EXIT", lines)
        self.assertIn(f"log = {self.spool}/job.log", lines)
        # 180 minutes for the script and 15 for the fetch and the environment.
        self.assertIn("allowed_execute_duration = 11700", lines)
        requirements = next(line for line in lines if line.startswith("requirements = "))
        self.assertIn('TARGET.AKLRPool =?= "mi355x-ci"', requirements)
        self.assertIn(f'TARGET.AKLRImage =?= "{IMAGE}"', requirements)
        self.assertIn("TARGET.Mi355x >= 8", requirements)
        self.assertIn("TARGET.AKLRLeaseEnd >= time() + 12600", requirements)
        for absent in ("docker", "request_gpus", "getenv", "environment", "must-not-pass"):
            self.assertNotIn(absent, submit)
        self.assertEqual((self.spool / "task.sh").read_text(), self.script.read_text())
        self.assertTrue(os.access(self.spool / "condor_task.sh", os.X_OK))
        passed = (self.spool / "task.env").read_text().split("\0")
        self.assertEqual(
            sorted(filter(None, passed)),
            [
                "AKLR_COMMIT=" + SHA,
                "AKLR_REPO=https://github.com/AMD-AGI/AKLR",
                "AKLR_TIMEOUT_SECONDS=10800",
                "GITHUB_JOB=aiter-test",
                "TESTS=tests/core tests/plugins/aiter",
                "TIMEOUT_MINUTES=180",
            ],
        )

    def test_medium_priority(self):
        self.assertIn("priority = 50", self.submit(AKLR_GPU_PRIORITY="medium").splitlines())

    def test_values_reach_the_job_only_through_the_environment_file(self):
        hostile = "x\ny\" $(rm -rf /) 'z' queue 5"
        submit = self.submit(TESTS=hostile)
        self.assertNotIn("rm -rf", submit)
        self.assertIn("TESTS=" + hostile, (self.spool / "task.env").read_text().split("\0"))

    def test_rejects_inputs_that_could_change_the_submit_description(self):
        cases = {
            "IMAGE": [IMAGE + '"', "lmsysorg/sglang:v1.0.0", IMAGE + "\nqueue 9"],
            "AKLR_CONDOR_POOL": ['ci" || true', "", "a b"],
            "GITHUB_REPOSITORY": ["AMD-AGI/AKLR\nqueue", "../x"],
            "GITHUB_SHA": ["main", SHA.upper()],
            "TIMEOUT_MINUTES": ["0", "1.5", "$(x)"],
            "AKLR_GPU_PRIORITY": ["urgent"],
            "PASS_ENV": ["BAD-NAME", "A=B"],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    result = self.run_cli("submit", str(self.spool), str(self.script), **{name: value})
                    self.assertNotEqual(result.returncode, 0)
        quoted_dir = self.root / 'spool"x'
        result = self.run_cli("submit", str(quoted_dir), str(self.script))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.calls_to("condor_submit"), [])

    def test_submit_again_finds_the_job_instead_of_queueing_another(self):
        self.submit()
        self.set_ads("condor_q", {"ClusterId": 7, "ProcId": 0, "JobStatus": 1})
        self.submit()
        self.assertEqual(len(self.calls_to("condor_submit")), 1)
        constraint = self.calls_to("condor_q")[-1]["args"]
        self.assertIn(f'AKLRSpool =?= "{self.spool}" && Owner =?= "{OWNER}"', constraint)

    def test_submit_again_finds_a_finished_job_in_the_history(self):
        self.set_ads("condor_history", {"ClusterId": 7, "ProcId": 0, "JobStatus": 4, "ExitCode": 0})
        result = self.run_cli("submit", str(self.spool), str(self.script))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls_to("condor_submit"), [])

    def status(self, queue=(), history=()):
        self.set_ads("condor_q", *queue)
        self.set_ads("condor_history", *history)
        return self.run_cli("status", str(self.spool))

    def test_status_maps_job_ads_to_check_states(self):
        cases = [
            ({"JobStatus": 1}, "queued", None),
            ({"JobStatus": 2}, "in_progress", None),
            ({"JobStatus": 6}, "in_progress", None),
            ({"JobStatus": 7}, "in_progress", None),
            ({"JobStatus": 5, "HoldReasonCode": 47}, "completed", "timed_out"),
            ({"JobStatus": 5, "HoldReasonCode": 12}, "completed", "failure"),
            ({"JobStatus": 3}, "completed", "cancelled"),
            ({"JobStatus": 3, "LastHoldReasonCode": 47}, "completed", "timed_out"),
            ({"JobStatus": 3, "LastHoldReasonCode": 46}, "completed", "timed_out"),
            ({"JobStatus": 3, "LastHoldReasonCode": 13}, "completed", "failure"),
            ({"JobStatus": 4, "ExitBySignal": False, "ExitCode": 0}, "completed", "success"),
            ({"JobStatus": 4, "ExitBySignal": False, "ExitCode": 3}, "completed", "failure"),
            ({"JobStatus": 4, "ExitBySignal": True, "ExitSignal": 14}, "completed", "timed_out"),
            ({"JobStatus": 4, "ExitBySignal": True, "ExitSignal": 9}, "completed", "failure"),
        ]
        for ad, state, conclusion in cases:
            for where in ("queue", "history"):
                with self.subTest(ad=ad, where=where):
                    result = self.status(**{where: [ad]})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout), {"state": state, "conclusion": conclusion})

    def test_status_fails_closed(self):
        for queue in [(), [{"JobStatus": 1}, {"JobStatus": 2}], [{"JobStatus": 99}]]:
            with self.subTest(queue=queue):
                result = self.status(queue)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_cancel_removes_only_the_owned_job_of_this_directory(self):
        self.set_ads("condor_q", {"ClusterId": 7, "ProcId": 0, "JobStatus": 2})
        result = self.run_cli("cancel", str(self.spool))
        self.assertEqual(result.returncode, 0, result.stderr)
        [call] = self.calls_to("condor_rm")
        self.assertEqual(
            call["args"], ["-constraint", f'AKLRSpool =?= "{self.spool}" && Owner =?= "{OWNER}"']
        )

    def test_cancel_without_a_queued_job_does_nothing(self):
        result = self.run_cli("cancel", str(self.spool))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls_to("condor_rm"), [])

    def run_task(self, script, timeout_seconds=None, path=os.environ["PATH"]):
        """Run the submitted task as a vanilla execution point does: the transferred files in an
        empty scratch directory, no inherited environment. Test only: fetch from a local repository."""
        repository = self.root / "repository"
        git = ["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(repository)], check=True)
        (repository / "file").write_text("tested\n")
        subprocess.run([*git, "add", "file"], check=True)
        subprocess.run([*git, "commit", "-qm", "c"], check=True)
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        self.script.write_text(script)
        self.submit(GITHUB_SHA=commit, TIMEOUT_MINUTES="1")
        scratch = self.root / "scratch"
        scratch.mkdir()
        for name in ("condor_task.sh", "task.sh", "task.env"):
            shutil.copy(self.spool / name, scratch)
        passed = (scratch / "task.env").read_text()
        passed = passed.replace("AKLR_REPO=https://github.com/AMD-AGI/AKLR", f"AKLR_REPO={repository}")
        if timeout_seconds:
            passed = passed.replace("AKLR_TIMEOUT_SECONDS=60", f"AKLR_TIMEOUT_SECONDS={timeout_seconds}")
        (scratch / "task.env").write_text(passed)
        task = subprocess.run(
            [str(scratch / "condor_task.sh")],
            cwd=scratch,
            env={"PATH": path, "_CONDOR_SCRATCH_DIR": str(scratch)},
            capture_output=True,
            text=True,
        )
        return task, scratch

    def test_task_runs_the_script_at_the_commit_in_a_private_environment(self):
        task, scratch = self.run_task(
            "set -e\n"
            'test "$(git rev-parse HEAD)" = "$AKLR_COMMIT"\n'
            'case $HOME:$TMPDIR:$REPORTS in "$_CONDOR_SCRATCH_DIR"/*:"$_CONDOR_SCRATCH_DIR"/*:"$_CONDOR_SCRATCH_DIR"/*) ;;\n'
            "  *) exit 10 ;;\n"
            "esac\n"
            'touch "$HOME/.gitconfig"\n'
            # ci.yaml writes a .pth file into purelib: it must be the job's own.
            "site=$(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")\n"
            'case $site in "$_CONDOR_SCRATCH_DIR"/*) ;; *) exit 11 ;; esac\n'
            'touch "$site/probe.pth"\n'
            'python3 -c "import sys; assert sys.prefix != sys.base_prefix"\n'
            'echo "$TESTS" > "$REPORTS/tests.txt"\n'
            'ln -s /etc/passwd "$REPORTS/link"\n'
            "exit 3\n"
        )
        self.assertEqual(task.returncode, 3, task.stdout + task.stderr)
        self.assertEqual(
            (scratch / "gpu-reports" / "tests.txt").read_text(), "tests/core tests/plugins/aiter\n"
        )
        self.assertFalse((scratch / "gpu-reports" / "link").is_symlink())

    def test_task_keeps_the_packages_of_an_image_whose_python3_runs_a_venv(self):
        image_venv = self.root / "image 'venv'"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(image_venv)], check=True)
        image_site = Path(
            subprocess.check_output(
                [
                    image_venv / "bin" / "python3",
                    "-c",
                    "import sysconfig; print(sysconfig.get_paths()['purelib'])",
                ],
                text=True,
            ).strip()
        )
        image_editable = self.root / "image editable"
        image_editable.mkdir()
        (image_site / "imagepkg.py").write_text("SOURCE = 'image'\n")
        (image_site / "shadowed.py").write_text("SOURCE = 'image'\n")
        (image_editable / "edited.py").write_text("SOURCE = 'image'\n")
        (image_site / "__editable__.edited.pth").write_text(f"{image_editable}\n")
        image_files = {path: path.read_bytes() for path in image_venv.rglob("*") if path.is_file()}
        task, scratch = self.run_task(
            "set -e\n"
            "export PYTHONDONTWRITEBYTECODE=1\n"
            "site=$(python3 -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")\n"
            'mkdir "$HOME/editable"\n'
            'echo "SOURCE = \'job\'" > "$HOME/editable/edited.py"\n'
            'echo "$HOME/editable" > "$site/__editable__.edited.pth"\n'
            'echo "SOURCE = \'job\'" > "$site/shadowed.py"\n'
            'python3 -c "import imagepkg, shadowed, edited; print(imagepkg.SOURCE, shadowed.SOURCE, edited.SOURCE)"'
            ' > "$REPORTS/sources"\n',
            path=f"{image_venv / 'bin'}:{os.environ['PATH']}",
        )
        self.assertEqual(task.returncode, 0, task.stdout + task.stderr)
        self.assertEqual((scratch / "gpu-reports" / "sources").read_text(), "image job job\n")
        self.assertEqual(
            {path: path.read_bytes() for path in image_venv.rglob("*") if path.is_file()}, image_files
        )

    def test_task_reports_its_own_timeout_by_sigalrm_and_keeps_the_reports(self):
        task, scratch = self.run_task('echo partial > "$REPORTS/partial"\nsleep 60\n', timeout_seconds=2)
        self.assertEqual(task.returncode, -signal.SIGALRM, task.stdout + task.stderr)
        self.assertEqual((scratch / "gpu-reports" / "partial").read_text(), "partial\n")


if __name__ == "__main__":
    unittest.main()
