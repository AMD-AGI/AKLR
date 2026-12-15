import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:
    raise unittest.SkipTest("PyYAML is not installed") from None

ROOT = Path(__file__).parents[3]
CI = ROOT / ".github/workflows/ci.yaml"
CONDOR = ROOT / ".github/workflows/condor-ci.yaml"
GPU_TESTS = ".github/scripts/gpu_tests.sh"
LEGS = ("aiter-test", "sglang-test", "vllm-test")
SHA = "a" * 40
ADAPTER_PERMISSIONS = {"actions": "read", "checks": "write", "contents": "read"}


def load(path):
    workflow = yaml.safe_load(path.read_text())
    # YAML 1.1 reads the key `on` as true.
    workflow["on"] = workflow.pop(True)
    return workflow


def step(job, name_start):
    return next(step for step in job["steps"] if step.get("name", "").startswith(name_start))


def resolve(value, context):
    return re.sub(r"\$\{\{\s*(.+?)\s*\}\}", lambda match: context[match.group(1)], str(value))


def write_executable(path, source):
    path.write_text(textwrap.dedent(source))
    path.chmod(0o755)


class StepRunner:
    """Runs a step's run block in GitHub's bash shell, with gh and python3 replaced by recorders."""

    def __init__(self, test, workflow_env):
        directory = tempfile.TemporaryDirectory()
        test.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.workflow_env = workflow_env
        self.calls = self.root / "calls.jsonl"
        self.responses = self.root / "responses.json"
        self.responses.write_text("{}")
        (self.root / "bin").mkdir()
        write_executable(
            self.root / "bin/python3",
            f"""\
            #!{sys.executable}
            import json, os, sys
            with open(os.environ["FAKE_CALLS"], "a") as calls:
                calls.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}) + "\\n")
            """,
        )
        # gh api URL --jq FILTER, answered from FAKE_GH_RESPONSES by the URL's path.
        write_executable(
            self.root / "bin/gh",
            f"""\
            #!{sys.executable}
            import json, os, subprocess, sys
            url = sys.argv[2]
            with open(os.environ["FAKE_CALLS"], "a") as calls:
                calls.write(json.dumps({{"argv": sys.argv[1:], "env": {{}}}}) + "\\n")
            responses = json.load(open(os.environ["FAKE_GH_RESPONSES"]))
            path = url.split("?")[0]
            if path not in responses:
                sys.exit("gh: HTTP 404 " + url)
            jq = sys.argv[sys.argv.index("--jq") + 1]
            sys.exit(subprocess.run(["jq", "-r", jq], input=json.dumps(responses[path]), text=True).returncode)
            """,
        )

    def run(self, step, context):
        env = {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "FAKE_CALLS": str(self.calls),
            "FAKE_GH_RESPONSES": str(self.responses),
            "GITHUB_REPOSITORY": "AMD-AGI/AKLR",
            "GITHUB_SHA": SHA,
            "GITHUB_OUTPUT": str(self.root / "output"),
            "RUNNER_TEMP": str(self.root / "temp"),
        }
        for name, value in {**self.workflow_env, **step.get("env", {})}.items():
            env[name] = resolve(value, context)
        self.calls.write_text("")
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        return result, calls


class CiGpuTestsTests(unittest.TestCase):
    def test_ci_runs_the_shared_gpu_tests_script_on_the_gpu_node(self):
        ci = load(CI)
        for leg in LEGS:
            with self.subTest(leg=leg):
                tests = step(ci["jobs"][leg], "Run unit tests")
                self.assertEqual(tests["shell"], "bash .github/scripts/gpu_job.sh {0}")
                self.assertEqual(tests["run"].strip(), f"bash {GPU_TESTS}")

    def test_gpu_tests_script_is_valid_bash(self):
        subprocess.run(["bash", "-n", GPU_TESTS], cwd=ROOT, check=True)


class CondorWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.ci = load(CI)
        self.condor = load(CONDOR)
        self.jobs = self.condor["jobs"]
        self.runner = StepRunner(self, self.condor.get("env", {}))
        self.context = {
            "github.token": "token",
            "inputs.gpu_priority": "high",
            "inputs.run_id": "12345",
            "secrets.AKLR_CONDOR_SAFE_APIKEY": "apikey",
            "vars.AKLR_CONDOR_POOL": "aklr-mi355x",
            "vars.AKLR_CONDOR_COLLECTOR": "collector.example:9618",
            "vars.AKLR_CONDOR_SECRET_ID": "secret-id",
            "vars.AKLR_CONDOR_CAPACITY": '{"sglang_image": 1}',
            "vars.AKLR_CONDOR_HOURS || '72'": "72",
            "steps.upload.outputs.artifact-url": "https://example.test/artifact",
        }

    def test_is_a_separate_opt_in_workflow_on_dispatch_and_schedule_only(self):
        self.assertEqual(self.condor["name"], "AKLR Condor CI")
        self.assertNotEqual(self.condor["name"], self.ci["name"])
        self.assertEqual(set(self.condor["on"]), {"workflow_dispatch", "schedule"})
        inputs = self.condor["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs["operation"]["options"]), {"submit", "reconcile", "cancel"})
        self.assertEqual(inputs["run_id"]["type"], "string")
        self.assertEqual(inputs["gpu_priority"]["options"], ["medium", "high"])
        for name, job in self.jobs.items():
            with self.subTest(job=name):
                self.assertIn("vars.AKLR_CONDOR_ENABLED == 'true'", job["if"])
                self.assertIn("github.ref == 'refs/heads/main'", job["if"])

    def test_reconciles_every_ten_minutes_away_from_the_hour(self):
        (schedule,) = self.condor["on"]["schedule"]
        minute, *rest = schedule["cron"].split()
        first, step_minutes = re.fullmatch(r"([0-9]+)-59/([0-9]+)", minute).groups()
        minutes = list(range(int(first), 60, int(step_minutes)))
        self.assertEqual(int(step_minutes), 10)
        self.assertEqual(len(minutes), 6)
        self.assertTrue(all(3 <= value <= 57 for value in minutes), minutes)
        self.assertEqual(rest, ["*"] * 4)
        for name in ("reconcile", "capacity"):
            self.assertIn(
                "github.event_name == 'schedule' || inputs.operation == 'reconcile'", self.jobs[name]["if"]
            )

    def test_gpu_work_and_credentials_stay_on_the_condor_runner_group(self):
        self.assertEqual(self.condor["permissions"], {})
        self.assertEqual(self.condor["env"]["AKLR_CONDOR_POOL"], "${{ vars.AKLR_CONDOR_POOL }}")
        self.assertEqual(
            {name: job["permissions"] for name, job in self.jobs.items()},
            {
                "require-code-lint": {"actions": "read"},
                "submit": ADAPTER_PERMISSIONS,
                "cancel": ADAPTER_PERMISSIONS,
                "reconcile": ADAPTER_PERMISSIONS,
                "capacity": {"contents": "read"},
            },
        )
        for name, job in self.jobs.items():
            text = yaml.safe_dump(job)
            with self.subTest(job=name):
                self.assertEqual("secrets." in text, name == "capacity")
                self.assertEqual("github.token" in text, name != "capacity")
                if name != "require-code-lint":
                    self.assertEqual(job["runs-on"], {"group": "aklr-condor-ap"})

    def test_actions_are_pinned_to_commits(self):
        for job in self.jobs.values():
            for workflow_step in job["steps"]:
                if "uses" in workflow_step:
                    self.assertRegex(workflow_step["uses"], r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")

    def test_submits_each_ci_leg_with_its_tests_and_stack_image(self):
        stack = json.loads((ROOT / "stack.json").read_text())
        submit = self.jobs["submit"]
        self.assertEqual(submit["needs"], "require-code-lint")
        self.assertIn("inputs.operation == 'submit'", submit["if"])
        self.assertFalse(submit["strategy"]["fail-fast"])
        legs = {leg["job"]: leg for leg in submit["strategy"]["matrix"]["include"]}
        self.assertEqual(set(legs), set(LEGS))
        matrix_keys = {key for leg in legs.values() for key in leg}
        ci_pass_env = step(self.ci["jobs"]["aiter-test"], "Run unit tests")["env"]["PASS_ENV"]
        for leg, values in legs.items():
            with self.subTest(leg=leg):
                ci_env = self.ci["jobs"][leg]["env"]
                context = dict(
                    self.context, **{f"matrix.{key}": str(values.get(key, "")) for key in matrix_keys}
                )
                result, calls = self.runner.run(step(submit, "Submit"), context)
                self.assertEqual(result.returncode, 0, result.stderr)
                (call,) = calls
                env = call["env"]
                self.assertEqual(call["argv"], [".github/scripts/condor_checks.py", "submit", leg, GPU_TESTS])
                image_key = re.fullmatch(r"\$\{\{ needs\.code-lint\.outputs\.(\w+) \}\}", ci_env["IMAGE"])[1]
                self.assertEqual(env["IMAGE"], stack[image_key])
                self.assertEqual(env["TESTS"], ci_env["TESTS"])
                self.assertEqual(env["TIMEOUT_MINUTES"], str(ci_env["TIMEOUT_MINUTES"]))
                self.assertEqual(env.get("PLUGINS", ""), ci_env.get("PLUGINS", ""))
                baseline = stack["aiter"] if "AKLR_BASELINE_AITER" in ci_env else ""
                self.assertEqual(env.get("AKLR_BASELINE_AITER", ""), baseline)
                self.assertEqual(env["PASS_ENV"], ci_pass_env)
                self.assertEqual(env["VALIDATE"], "true")
                self.assertNotIn("BASE", env)
                self.assertNotIn("MEASURED_BY_BOT", env)
                self.assertEqual(env["AKLR_GPU_PRIORITY"], "high")
                self.assertEqual(env["AKLR_CONDOR_POOL"], "aklr-mi355x")
                self.assertEqual(env["GH_TOKEN"], "token")

    def test_submits_only_when_the_latest_main_push_ci_passed_code_lint_on_the_sha(self):
        runs = "repos/AMD-AGI/AKLR/actions/workflows/ci.yaml/runs"
        jobs = "repos/AMD-AGI/AKLR/actions/runs/{}/jobs"
        passed = {"jobs": [{"name": "code-lint", "conclusion": "success"}]}
        failed = {
            "jobs": [
                {"name": "code-lint", "conclusion": "failure"},
                {"name": "vllm-test", "conclusion": "success"},
            ]
        }
        running = {"jobs": [{"name": "code-lint", "conclusion": None}]}
        # The API lists the newest run first.
        cases = {
            "latest run passed": (
                {
                    runs: {"workflow_runs": [{"id": 2}, {"id": 1}]},
                    jobs.format(2): passed,
                    jobs.format(1): failed,
                },
                True,
            ),
            "latest run failed after an older pass": (
                {
                    runs: {"workflow_runs": [{"id": 2}, {"id": 1}]},
                    jobs.format(2): failed,
                    jobs.format(1): passed,
                },
                False,
            ),
            "latest run still linting": (
                {runs: {"workflow_runs": [{"id": 1}]}, jobs.format(1): running},
                False,
            ),
            "only failed": ({runs: {"workflow_runs": [{"id": 1}]}, jobs.format(1): failed}, False),
            "no run": ({runs: {"workflow_runs": []}}, False),
            "runs API error": ({}, False),
            "jobs API error": ({runs: {"workflow_runs": [{"id": 1}]}}, False),
        }
        require = step(self.jobs["require-code-lint"], "Require")
        for case, (responses, allowed) in cases.items():
            with self.subTest(case=case):
                self.runner.responses.write_text(json.dumps(responses))
                result, calls = self.runner.run(require, self.context)
                self.assertEqual(result.returncode == 0, allowed, result.stdout + result.stderr)
                query = set(calls[0]["argv"][1].split("?")[1].split("&"))
                self.assertLessEqual({"event=push", "branch=main", f"head_sha={SHA}"}, query)
                for call in calls[1:]:
                    path, query = call["argv"][1].split("?")
                    self.assertIn("filter=latest", query.split("&"))
                    self.assertEqual(path, jobs.format(responses[runs]["workflow_runs"][0]["id"]))

    def test_cancel_passes_the_run_id(self):
        cancel = self.jobs["cancel"]
        self.assertIn("inputs.operation == 'cancel'", cancel["if"])
        result, calls = self.runner.run(step(cancel, "Cancel"), self.context)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [call["argv"] for call in calls], [[".github/scripts/condor_checks.py", "cancel", "12345"]]
        )
        self.assertEqual(calls[0]["env"]["GH_TOKEN"], "token")

    def test_reconcile_uploads_staged_results_before_finishing(self):
        reconcile = self.jobs["reconcile"]
        self.assertNotIn("needs", reconcile)
        self.assertFalse(reconcile["concurrency"]["cancel-in-progress"])
        ids = [workflow_step.get("id") for workflow_step in reconcile["steps"]]
        self.assertLess(ids.index("reconcile"), ids.index("upload"))
        self.assertLess(ids.index("upload"), ids.index("finish"))
        steps = {workflow_step.get("id"): workflow_step for workflow_step in reconcile["steps"]}
        self.assertEqual(steps["upload"]["if"], "steps.reconcile.outputs.ready == 'true'")
        self.assertEqual(steps["upload"]["with"]["path"], "${{ runner.temp }}/condor-results/")
        self.assertEqual(steps["finish"]["if"], "steps.reconcile.outputs.ready == 'true'")
        for step_id in ("reconcile", "finish"):
            result, calls = self.runner.run(steps[step_id], self.context)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                [call["argv"] for call in calls], [[".github/scripts/condor_checks.py", step_id]]
            )
            self.assertEqual(calls[0]["env"]["GH_TOKEN"], "token")
        self.assertEqual(calls[0]["env"]["ARTIFACT_URL"], "https://example.test/artifact")

    def test_capacity_runs_beside_reconciliation_with_the_safe_key(self):
        capacity = self.jobs["capacity"]
        self.assertEqual(
            {name: job.get("environment") for name, job in self.jobs.items() if "environment" in job},
            {"capacity": "aklr-condor-capacity"},
        )
        self.assertNotIn("needs", capacity)
        self.assertNotIn("needs", self.jobs["reconcile"])
        self.assertIn("vars.AKLR_CONDOR_CAPACITY != ''", capacity["if"])
        result, calls = self.runner.run(step(capacity, "Keep"), self.context)
        self.assertEqual(result.returncode, 0, result.stderr)
        (call,) = calls
        self.assertEqual(call["argv"], [".github/scripts/condor_pool.py", "--apply"])
        self.assertEqual(call["env"]["USER_APIKEY"], "apikey")
        self.assertEqual(call["env"]["AKLR_CONDOR_HOURS"], "72")
        self.assertEqual(call["env"]["AKLR_CONDOR_CAPACITY"], '{"sglang_image": 1}')
        self.assertNotIn("GH_TOKEN", call["env"])


if __name__ == "__main__":
    unittest.main()
