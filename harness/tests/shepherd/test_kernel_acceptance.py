"""What the Worker does before and after the agents: the directory it prepares, and how it judges what they left."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from scenarios.kernel.workers.kernel import acceptance, gpu, sandbox, schema_file, workspace
from scenarios.kernel.workers.kernel import validator as kernel_validator
from scenarios.kernel.workers.kernel.acceptance import accept_kernel
from scenarios.kernel.workers.kernel.measurement import measure_kernels
from scenarios.kernel.workers.kernel.sandbox import Sandbox
from scenarios.kernel.workers.kernel.target import KernelTarget
from scenarios.kernel.workers.kernel.validator import CampaignError

# Stands in for `python`. A kernel's source is a line such as "speed 1.3", with "wrong" or "racy" behind it.
FAKE_PYTHON = r"""#!{python}
import json, os, subprocess, sys
from pathlib import Path
fake, arguments = Path(os.environ["FAKE"]), sys.argv[1:]
with open(fake / "commands", "a") as log:
    log.write(" ".join(Path(argument).name for argument in arguments) + "\n")
name = Path(arguments[0]).name
def source(text):
    return next((s["content"] for s in json.loads(text)["kernel"]["sources"] if s["path"] == "kernel.py"), "")
if name == "write_schema.py":
    schema = json.loads(Path(arguments[1]).read_text())
    kernel = Path(arguments[3], "kernel.py").read_text()
    if "invalid" in kernel:
        sys.exit("SyntaxError: invalid syntax")
    schema["kernel"]["sources"] = [{{"path": "kernel.py", "content": kernel}}]
    if (fake / "changes_schema").exists():
        schema["name"] = "other"
    path = Path(arguments[2], "impls/flydsl/gemm", f"{{abs(hash(kernel)) % 10**9}}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema))
    print(path)
elif name == "stress.py":
    print("stress: FAIL, hangs" if "racy" in source(Path(arguments[1]).read_text()) else "stress: PASS")
elif "validate" in arguments:
    out = Path(arguments[arguments.index("--out") + 1])
    out.mkdir()
    paths = [argument for argument in arguments if argument.startswith("aklr/plugins/")]
    is_judged = "audit,bench" in arguments
    findings = [] if "--validators" in arguments else json.loads((fake / "findings").read_text())
    if is_judged and (fake / "platform_faults").exists():
        findings = [{{"code": "platform_fault", "schema_path": None, "detail": "the GPU is gone"}}]
    evaluations, records = {{}}, []
    for path in paths:
        kernel = source(Path(path).read_text())
        speed = float(kernel.split()[1]) if kernel.startswith("speed") else 1.2
        base = None
        if "--base" in arguments:
            base_ref = arguments[arguments.index("--base") + 1]
            files = subprocess.run(["git", "grep", "-l", '"accuracy"', base_ref, "--", "aklr/plugins"],
                                   capture_output=True, text=True).stdout.split()
            base = next((subprocess.run(["git", "show", file], capture_output=True, text=True).stdout
                         for file in files if Path(file.partition(":")[2]).exists()), None)
        evaluations[path] = {{}}
        for workload in json.loads(Path(path).read_text())["workloads"]:
            point = {{"axes": workload["axes"], "accuracy": "failed" if "wrong" in kernel or "crashing" in kernel else "passed",
                      "speedup": speed, "microseconds": 100 / speed}}
            evaluations[path][str(workload["axes"])] = point
            if point["accuracy"] == "failed":
                records.append({{"schema_path": path, "workload": {{"axes": workload["axes"]}}, "versus": "baseline",
                                 "comparison": None, "verdict": "numeric_mismatch" if "wrong" in kernel else "task_crashed"}})
            own = [100 / speed] * 7
            if base:
                other = source(base)
                other = float(other.split()[1]) if other.startswith("speed") else 1.1
                # Measurements of equal kernels fall on both sides.
                others = [100 / other * (1 + 0.004 * (-1) ** trial) for trial in range(7)]
                comparison = {{"candidate_ms": own, "opponent_ms": others, "speedup": speed / other}}
                records.append({{"schema_path": path, "workload": {{"axes": workload["axes"]}}, "versus": "incumbent",
                                 "comparison": comparison}})
    bench = {{"name": "bench", "status": "passed", "detail": "", "findings": findings, "records": records,
              "evaluations": evaluations}}
    (out / "report.json").write_text(json.dumps({{"validators": [bench]}}))
    for path in paths if (fake / "is_measured").exists() else []:
        measured = out / "schemas" / path
        measured.parent.mkdir(parents=True, exist_ok=True)
        schema = json.loads(Path(path).read_text())
        schema["workloads"] = [{{**workload, "accuracy": "passed", "speedup": 1.1}} for workload in schema["workloads"]]
        measured.write_text(json.dumps(schema))
"""

WORKLOADS = [{"axes": {"m": 1}}, {"axes": {"m": 512}}]


class OpenSandbox(Sandbox):
    """Confines nothing, as the stand-in notes its commands outside of it. test_kernel_sandbox.py tests the real one."""

    def command(self, command, can_change_code=True, can_use_gpu=False):
        return [*map(str, command)]


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    """Builds a target, and plays its agents: `work` leaves a kernel in the directory that was prepared for them."""
    schema = tmp_path / "repo/aklr/plugins/aiter/gemm/impls/flydsl/gemm/0a.json"
    schema.parent.mkdir(parents=True)
    schema.write_text(json.dumps({"name": "gemm", "workloads": WORKLOADS, "kernel": {"sources": []}}))
    (tmp_path / "repo/stack.json").write_text("{}")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text(FAKE_PYTHON.format(python=sys.executable))
    (fake / "python").chmod(0o755)
    (fake / "is_measured").touch()
    monkeypatch.setenv("PATH", str(fake), prepend=":")
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("SHEPHERD_EARLIER_CHECKPOINTS", str(tmp_path / "earlier/checkpoints"))
    # The GPUs of the machine that runs the tests may be busy.
    monkeypatch.setenv("GPULOCK_KFD", str(tmp_path / "none"))
    for name in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{name}_NAME", "a")
        monkeypatch.setenv(f"{name}_EMAIL", "a@b")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernel_validator, "Sandbox", OpenSandbox)
    monkeypatch.setattr(kernel_validator, "WORK_DIRECTORY", tmp_path / "work")
    monkeypatch.setattr(gpu, "LOCKS", tmp_path / "gpus")
    for module in (workspace, schema_file, sandbox):
        monkeypatch.setattr(module, "CODE", tmp_path / "repo")

    def build(findings=(), **fields):
        git = "git init -q && git add -A && git commit -q --allow-empty -m a"
        subprocess.run(git, shell=True, cwd=tmp_path / "repo", check=True)
        (fake / "commands").write_text("")
        (fake / "findings").write_text(json.dumps(findings))
        return KernelTarget(**{"id": "a", "schema": str(schema.relative_to(tmp_path / "repo")), **fields})

    def work(target, kernel=None, ending="exhausted", hours=1.0):
        directory = acceptance.CAMPAIGN / target.id
        subprocess.run(["rm", "-rf", acceptance.CAMPAIGN], check=True)
        workspace.prepare(acceptance.CAMPAIGN, [target])
        (acceptance.CAMPAIGN / "started_at").write_text("0")
        (acceptance.CAMPAIGN / "ended_at").write_text(str(hours * 3600))
        if kernel:
            (directory / "best/kernel.py").write_text(kernel)
            (directory / "notes.md").write_text(f"tried {kernel}")
        if ending:
            (directory / "ending.txt").write_text(ending + "\n")
        return directory

    def in_later_run():
        """What GitHub does between two runs."""
        (tmp_path / "earlier").mkdir()
        (tmp_path / "results/checkpoints").rename(tmp_path / "earlier/checkpoints")

    build.commands = lambda: (fake / "commands").read_text()
    build.work, build.in_later_run, build.schema, build.fake = work, in_later_run, schema, fake
    return build


SERVED = {
    "name": "gemm",
    "workloads": [
        {**workload, "accuracy": "passed", "speedup": 1.1, "microseconds": 9} for workload in WORKLOADS
    ],
    "kernel": {
        "author": "someone",
        "entry_point": "kernel.py::run",
        "language": "flydsl",
        "requires": {"flydsl": ">=0.1"},
        "sources": [
            {"path": "kernel.py", "content": "speed 1.1"},
            {"path": "tiles.py", "content": "tiles = 1"},
        ],
        "targets": [{"arch": "gfx950"}],
    },
}


def without_measurements(schema):
    return {**schema, "workloads": WORKLOADS}


def test_the_best_kernel_of_the_agents_is_delivered(campaign, tmp_path):
    target = campaign()
    campaign.work(target, "speed 1.3")
    result = accept_kernel(target)
    assert (result.outcome, result.reason) == ("success", "no direction left to try")
    path = result.details["delivered"]
    kernel = json.loads((tmp_path / "results/kernels" / path).read_text())
    assert (
        kernel["kernel"]["sources"][0]["content"] == "speed 1.3" and "accuracy" not in kernel["workloads"][0]
    )
    assert "accuracy" in json.loads((tmp_path / "results/measured" / path).read_text())["workloads"][0]


def test_the_agents_find_the_task_and_the_kernel_to_start_from(campaign):
    campaign.schema.write_text(json.dumps(SERVED))
    target = campaign(speedup=1.5, hours=3)
    directory = campaign.work(target)
    task = json.loads((directory / "task.json").read_text())
    assert (task["goal"], task["hours_left"]) == ("every Point at least 1.5x as fast as AKLR's baseline", 3)
    assert task["op"] == "aklr/plugins/aiter/gemm" and not task["is_continued"]
    assert {file.name for file in (directory / "best").iterdir()} == {"kernel.py", "tiles.py"}
    schema = json.loads((directory / "schema.json").read_text())
    assert schema["workloads"] == WORKLOADS and schema["kernel"]["sources"] == []


def test_only_targets_with_a_kernel_to_write_get_a_directory(tmp_path):
    targets = [
        KernelTarget(id="a", simulate="success"),
        KernelTarget(id="b", measure=["aklr/plugins/a.json"]),
    ]
    workspace.prepare(tmp_path / "campaign", targets)
    assert not (tmp_path / "campaign").exists()


@pytest.mark.parametrize("speedup, outcome", [(1.2, "success"), (1.4, "unmet")])
def test_a_goal_counts_as_the_validation_measured_it(campaign, speedup, outcome):
    target = campaign(speedup=speedup)
    campaign.work(target, "speed 1.3", "goal")
    assert accept_kernel(target).outcome == outcome


@pytest.mark.parametrize(
    "kernel, reason",
    [
        ("speed 1.3 wrong", "not accurate"),
        ("speed 1.3 racy", "stress: FAIL, hangs"),
        ("invalid", "AKLR cannot take it as a kernel: SyntaxError"),
    ],
)
def test_a_kernel_that_is_wrong_is_not_delivered(campaign, tmp_path, kernel, reason):
    target = campaign()
    campaign.work(target, kernel)
    result = accept_kernel(target)
    assert result.outcome == "unmet" and reason in result.reason
    assert not (tmp_path / "results/kernels").exists()


def test_a_kernel_no_better_than_the_start_takes_no_gpu(campaign):
    campaign.schema.write_text(json.dumps(SERVED))
    target = campaign()
    campaign.work(target)
    result = accept_kernel(target)
    assert result.outcome == "unmet" and "no kernel was better" in result.reason
    assert campaign.commands() == ""


def test_a_later_run_continues_with_what_the_agents_left(campaign):
    target = campaign(hours=3)
    campaign.work(target, "speed 1.3", ending=None)
    assert accept_kernel(target).outcome == "interrupted" and campaign.commands() == ""
    campaign.in_later_run()
    directory = campaign.work(target)
    assert (directory / "best/kernel.py").read_text() == "speed 1.3"
    assert (directory / "notes.md").read_text() == "tried speed 1.3"
    task = json.loads((directory / "task.json").read_text())
    assert (task["hours_left"], task["is_continued"]) == (2.0, True)


def test_the_time_limit_counts_over_all_runs_and_ends_with_a_validation(campaign):
    target = campaign(hours=2)
    campaign.work(target, "speed 1.3", ending=None)
    assert accept_kernel(target).outcome == "interrupted"
    campaign.in_later_run()
    campaign.work(target, ending=None)
    result = accept_kernel(target)
    assert (result.outcome, result.reason) == ("unmet", "the time limit was reached")
    assert result.details["delivered"]


def test_a_changed_stack_starts_the_work_over(campaign, tmp_path):
    target = campaign()
    campaign.work(target, "speed 1.3", ending=None)
    accept_kernel(target)
    campaign.in_later_run()
    (tmp_path / "repo/stack.json").write_text('{"aiter": "new"}')
    assert not list((campaign.work(target) / "best").iterdir())


def test_a_job_of_the_agents_that_left_nothing_is_a_failure(campaign):
    with pytest.raises(CampaignError, match="left nothing"):
        accept_kernel(campaign())


def test_a_link_that_an_agent_left_is_not_read(campaign, tmp_path):
    (tmp_path / "secret.py").write_text("secret")
    target = campaign()
    directory = campaign.work(target)
    (directory / "best/kernel.py").symlink_to(tmp_path / "secret.py")
    assert "no kernel was better" in accept_kernel(target).reason


@pytest.mark.parametrize("is_measured", [True, False])
def test_a_new_kernel_is_validated_against_the_served_one(campaign, is_measured):
    campaign.schema.write_text(json.dumps(SERVED if is_measured else without_measurements(SERVED)))
    target = campaign()
    campaign.work(target, "speed 1.3")
    result = accept_kernel(target)
    assert result.outcome == "success"
    # The base holds only the served kernel, so that the new one is compared with it.
    assert [round(point["over_served"], 2) for point in result.details["points"]] == [1.18, 1.18]
    # `aklr validate` knows no incumbent without a measurement: a missing one is made first.
    assert ("measuring_the_served_kernel" in campaign.commands()) is not is_measured


@pytest.mark.parametrize("path", ["harness/start", "harness/start/kernel.py", "harness/start/other.py"])
def test_a_kernel_of_the_repository_can_be_the_start(campaign, tmp_path, path):
    directory = tmp_path / "repo/harness/start"
    directory.mkdir(parents=True)
    for name in ("kernel.py", "other.py"):
        (directory / name).write_text("speed 1.1")
    prepared = campaign.work(campaign(starting_kernel=path))
    assert (prepared / "best/kernel.py").read_text() == "speed 1.1"


def test_a_target_with_points_writes_a_kernel_for_only_these(campaign):
    target = campaign(points=[{"m": 1}])
    campaign.work(target, "speed 1.2")
    assert [point["axes"] for point in accept_kernel(target).details["points"]] == [{"m": 1}]


def finding(code, path=None):
    return {"code": code, "schema_path": path, "detail": f"about {code}"}


def test_a_platform_fault_is_a_failure_of_the_target(campaign):
    target = campaign(findings=[finding("platform_fault")])
    campaign.work(target, "speed 1.3")
    with pytest.raises(CampaignError, match="about platform_fault"):
        accept_kernel(target)


def test_a_rejection_names_its_reason(campaign):
    target = campaign(findings=[finding("no_qualifying_workload")])
    campaign.work(target, "speed 1.3")
    result = accept_kernel(target)
    assert result.outcome == "unmet"
    assert "rejected the kernel: no_qualifying_workload: about" in result.reason


def measure(campaign, tmp_path, **options):
    files = [f"aklr/plugins/aiter/gemm/impls/flydsl/gemm/{name}.json" for name in ("0a", "2c")]
    for file in files:
        (tmp_path / "repo" / file).write_text(json.dumps(without_measurements(SERVED)))
    findings = [finding(code, files[1]) for code in options.pop("rejected_for", [])]
    campaign(findings=findings, **options)
    return files, measure_kernels(KernelTarget(id="m", measure=files))


def test_a_measurement_runs_only_the_validation(campaign, tmp_path):
    files, result = measure(campaign, tmp_path)
    assert result.outcome == "success"
    assert [point["kernel"] for point in result.details["points"]] == [files[0]] * 2 + [files[1]] * 2
    assert campaign.commands().splitlines() == ["-m aklr validate --out measuring 0a.json 2c.json"]
    assert all((tmp_path / "results/measured" / file).is_file() for file in files)
    assert not (tmp_path / "results/kernels").exists()


def test_a_rejected_kernel_is_a_normal_result_of_a_measurement(campaign, tmp_path):
    files, result = measure(campaign, tmp_path, rejected_for=["no_qualifying_workload"])
    assert result.outcome == "success" and result.reason == "AKLR accepted 1 of 2 kernels"
    assert result.details["rejections"] == {files[1]: "no_qualifying_workload: about no_qualifying_workload"}
    measured = tmp_path / "results/measured"
    assert (measured / files[0]).is_file() and not (measured / files[1]).exists()


def test_a_platform_fault_leaves_the_other_measurements(campaign, tmp_path):
    files, result = measure(campaign, tmp_path, rejected_for=["platform_fault"])
    assert result.outcome == "failure" and files[1] in result.details["rejections"]
    assert (tmp_path / "results/measured" / files[0]).is_file()


def test_a_kernel_sees_no_private_variable(campaign, monkeypatch):
    for name in ("GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "MODEL_API_KEY", "INPUT_X"):
        monkeypatch.setenv(name, "secret")
    assert "secret" not in kernel_validator.KernelValidator(campaign()).sandbox.env.values()
