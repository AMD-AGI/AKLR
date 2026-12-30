"""An experiment runs temporary versions through the one interface and keeps what they wrote."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.worker.result import Result
from scenarios.inference.workers.experiment import worker as experiment_worker
from scenarios.inference.workers.experiment.target import ExperimentTarget
from scenarios.inference.workers.experiment.worker import ExperimentWorker
from scenarios.inference.workers.version import Candidate, Version
from scenarios.inference.workers.workload import NotServedError, WorkloadCli

FIELDS = {
    "id": "expert-load",
    "workload": "m/mi355x/sglang/8k1k",
    "concurrency": 48,
    "question": "Are the experts used evenly?",
}
RECORD = """\
diff --git a/record.py b/record.py
new file mode 100644
--- /dev/null
+++ b/record.py
@@ -0,0 +1,4 @@
+import os
+from pathlib import Path
+Path(os.environ["EXPERIMENT_DIR"], "load.json").write_text(os.environ["LOAD"])
+print("recorded")
"""


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "e2e"},
        {"question": " "},
        {"run": "serve"},
        {"arms": []},
        {"arms": [{"name": "a"}, {"name": "a"}]},
        {"arms": [{"name": "../a"}]},
        {"arms": [{"name": "a", "arguments": {"mem-fraction-static": 0.9}}]},
        {"arms": [{"name": "a", "env": {"A": 1}}]},
        {"arms": [{"name": "a"}, {"name": "b"}], "run": "profile"},
        {"arms": [{"name": "a"}, {"name": "b"}], "run": "accuracy"},
        {"arms": [{"name": "a", "env": {"A": "1"}}], "run": "accuracy"},
        {"arms": [{"name": "a", "packages": {"aklr": "diff"}}]},
        {"arms": [{"name": "a", "packages": {"../sglang": "diff"}}]},
        {"arms": [{"name": "a", "kernels": [".github/k.json"]}]},
        {"windows": {"decode": 64}},
        {"run": "profile", "windows": {"decode": 0}},
        {"run": "profile", "windows": {"sampling": 4}},
        {"repeats": 0},
        {"run": "script"},
        {"script": "record.py"},
        {"run": "script", "script": "../record.py"},
        {"arms": [{"name": "a", "remove": ["../a"]}]},
    ],
)
def test_an_invalid_target_is_refused(changes):
    with pytest.raises(ValueError):
        ExperimentTarget.from_dict({**FIELDS, **changes})


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for command in (
        ["init", "-q"],
        ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "v"],
    ):
        subprocess.run(["git", *command], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout
    Path("prepared").mkdir()
    Path("prepared/state.json").write_text(json.dumps({"version": head.strip(), "rounds": []}))
    return tmp_path


def run(monkeypatch, **changes):
    data = {**FIELDS, **changes}
    monkeypatch.setenv("GROUP_TARGETS", json.dumps([data]))
    assert ExperimentWorker().main(["run"]) == 0
    return Result.load(ExperimentTarget.from_dict(data))


def script_arms(*loads):
    return [{"name": f"load-{load}", "patch": RECORD, "env": {"LOAD": load}} for load in loads]


def test_a_script_runs_in_each_arm_and_its_files_are_kept(job, monkeypatch):
    result = run(monkeypatch, run="script", script="record.py", arms=script_arms("1", "2"))
    assert result.outcome.value == "success"
    assert result.details["arms"]["load-2"]["output"] == "recorded\n"
    files = job / "results/files/expert-load"
    assert [(files / f"load-{load}/load.json").read_text() for load in "12"] == ["1", "2"]
    # The version itself is as it was.
    assert not (job / "record.py").exists()


def test_an_arm_that_does_not_run_is_no_failure_and_keeps_the_ones_before(job, monkeypatch):
    broken = {"name": "broken", "patch": "no diff"}
    result = run(monkeypatch, run="script", script="record.py", arms=[*script_arms("1"), broken])
    assert result.outcome.value == "unmet" and "does not apply" in result.reason
    assert list(result.details["arms"]) == ["load-1"]
    assert (job / "results/files/expert-load/load-1/load.json").is_file()


def test_files_beyond_the_limit_are_named(job, monkeypatch):
    monkeypatch.setattr(experiment_worker, "MAX_FILES_SIZE", 1)
    result = run(monkeypatch, run="script", script="record.py", arms=script_arms("1", "22"))
    assert result.details["files_too_large"] == ["load-22/load.json"]


def test_every_arm_is_measured_in_turns_with_the_first(job, monkeypatch):
    measured = []

    def measure(self, *versions, repeats):
        measured.append([version.settings["env"].get("A") for version in versions])
        return {"tput_per_gpu": {"gain": 0.1, "noise": 0.01, "value": 1.0}}

    monkeypatch.setattr(WorkloadCli, "measure", measure)
    arms = [{"name": "as-is"}, {"name": "b", "env": {"A": "1"}}, {"name": "c", "env": {"A": "2"}}]
    result = run(monkeypatch, arms=arms, repeats=2)
    assert measured == [[None], [None, "1"], [None, "2"]]
    rows = ExperimentWorker().report_details(result.target, result)
    assert [row["Arm"] for row in rows] == ["`as-is`", "`b`", "`c`"]
    assert rows[1]["Throughput per GPU"] == "+10.0%" and rows[1]["P90 interactivity"] == "-"


def test_an_arm_leaves_out_what_the_request_added(job, monkeypatch):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    baseline = json.loads(Path("prepared/state.json").read_text())["version"]
    kernel = Path("aklr/plugins/k.json")
    kernel.parent.mkdir(parents=True)
    kernel.write_text("{}")
    subprocess.run([*git, "add", kernel], check=True)
    subprocess.run([*git, "commit", "-qm", "round"], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout
    state = {"version": head.strip(), "rounds": [{"commit": baseline}]}
    Path("prepared/state.json").write_text(json.dumps(state))
    script = "--- /dev/null\n+++ b/look.py\n@@ -0,0 +1,2 @@\n+import os\n+print(os.path.exists('aklr/plugins/k.json'))\n"
    arms = [{"name": "as-is", "patch": script}, {"name": "without", "patch": script, "remove": [str(kernel)]}]
    result = run(monkeypatch, run="script", script="look.py", arms=arms)
    assert [arm["output"] for arm in result.details["arms"].values()] == ["True\n", "False\n"]


def name_kernel(path):
    """Save the kernel of an ended run as prepare.py does for the arms that name it."""
    state = json.loads(Path("prepared/state.json").read_text())
    Path("prepared/state.json").write_text(json.dumps({**state, "candidates": [{"run": 5, "path": path}]}))
    return Candidate(5, path)


def test_an_arm_runs_with_its_arguments_and_the_kernels_of_ended_runs(job, monkeypatch):
    kernel = name_kernel("aklr/plugins/k.json")
    measured = []

    def measure(self, *versions, repeats, confirm=()):
        measured.append((versions[-1].settings["arguments"], versions[-1].kernels, list(confirm)))
        return {}

    monkeypatch.setattr(WorkloadCli, "measure", measure)
    new = {"name": "new", "kernels": [kernel.path], "arguments": {"mem-fraction-static": "0.9"}}
    assert run(monkeypatch, arms=[{"name": "as-is"}, new]).outcome.value == "success"
    # The measurement is invalid unless AKLR serves the arm's kernels.
    assert measured == [({}, (), []), ({"mem-fraction-static": "0.9"}, (kernel,), [kernel])]


def test_a_kernel_that_is_not_served_is_the_experiment_s_own_fault(job, monkeypatch):
    kernel = name_kernel("aklr/plugins/k.json")

    def measure(self, *versions, repeats, confirm=()):
        if confirm:
            raise NotServedError([kernel.path])
        return {}

    monkeypatch.setattr(WorkloadCli, "measure", measure)
    result = run(monkeypatch, arms=[{"name": "as-is"}, {"name": "new", "kernels": [kernel.path]}])
    assert result.outcome.value == "unmet" and "not served" in result.reason
    assert list(result.details["arms"]) == ["as-is"]


def test_a_profile_captures_the_steps_that_the_target_asks_for(job, monkeypatch):
    asked = []
    monkeypatch.setattr(WorkloadCli, "profile", lambda self, version, windows: asked.append(windows))
    run(monkeypatch, run="profile", windows={"decode": 64})
    run(monkeypatch, run="profile")
    assert asked == [{"decode": 64}, None]


def test_the_accuracy_is_that_of_the_arm_s_code(job, monkeypatch):
    subprocess.run(["git", "worktree", "add", "-q", "--detach", "version", "HEAD"], check=True)
    served = []

    def accuracy(self, version):
        served.append(Path("version/record.py").is_file())
        return "pass"

    monkeypatch.setattr(WorkloadCli, "accuracy", accuracy)
    result = run(monkeypatch, run="accuracy", arms=[{"name": "patched", "patch": RECORD}])
    assert served == [True] and result.details["arms"] == {"patched": {"accuracy": "pass"}}


def test_a_version_runs_a_patched_copy_of_an_installed_package(job, monkeypatch):
    site = job / "site"
    (site / "engine/sub").mkdir(parents=True)
    (site / "engine/__init__.py").write_text("x = 1\n")
    (site / "engine/sub/kept.py").write_text("y = 1\n")
    monkeypatch.syspath_prepend(site)
    patch = "--- a/engine/__init__.py\n+++ b/engine/__init__.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    head = json.loads(Path("prepared/state.json").read_text())["version"]
    file = Version(head).with_packages({"engine": patch}).create(job / "created")
    copy = file.parent / json.loads(file.read_text())["packages"]["engine"]
    assert (copy / "__init__.py").read_text() == "x = 2\n"
    # Only what the patch changes is copied, and the installed package is as it was.
    assert (copy / "sub/kept.py").is_symlink() and not (copy / "__init__.py").is_symlink()
    assert (site / "engine/__init__.py").read_text() == "x = 1\n"
    refused = {
        "not below engine/": {"engine": patch.replace("engine/", "other/")},
        "does not apply": {"engine": "no diff"},
        "no package missing_engine": {"missing_engine": patch},
    }
    for number, (message, packages) in enumerate(refused.items()):
        with pytest.raises(experiment_worker.StepError, match=message):
            Version(head).with_packages(packages).create(job / f"refused-{number}")
