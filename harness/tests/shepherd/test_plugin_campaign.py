import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.result import Result
from scenarios.inference import plugin_check, workload_cli
from scenarios.inference.plugin_scenario import PluginScenario
from scenarios.inference.plugin_target import PluginTarget
from scenarios.inference.workload_cli import WorkloadCli

FIELDS = {
    "id": "plugin-moe",
    "workload": "m/mi355x/sglang/8k1k",
    "concurrency": 48,
    "hotspot": {"id": "moe", "call_site": "moe.py:120 forward"},
}
OP = "aklr/plugins/sglang/layers/moe_gate"
SCHEMA = "moe_gate/impls/flydsl/moe_gate_n8/0a.json"
EMPTY_SCHEMA = '{"contract_id": "moe_gate@1.0", "kernel": {"sources": []}, "workloads": [{"axes": {"m": 8}}]}'


@pytest.mark.parametrize("changes", [{"hotspot": {}}, {"language": "hip"}, {"id": "e2e"}])
def test_an_invalid_target_is_refused(changes):
    with pytest.raises(ValueError):
        PluginTarget.from_dict({**FIELDS, **changes})


@pytest.fixture
def job(monkeypatch, tmp_path):
    """A job with the version checked out and an agent's change that adds an op."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("GITHUB_RUN_ID", "9")
    version = tmp_path / "version"
    (version / "aklr/plugins/sglang/layers").mkdir(parents=True)
    (version / "aklr/plugins/sglang/layers/__init__.py").touch()
    (version / "aklr/plugins/aiter/other").mkdir(parents=True)
    (version / "aklr/plugins/aiter/other/contract.py").touch()

    def git(*arguments):
        command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments]
        return subprocess.run(command, cwd=version, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "version")
    (version / OP).mkdir()
    (version / OP / "contract.py").write_text("contract\n")
    git("add", ".")
    Path("plugin").mkdir()
    Path("plugin/plugin.patch").write_text(git("diff", "--cached"))
    git("reset", "-q", "--hard")
    return tmp_path


def run(monkeypatch, exported, failing=None, baseline_findings=("not_faster",), skipped=None, **changes):
    """Run the worker, whose workload exports the given schemas. Returns the saved result.

    Each validation of the baseline has the next of the findings. None is one that ends without a report.
    """
    remaining_findings = list(baseline_findings)
    commands = []
    run_program = subprocess.run

    def run_validation(command, **options):
        if "validate" not in command:
            return run_program(command, **options)
        commands.append("baseline")
        kernel = json.loads(Path("version", command[-1]).read_text())["kernel"]["sources"][0]["content"]
        assert '"moe_gate@1.0"' in kernel
        finding = remaining_findings.pop(0)
        if finding is None:
            return subprocess.CompletedProcess(command, 7)
        report = Path(command[command.index("--out") + 1])
        report.mkdir(parents=True)
        bench = {
            "findings": [{"code": "no_qualifying_workload", "detail": "none was faster"}],
            "demotions": [{"code": finding, "detail": "got FileStore"}],
            "skipped_schemas": skipped or {},
        }
        (report / "report.json").write_text(json.dumps({"validators": [bench]}))

    monkeypatch.setattr(plugin_check.subprocess, "run", run_validation)

    def run_in_version(name, *command):
        commands.append(name)
        if name == "hook tests":
            Path("tested").write_text("\n".join(command))
        if name == failing:
            raise plugin_check.StepError(f"{name} failed")
        if name == "export":
            for path in exported:
                file = Path(command[command.index("--to") + 1], path)
                file.parent.mkdir(parents=True)
                file.write_text(EMPTY_SCHEMA)

    for module in (plugin_check, workload_cli):
        monkeypatch.setattr(module, "run_in_version", run_in_version)

    def export_calls(self, version, directory):
        commands.append("workload")
        self.calls = {"fallbacks": [{"contract": "moe_gate@1.0", "reason": "out_of_contract"}]}

    monkeypatch.setattr(WorkloadCli, "export_calls", export_calls)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps([{**FIELDS, **changes}]))
    code = PluginScenario().main(["run"])
    return code, json.loads(Path("results/plugin-moe.json").read_text()), commands


def test_an_interface_that_the_workload_calls_is_kept_with_its_schemas(job, monkeypatch):
    Path("version/aklr.egg-info").touch()
    code, result, commands = run(monkeypatch, [SCHEMA, "other/impls/flydsl/x/1.json"])
    assert code == 0 and result["outcome"] == "success"
    assert commands == ["hook tests", "workload", "export", "export check", "baseline"]
    assert result["details"]["schemas"] == {f"{OP.rsplit('/', 1)[0]}/{SCHEMA}": [{"m": 8}]}
    patch = Path("results/commit.patch").read_text()
    assert "contract.py" in patch and "0a.json" in patch and "1.json" not in patch
    assert "egg-info" not in patch


def test_a_fix_of_an_interface_counts_with_the_schema_it_has(job, monkeypatch):
    existing = Path("version", OP, "impls/flydsl/moe_gate_n8/committed.json")
    existing.parent.mkdir(parents=True)
    existing.write_text(EMPTY_SCHEMA)
    _, result, _ = run(monkeypatch, [SCHEMA])
    assert result["outcome"] == "success" and list(result["details"]["schemas"]) == [
        str(existing.relative_to("version"))
    ]
    assert [file.name for file in existing.parent.iterdir()] == ["committed.json"]


@pytest.mark.parametrize("finding", ["candidate_raised", "platform_fault"])
def test_an_interface_whose_baseline_cannot_run_is_not_kept(job, monkeypatch, finding):
    code, result, _ = run(monkeypatch, [SCHEMA], baseline_findings=[finding] * 2)
    assert code == 0 and result["outcome"] == "unmet" and "FileStore" in result["reason"]
    assert not Path("results/commit.patch").exists()


def test_a_fault_of_the_machine_does_not_refuse_an_interface(job, monkeypatch):
    _, result, commands = run(monkeypatch, [SCHEMA], baseline_findings=["platform_fault", "not_faster"])
    assert result["outcome"] == "success" and commands.count("baseline") == 2


def test_a_validation_that_skips_the_schema_or_reports_nothing_keeps_no_interface(job, monkeypatch):
    findings = [None, "not_faster"]
    _, result, _ = run(monkeypatch, [SCHEMA], baseline_findings=findings, skipped={"s": "needs MI400"})
    assert result["outcome"] == "unmet" and "needs MI400" in result["reason"]


def test_an_interface_that_the_workload_does_not_call_is_not_kept(job, monkeypatch):
    code, result, _ = run(monkeypatch, ["other/impls/flydsl/x/1.json"])
    assert code == 0 and result["outcome"] == "unmet"
    # The next try has to know where the calls went.
    assert "out_of_contract" in Path("results/calls.json").read_text()
    assert "no call reached" in result["reason"] and not Path("results/commit.patch").exists()


def test_a_failed_hook_test_ends_before_the_workload(job, monkeypatch):
    code, result, commands = run(monkeypatch, [], failing="hook tests")
    assert code == 0 and result["outcome"] == "unmet" and commands == ["hook tests"]


def test_an_agent_that_wrote_nothing_is_no_failure_of_the_run(job, monkeypatch):
    Path("plugin/plugin.patch").unlink()
    code, result, commands = run(monkeypatch, [])
    assert code == 0 and result["outcome"] == "unmet" and commands == []


def test_an_agent_that_found_no_place_for_an_interface_is_heard(job, monkeypatch):
    Path("plugin/plugin.patch").write_text("")
    Path("plugin/report.md").write_text("aiter does not route the function")
    code, result, commands = run(monkeypatch, [])
    assert code == 0 and result["outcome"] == "unmet" and commands == []
    assert "agent_report.md" in result["reason"]
    assert "does not route" in Path("results/agent_report.md").read_text()


def change_patch(path):
    """Add a file to the agent's patch."""
    with open("plugin/plugin.patch", "a") as patch:
        patch.write(f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n")
        patch.write("@@ -0,0 +1 @@\n+x\n")


@pytest.mark.parametrize("path", ["measured/settings.json", "aklr/core/x.py", "tests/conftest.py"])
def test_a_change_outside_the_plugins_is_refused_before_anything_runs(job, monkeypatch, path):
    change_patch(path)
    code, result, commands = run(monkeypatch, [SCHEMA])
    assert code == 0 and result["outcome"] == "unmet" and commands == []
    assert path in result["reason"] and not Path("results/commit.patch").exists()


def test_the_tests_of_the_interface_run_with_the_engine_s_own(job, monkeypatch):
    change_patch("tests/plugins/sglang/test_moe_gate_route.py")
    change_patch("tests/plugins/sglang/moe_gate_cases.py")
    run(monkeypatch, [SCHEMA])
    tests = [name for name in Path("tested").read_text().splitlines() if name.endswith(".py")]
    assert tests == ["tests/plugins/sglang/test_hook.py", "tests/plugins/sglang/test_moe_gate_route.py"]


def test_the_report_names_the_schemas_for_the_kernel_work(job, monkeypatch):
    run(monkeypatch, [SCHEMA])
    target = PluginTarget.from_dict(FIELDS)
    columns = PluginScenario().report_columns(target, Result.load(target))
    assert SCHEMA in columns["Schemas without a kernel"]
