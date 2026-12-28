"""The whole campaign of one target, with stand-ins for the commands it runs and without a sandbox."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from scenarios.kernel import kernel_campaign, kernel_validator, sandbox, schema_file
from scenarios.kernel.kernel_campaign import CampaignError, KernelCampaign
from scenarios.kernel.kernel_target import KernelTarget
from scenarios.kernel.measurement import measure_kernels
from scenarios.kernel.sandbox import Sandbox

# Stands in for `python`. Behaviour comes from the files in $FAKE, and every command is noted there.
FAKE_PYTHON = r"""#!{python}
import json, os, shutil, subprocess, sys
from pathlib import Path
fake, arguments = Path(os.environ["FAKE"]), sys.argv[1:]
with open(fake / "commands", "a") as log:
    log.write(" ".join(Path(argument).name for argument in arguments[:4]) + "\n")
if "prepare" in arguments:
    run = Path(arguments[arguments.index("--run-dir") + 1])
    schema = Path(arguments[arguments.index("--schema-file") + 1])
    (fake / "prepared").write_text(str(schema) + "\n" + schema.read_text())
    (run / "workspace/forge_experiments/kernelforge").mkdir(parents=True)
    (run / "workspace/kernel.py").write_text("best")
    if "--starting-kernel" in arguments:
        shutil.copytree(arguments[arguments.index("--starting-kernel") + 1], run / "workspace", dirs_exist_ok=True)
    identity = ["-c", "user.name=a", "-c", "user.email=a@b"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "best"]):
        subprocess.run(["git", "-C", run / "workspace", *identity, *command], check=True)
    for name in ("forge_loop.sh", "forge_loop_resume.sh"):
        (run / name).write_text('#!/bin/sh\nexec python loop ' + name + ' ' + str(run / "workspace") + '\n')
        (run / name).chmod(0o755)
    if (fake / "refuses_start").exists():
        sys.exit("AKLR does not pass the starting kernel on every workload")
elif arguments[0] == "loop":
    workspace = Path(arguments[2])
    experiments = workspace / "forge_experiments"
    (experiments / "run.json").write_text("{{}}")
    sessions = json.loads((fake / "sessions").read_text())
    session = sessions.pop(0)
    (fake / "sessions").write_text(json.dumps(sessions))
    with open(experiments / "kernelforge/rounds.jsonl", "a") as rounds:
        for speedup in session["rounds"]:
            rounds.write(json.dumps({{"commit": "HEAD", "kept": bool(speedup), "mean_case_speedup": speedup or None}}) + "\n")
            cases = [{{"speedup": speedup}}]
            (experiments / "dashboard.json").write_text(json.dumps({{"cases": cases}}))
    if "brings_in" in session:
        (fake / session["brings_in"]).touch()
    if session.get("is_cut_off"):
        (workspace / "kernel.py").write_text("unfinished")
    if session.get("waits_for_stop"):
        import time
        while not (workspace / ".stop").exists():
            time.sleep(0.01)
    (experiments / "run_state.json").write_text(json.dumps({{"termination_reason": session["ends"]}}))
elif "forge-finalize" in arguments and Path(arguments[arguments.index("--workspace") + 1], "kernel.py").read_text() == "unfinished":
    sys.exit("the workspace has uncommitted changes")
elif "forge-finalize" in arguments and "forge-finalize" not in (fake / "failing").read_text():
    Path(arguments[arguments.index("--workspace") + 1], "forge_experiments/finalize.md").write_text("reviewed")
elif "--stress" in arguments and (fake / "is_racy").exists():
    sys.exit("stress: FAIL")
elif "--stress" in arguments and (fake / "is_broken").exists():
    sys.exit("no GPU")
elif "publish" in arguments:
    (fake / "published_from").write_text(arguments[-1])
    path = Path((fake / "path").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((fake / "published").read_text())
    print(f"published: {{path}}")
elif "validate" in arguments:
    out = Path(arguments[arguments.index("--out") + 1])
    out.mkdir()
    paths = [argument for argument in arguments if argument.startswith("aklr/plugins/")]
    findings = json.loads((fake / "findings").read_text())
    point = {{"axes": {{"m": 1}}, "accuracy": (fake / "accuracy").read_text(), "speedup": 1.2}}
    bench = {{"name": "bench", "status": "passed", "detail": "", "findings": findings, "records": []}}
    bench["evaluations"] = {{path: {{"m=1": point}} for path in paths}}
    if "--base" in arguments:
        # As AKLR does it: only a kernel that the base has measurements of is an incumbent.
        committed = subprocess.run(["git", "grep", "-l", "accuracy", arguments[arguments.index("--base") + 1]],
                                   capture_output=True, text=True).stdout
        versus = "incumbent" if committed else "baseline"
        bench["records"] = [{{"schema_path": paths[0], "workload": {{"axes": {{"m": 1}}}}, "versus": versus,
                              "comparison": {{"speedup": 1.1}}}}]
    (out / "report.json").write_text(json.dumps({{"validators": [bench]}}))
    for path in paths if (fake / "is_measured").exists() else []:
        measured = out / "schemas" / path
        measured.parent.mkdir(parents=True, exist_ok=True)
        measured.write_text('{{"accuracy": "measured"}}')
elif any(name in arguments for name in (fake / "failing").read_text().split()):
    sys.exit(1)
"""


WORKLOADS = [{"axes": {"m": 1}}, {"axes": {"m": 512}}]
KERNEL = json.dumps({"name": "gemm", "workloads": WORKLOADS, "kernel": {"sources": ["kernel.py"]}})


class OpenSandbox(Sandbox):
    """Confines nothing, as the stand-ins note their commands outside of it. test_kernel_sandbox.py tests the real one."""

    def start(self, command, can_change_code=True, **options):
        return subprocess.Popen([*map(str, command)], cwd=self.clone, env=self.env, **options)


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    """Builds the campaign of a target whose loop has the given sessions."""
    schema = tmp_path / "repo/aklr/plugins/aiter/gemm/impls/flydsl/gemm/0a.json"
    schema.parent.mkdir(parents=True)
    schema.write_text(json.dumps({"name": "gemm", "workloads": WORKLOADS, "kernel": {"sources": []}}))
    (tmp_path / "repo/stack.json").write_text("{}")
    subprocess.run("git init -q && git -c user.name=a -c user.email=a@b commit -q --allow-empty -m a", shell=True,
                   cwd=tmp_path / "repo", check=True)  # fmt: skip
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text(FAKE_PYTHON.format(python=sys.executable))
    (fake / "python").chmod(0o755)
    (fake / "claude").write_text(
        '#!/bin/sh\necho "claude $*" | head -1 >> "$FAKE/commands"\n'
        # As root, which the jobs run as.
        'case "$IS_SANDBOX $*" in " "*--dangerously-skip-permissions*) exit 1 ;; esac\n'
        'case "$*" in *"Change the kernel"*) cp ../starting_kernel/kernel.py "$FAKE/given" && echo repaired > ../starting_kernel/kernel.py\n'
        '[ -e "$FAKE/is_beyond_repair" ] || rm -f "$FAKE/refuses_start" "$FAKE/is_racy" ;; esac\n'
    )
    (fake / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", str(fake), prepend=":")
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("SHEPHERD_EARLIER_CHECKPOINTS", str(tmp_path / "earlier/checkpoints"))
    monkeypatch.chdir(tmp_path)
    for module in (kernel_campaign, kernel_validator):
        monkeypatch.setattr(module, "Sandbox", OpenSandbox)
        monkeypatch.setattr(module, "WORK_DIRECTORY", tmp_path / "work")
    monkeypatch.setattr(kernel_campaign, "CODE", tmp_path / "repo")
    monkeypatch.setattr(schema_file, "CODE", tmp_path / "repo")
    monkeypatch.setattr(sandbox, "CODE", tmp_path / "repo")
    monkeypatch.setattr(kernel_campaign, "POLL_SECONDS", 0.01)
    # A machine without a time limit, but for the tests of one.
    monkeypatch.setattr(kernel_campaign, "LOOP_HOURS_PER_RUN", 24)

    def build(
        *sessions,
        accuracy="passed",
        failing="",
        path=None,
        published=KERNEL,
        is_measured=True,
        findings=(),
        **fields,
    ):
        (fake / "is_measured").unlink(missing_ok=True)
        if is_measured:
            (fake / "is_measured").touch()
        (fake / "sessions").write_text(json.dumps(sessions))
        (fake / "accuracy").write_text(accuracy)
        (fake / "failing").write_text(failing)
        (fake / "path").write_text(path or "aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json")
        (fake / "published").write_text(published)
        (fake / "commands").write_text("")
        (fake / "findings").write_text(json.dumps(findings))
        target = KernelTarget(**{"id": "a", "schema": str(schema.relative_to(tmp_path / "repo")), **fields})
        return KernelCampaign(target, [0], "http://127.0.0.1:1")

    build.commands = lambda: (fake / "commands").read_text()
    build.schema = schema
    return build


SERVED = {
    "name": "gemm",
    "workloads": [{**workload, "accuracy": "passed", "speedup": 1.3} for workload in WORKLOADS],
    "kernel": {
        "author": "someone",
        "entry_point": "kernel.py::run",
        "language": "flydsl",
        "requires": {"flydsl": ">=0.1"},
        "sources": [
            {"path": "kernel.py", "content": "from .tiles import tiles"},
            {"path": "tiles.py", "content": "tiles = 1"},
        ],
        "targets": [{"arch": "gfx950"}],
    },
}


def without_measurements(schema):
    return {**schema, "workloads": WORKLOADS}


def test_a_loop_without_directions_left_delivers_the_validated_kernel(campaign, tmp_path):
    result = campaign({"rounds": [0, 1.3], "ends": "directions_exhausted"}).run()
    assert result.outcome == "success"
    kernel = "aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json"
    point = {
        "kernel": kernel,
        "axes": {"m": 1},
        "accuracy": "passed",
        "speedup": 1.2,
        "microseconds": None,
        "over_served": None,
    }
    assert result.details["points"] == [point] and result.details["delivered"] == kernel
    assert (
        tmp_path / "results/kernels/aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json"
    ).read_text() == KERNEL
    # Dispatch serves no kernel without its measurements.
    measured = tmp_path / "results/measured/aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json"
    assert measured.read_text() == '{"accuracy": "measured"}'
    assert (tmp_path / "results/logs/a/finalize.md").read_text() == "reviewed"
    commands = campaign.commands()
    steps = [
        "claude -p reply ok",
        "prepare",
        "driver.py --stress",
        "prepare",
        "loop",
        "forge-ablate",
        "forge-finalize",
        "prepare",
        "driver.py --stress",
        "forge-distill",
        "publish",
        "validate",
    ]
    position = 0
    for step in steps:
        position = commands.index(step, position) + 1
    assert (tmp_path / "results/checkpoints/a.data").is_file()


def test_the_time_limit_leaves_the_goal_of_maximize_open(campaign):
    result = campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    assert result.outcome == "unmet" and result.reason == "the time limit was reached"


@pytest.mark.parametrize("speedup, outcome", [(1.1, "success"), (1.25, "unmet")])
def test_a_reached_speedup_stops_the_loop_and_the_validation_decides(campaign, speedup, outcome):
    session = {"rounds": [1.3], "waits_for_stop": True, "ends": "force_stop"}
    assert campaign(session, speedup=speedup).run().outcome == outcome


def test_no_faster_kernel_stops_without_a_review(campaign):
    result = campaign({"rounds": [0], "ends": "directions_exhausted"}).run()
    assert result.outcome == "unmet" and "forge-finalize" not in campaign.commands()


def test_a_rejected_kernel_is_not_delivered(campaign, tmp_path):
    result = campaign({"rounds": [1.3], "ends": "directions_exhausted"}, accuracy="failed").run()
    assert result.outcome == "unmet" and "rejected" in result.reason
    assert not (tmp_path / "results/kernels").exists() and not (tmp_path / "results/measured").exists()


def test_a_kernel_without_its_measurements_is_not_delivered(campaign, tmp_path):
    with pytest.raises(CampaignError, match="measured"):
        campaign({"rounds": [1.3], "ends": "directions_exhausted"}, is_measured=False).run()
    assert not (tmp_path / "results/kernels").exists()


def test_a_crashed_loop_is_resumed(campaign):
    crash = {"rounds": [], "ends": None}
    assert campaign(crash, {"rounds": [1.3], "ends": "directions_exhausted"}).run().outcome == "success"
    assert "loop forge_loop_resume.sh" in campaign.commands()


def test_a_loop_that_crashes_twice_without_a_round_is_given_up(campaign):
    crash = {"rounds": [], "ends": None}
    with pytest.raises(CampaignError, match="crashed twice"):
        campaign(crash, crash).run()


def test_a_kernel_whose_review_delivered_nothing_is_formatted_and_delivered(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    assert campaign(session, failing="forge-finalize").run().outcome == "success"
    after = campaign.commands().split("forge-finalize", 1)[1]
    assert after.index("ruff format") < after.index("prepare") < after.index("publish")


def test_a_retry_after_the_loop_repeats_only_the_later_steps(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    with pytest.raises(CampaignError, match="publish"):
        campaign(session, path="aklr/plugins/aiter/other/impls/flydsl/gemm/1b.json").run()
    assert campaign().run().outcome == "success"
    assert campaign.commands().count("prepare") == 1 and "loop forge_loop" not in campaign.commands()


def test_a_later_run_resumes_the_saved_state_unless_the_schema_changed(campaign, monkeypatch, tmp_path):
    campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    (tmp_path / "earlier").mkdir()
    (tmp_path / "results/checkpoints").rename(tmp_path / "earlier/checkpoints")
    monkeypatch.setenv("GITHUB_RUN_ID", "8")
    session = {"rounds": [1.4], "ends": "directions_exhausted"}
    # The first run used up the time limit, so a person granted more.
    assert campaign(session, hours=20).run().outcome == "success"
    assert campaign.commands().count("prepare") == 1 and "loop forge_loop_resume.sh" in campaign.commands()

    shutil.rmtree(tmp_path / "results")
    (tmp_path / "repo/stack.json").write_text('{"aiter": "new"}')
    assert campaign(session).run().outcome == "success"
    assert "loop forge_loop.sh" in campaign.commands()


def test_a_campaign_saved_before_schemas_could_have_a_kernel_is_still_resumed(campaign):
    task = {"name": "gemm", "workloads": WORKLOADS, "kernel": {"sources": []}}
    saved = b"\0".join([json.dumps(task).encode(), b"{}", b"flydsl", b""])
    assert campaign()._fingerprint() == hashlib.sha256(saved).hexdigest()


def test_a_later_run_of_the_same_request_gets_no_new_time_limit(campaign, monkeypatch, tmp_path):
    campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    state = tmp_path / "results/checkpoints/a.json"
    state.write_text(json.dumps({**json.loads(state.read_text()), "hours_used": 11.8}))
    monkeypatch.setenv("GITHUB_RUN_ID", "8")
    # Also not when Shepherd changed the target, even if the work then starts over.
    for fields in ({}, {"speedup": 1.1}, {"points": [{"m": 1}]}, {"backend": "triton"}):
        result = campaign(**fields).run()
        assert result.reason.startswith("the time limit was reached")
        assert "loop" not in campaign.commands()


def test_more_hours_from_a_person_continue_the_loop_where_it_ended(campaign, tmp_path):
    campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    state = tmp_path / "results/checkpoints/a.json"
    state.write_text(json.dumps({**json.loads(state.read_text()), "hours_used": 12}))
    session = {"rounds": [1.4], "ends": "directions_exhausted"}
    assert campaign(session, hours=20).run().outcome == "success"
    assert "loop forge_loop_resume.sh" in campaign.commands()


def test_a_loop_that_ends_for_the_machine_is_continued_by_a_later_run(campaign, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel_campaign, "LOOP_HOURS_PER_RUN", 5)
    result = campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    assert result.outcome == "interrupted" and "forge-finalize" not in campaign.commands()
    (tmp_path / "earlier").mkdir()
    (tmp_path / "results/checkpoints").rename(tmp_path / "earlier/checkpoints")
    monkeypatch.setenv("GITHUB_RUN_ID", "8")
    assert campaign({"rounds": [1.4], "ends": "directions_exhausted"}).run().outcome == "success"
    assert "loop forge_loop_resume.sh" in campaign.commands()


def test_the_last_hours_of_the_target_are_no_interruption(campaign, monkeypatch):
    monkeypatch.setattr(kernel_campaign, "LOOP_HOURS_PER_RUN", 5)
    result = campaign({"rounds": [1.3], "ends": "budget_exhausted"}, hours=4).run()
    assert result.reason == "the time limit was reached"


def test_a_loop_that_outlasts_its_time_limit_is_ended(campaign, monkeypatch):
    monkeypatch.setattr(kernel_campaign, "LOOP_GRACE_HOURS", -12 + 0.5 / 3600)
    endless = {"rounds": [], "waits_for_stop": True, "ends": None}
    with pytest.raises(CampaignError, match="crashed twice"):
        campaign(endless, endless).run()


def test_a_round_that_was_cut_off_does_not_reach_the_review(campaign):
    session = {"rounds": [1.3], "is_cut_off": True, "ends": "budget_exhausted"}
    assert campaign(session).run().details["points"]


def test_an_unfinished_line_of_the_rounds_is_skipped(campaign):
    started = campaign()
    rounds = started.experiments / "kernelforge/rounds.jsonl"
    started.agent.prepare()
    rounds.parent.mkdir(parents=True)
    rounds.write_text('{"kept": true}\n{"kept": fal')
    assert started._rounds() == [{"kept": True}]


@pytest.mark.parametrize("path", ["harness/start", "harness/start/kernel.py"])
def test_the_starting_kernel_is_read_from_the_code_under_work(campaign, path):
    started = campaign(starting_kernel=path)
    started.agent.prepare()
    with pytest.raises(CampaignError, match="no starting kernel"):
        started._copy_start()
    started.agent.write(started.agent.clone / "harness/start/kernel.py", "start")
    assert started._copy_start() == {"kernel.py": "start"}


def test_a_schema_without_a_kernel_starts_from_the_kernel_of_another_file(campaign):
    other = campaign.schema.parent.with_name("small") / "2c.json"
    other.parent.mkdir()
    other.write_text(json.dumps(SERVED))
    started = campaign(starting_kernel="aklr/plugins/aiter/gemm/impls/flydsl/small/2c.json")
    assert sorted(started._copy_start()) == ["kernel.py", "tiles.py"]


def test_a_kernel_file_that_changes_the_schema_is_refused(campaign, tmp_path):
    changed = json.dumps({**json.loads(KERNEL), "workloads": []})
    with pytest.raises(CampaignError, match="changes the schema"):
        campaign({"rounds": [1.3], "ends": "directions_exhausted"}, published=changed).run()
    assert not (tmp_path / "results/kernels").exists()


def test_a_target_with_points_prepares_and_delivers_only_these(campaign, tmp_path):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    small = {**json.loads(KERNEL), "workloads": WORKLOADS[:1]}
    fields = {"points": [{"m": 1}], "published": json.dumps(small)}
    started = campaign(session, **fields)
    assert started.run().outcome == "success"
    path, text = (tmp_path / "bin/prepared").read_text().split("\n", 1)
    # AKLR refuses a schema that is not formatted as it writes them.
    assert text == schema_file.schema_text({**small, "kernel": {"sources": []}})
    # Outside the clone, where `aklr export check` would reject it, at the path that tells forge_task the plugin.
    assert path.endswith("/aklr/plugins/aiter/gemm/impls/flydsl/gemm/0a.json")
    assert not Path(path).is_relative_to(started.agent.clone)

    shutil.rmtree(tmp_path / "results")
    with pytest.raises(CampaignError, match="changes the schema"):
        campaign(session, points=[{"m": 1}]).run()


def test_a_path_outside_the_schemas_folder_is_not_published(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    with pytest.raises(CampaignError, match="publish"):
        campaign(session, path="aklr/plugins/aiter/other/impls/flydsl/gemm/1b.json").run()


@pytest.mark.parametrize("problem", ["refuses_start", "is_racy"])
def test_a_wrong_starting_kernel_is_repaired_before_the_loop(campaign, problem):
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted"})
    fake = Path(started.agent.env["FAKE"])
    (fake / problem).touch()
    assert started.run().outcome == "success"
    before, after = campaign.commands().split("claude -p Change the kernel", 1)
    assert "prepare" in before and "loop" not in before
    assert after.index("prepare") < after.index("driver.py --stress") < after.index("loop")
    # The one that forge_task wrote, as this target names none.
    assert (fake / "given").read_text() == "best"
    assert (started.workspace / "kernel.py").read_text() == "repaired\n"


@pytest.mark.parametrize("problem", ["refuses_start", "is_racy"])
def test_a_kernel_that_the_loop_made_wrong_is_repaired_and_delivered_as_it_was_checked(campaign, problem):
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted", "brings_in": problem})
    assert started.run().outcome == "success"
    after = campaign.commands().split("claude -p Change the kernel", 1)[1]
    assert after.index("prepare") < after.index("driver.py --stress") < after.index("publish")
    task = Path((Path(started.agent.env["FAKE"]) / "published_from").read_text())
    assert (task / "workspace/kernel.py").read_text() == "repaired\n"
    # The agent can change what decides in its own directory.
    assert not task.is_relative_to(started.agent.directory)


def test_a_kernel_beyond_repair_is_not_delivered(campaign, tmp_path):
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted", "brings_in": "is_racy"})
    (Path(started.agent.env["FAKE"]) / "is_beyond_repair").touch()
    with pytest.raises(CampaignError, match="still wrong"):
        started.run()
    assert not (tmp_path / "results/kernels").exists()


def test_a_check_that_could_not_run_starts_no_repair(campaign):
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted", "brings_in": "is_broken"})
    with pytest.raises(CampaignError, match="stress testing failed"):
        started.run()
    assert "Change the kernel" not in campaign.commands()


def test_a_schema_with_a_kernel_starts_from_that_kernel(campaign):
    campaign.schema.write_text(json.dumps(SERVED))
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted"})
    assert started.run().outcome == "success"
    prepared = json.loads((Path(started.agent.env["FAKE"]) / "prepared").read_text().split("\n", 1)[1])
    assert list(prepared["kernel"]) == ["language", "targets", "entry_point", "sources"]
    # What describes the served kernel or was measured on it does not hold for the new one.
    assert prepared["workloads"] == WORKLOADS
    assert prepared["kernel"] == {
        "entry_point": "kernel.py::run",
        "language": "flydsl",
        "sources": [],
        "targets": [{"arch": "gfx950"}],
    }
    start = started.agent.directory / "starting_kernel"
    assert {file.name: file.read_text() for file in start.iterdir()} == {
        "kernel.py": "from .tiles import tiles",
        "tiles.py": "tiles = 1",
    }


@pytest.mark.parametrize("is_measured", [True, False])
def test_a_new_kernel_is_compared_with_the_served_one(campaign, is_measured):
    campaign.schema.write_text(json.dumps(SERVED if is_measured else without_measurements(SERVED)))
    started = campaign({"rounds": [1.3], "ends": "directions_exhausted"})
    result = started.run()
    assert result.details["points"][0]["speedup"] == 1.2
    # `aklr validate` knows no incumbent without a measurement: a missing one is made first.
    assert campaign.commands().count("aklr validate") == (1 if is_measured else 2)
    if not is_measured:
        assert result.details["points"][0]["over_served"] == 1.1


def test_a_changed_served_kernel_starts_the_work_over(campaign):
    campaign.schema.write_text(json.dumps(SERVED))
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    campaign(session).run()
    changed = json.loads(json.dumps(SERVED))
    changed["kernel"]["sources"][1]["content"] = "tiles = 2"
    campaign.schema.write_text(json.dumps(changed))
    campaign(session).run()
    assert "loop forge_loop.sh" in campaign.commands()


def finding(code, path=None):
    return {"code": code, "schema_path": path, "detail": f"about {code}"}


def test_a_platform_fault_is_a_failure_of_the_target(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    with pytest.raises(CampaignError, match="about platform_fault"):
        campaign(session, findings=[finding("platform_fault")]).run()


def test_a_rejection_names_its_reason(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    result = campaign(session, findings=[finding("no_qualifying_workload")]).run()
    assert result.outcome == "unmet"
    assert "rejected the kernel: no_qualifying_workload: about" in result.reason


def measure(campaign, tmp_path, **options):
    files = [f"aklr/plugins/aiter/gemm/impls/flydsl/gemm/{name}.json" for name in ("0a", "2c")]
    for file in files:
        (tmp_path / "repo" / file).write_text(json.dumps(without_measurements(SERVED)))
    findings = [finding(code, files[1]) for code in options.pop("rejected_for", [])]
    campaign(findings=findings, **options)
    return files, measure_kernels(KernelTarget(id="m", measure=files), [0])


def test_a_measurement_runs_only_the_validation(campaign, tmp_path):
    files, result = measure(campaign, tmp_path)
    assert result.outcome == "success"
    assert [point["kernel"] for point in result.details["points"]] == files
    assert campaign.commands().splitlines() == ["-m aklr validate --out"]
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


def test_the_agent_sees_no_private_variable(campaign, monkeypatch):
    for name in ("GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "MODEL_API_KEY", "INPUT_X"):
        monkeypatch.setenv(name, "secret")
    started = campaign()
    validator = started.validator.sandbox
    assert "secret" not in started.agent.env.values() and "secret" not in validator.env.values()
    assert not [name for name in validator.env if name.startswith("ANTHROPIC")]
