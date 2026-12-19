import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/runtime/campaign_io.py"
RESULT = SCRIPT.parents[1] / "pod/result.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"
DELIVERED = SCHEMA.replace("abc.json", "0123456789abcdef.json")


def run(*args, code=0):
    completed = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )
    assert completed.returncode == code, completed.stderr
    return completed.stdout


def spec(tmp_path, **more):
    value = {
        "id": "c77",
        "issue": "5",
        "goal": "Goal: 1.2x on every Point",
        "deadline": "2027-01-15T00:00:00Z",
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 1.5,
        "model": "claude-opus-5-5",
        **more,
    }
    (tmp_path / "spec.json").write_text(json.dumps(value))
    return tmp_path / "spec.json"


def schema_json(sources=()):
    workloads = [{"axes": {"m": m}, "speedup": 2.0, "microseconds": 9.0} for m in (1, 2, 512)]
    inline = [{"path": name, "content": "# kernel\n"} for name in sources]
    return json.dumps({"kernel": {"language": "flydsl", "sources": inline}, "workloads": workloads})


def clone(tmp_path, sources=(), schema=SCHEMA):
    root = tmp_path / "clone"
    (root / schema).parent.mkdir(parents=True)
    (root / schema).write_text(schema_json(sources))
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root, git, head_sha(git)


def head_sha(git):
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def commit(root, git, added=(), removed=()):
    for path in added:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(schema_json(["kernel.py"]) if path.endswith(".json") else "changed\n")
    for path in removed:
        (root / path).unlink()
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "change"], check=True)
    return head_sha(git)


def test_schema_file_keeps_every_workload_and_writes_target_points(tmp_path):
    root, *_ = clone(tmp_path)
    points = [{"m": 1}, {"m": 2}]
    path = Path(
        run(
            "schema", spec(tmp_path, target={"schema": SCHEMA, "points": points}), root, tmp_path / "t"
        ).strip()
    )
    assert path == tmp_path / "t" / SCHEMA and root not in path.parents
    assert json.loads(path.read_text())["workloads"] == [{"axes": {"m": m}} for m in (1, 2, 512)]
    assert json.loads((tmp_path / "t/points.json").read_text()) == points
    run("schema", spec(tmp_path), root, tmp_path / "all")
    assert not (tmp_path / "all/points.json").exists()
    unknown = [{"m": 3}]
    run("schema", spec(tmp_path, target={"schema": SCHEMA, "points": unknown}), root, tmp_path / "u")
    assert json.loads((tmp_path / "u/points.json").read_text()) == unknown
    run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "v", code=2)


def test_schema_file_keeps_the_plugin_path_of_any_plugin(tmp_path):
    schema = "aklr/plugins/vllm/models/kimi_k3/mla_front/impls/flydsl/kimi_k3_mla_front/e74c478bc2c668ec.json"
    root = tmp_path / "clone"
    (root / schema).parent.mkdir(parents=True)
    (root / schema).write_text(json.dumps({"kernel": {"sources": []}, "workloads": [{"axes": {"m": 1}}]}))
    path = Path(run("schema", spec(tmp_path, target={"schema": schema}), root, tmp_path / "t").strip())
    assert path == tmp_path / "t" / schema
    assert json.loads(path.read_text())["workloads"] == [{"axes": {"m": 1}}]


@pytest.mark.parametrize(
    ("slot_minutes", "elapsed_seconds", "loop_hours", "deadline_minutes", "printed"),
    [
        (300, 0, 4, 0, (4.0, 240, 280)),
        (330, 0, 5.5, 0, (4.75, 285, 310)),
        (300, 0, 2, 0, (2.0, 120, 280)),
        (150, 0, 4, 0, (1.75, 105, 130)),
        (150, 2700, 4, 0, (1.0, 60, 85)),
        (150, 2760, 4, 0, "no-time"),
        (30, 0, 2, 0, "no-time"),
        (300, 0, 4, 200, (2.58, 155, 180)),
        (300, 0, 4, 104, "no-time"),
        (100, 0, 0, 0, (0.0, 0, 80)),
        (300, 0, 0, 44, "no-time"),
    ],
    ids=[
        "whole-pod",
        "pod-minutes-as-loop-hours",
        "loop-hours-ceiling",
        "shared-slot",
        "one-hour",
        "below-one-hour",
        "no-time",
        "request-deadline",
        "request-deadline-too-close",
        "finalization-only",
        "finalization-only-too-close",
    ],
)
def test_budget_prints_the_loops_hours_and_deadline_and_the_agents_deadline(
    slot_minutes, elapsed_seconds, loop_hours, deadline_minutes, printed
):
    now = 1_000_000
    deadline = now + deadline_minutes * 60 if deadline_minutes else 0
    output = run("budget", slot_minutes, elapsed_seconds, loop_hours, deadline, now).strip()
    if printed == "no-time":
        assert output == printed
        return
    hours, loop_minutes, agent_minutes = printed
    assert output.split() == [str(hours), str(now + loop_minutes * 60), str(now + agent_minutes * 60)]


def test_reoptimization_starts_from_schema_kernel(tmp_path):
    root, *_ = clone(tmp_path, sources=["kernel.py"])
    run("schema", spec(tmp_path), root, tmp_path / "new", code=2)
    path = Path(run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "t").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "t/starting_kernel/kernel.py").read_text() == "# kernel\n"


def test_env_prints_spec_as_shell_assignments(tmp_path):
    assert run("env", spec(tmp_path)).splitlines() == [
        "ID=c77",
        "GOAL='Goal: 1.2x on every Point'",
        "DEADLINE_UNIX=1799971200",
        "MAX_ROUNDS=0",
        "ROOFLINE_TARGET=0",
        "BACKEND=flydsl",
        "MODE=new",
        "LOOP_HOURS=1.5",
        "MODEL=claude-opus-5-5",
        f"SCHEMA_PATH={SCHEMA}",
        "NAME=name",
    ]
    legacy = run("env", spec(tmp_path, goal=None, deadline=None, max_rounds=3, roofline_target=1, resume={}))
    assert {"GOAL=''", "DEADLINE_UNIX=0", "MAX_ROUNDS=3", "ROOFLINE_TARGET=1.0", "RESUME=1"} <= set(
        legacy.splitlines()
    )
    assert not any(
        line.startswith("REACH=")
        for line in run("env", spec(tmp_path, goal="Goal: Reach at least 1.2x over aiter")).splitlines()
    )


@pytest.mark.parametrize(
    "more",
    [
        {"deadline": "2027-01-15T00:00:00"},
        {"deadline": 5},
        {"goal": 5},
        {"max_rounds": -1},
        {"max_rounds": True},
        {"roofline_target": 1.01},
        {"roofline_target": True},
        {"id": "../c77"},
    ],
    ids=lambda value: repr(value),
)
def test_env_refuses_a_malformed_request_budget(tmp_path, more):
    assert run("env", spec(tmp_path, **more), code=2) == ""


def test_result_reports_reached_stage(tmp_path):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "task/workspace/forge_experiments").mkdir(parents=True)

    def read_result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    def write_stages(*stage_exit_codes):
        lines = [json.dumps({"stage": name, "exit_code": code}) for name, code in stage_exit_codes]
        (run_dir / "stages.jsonl").write_text("\n".join(lines))

    assert read_result()["stage"] == "started"
    write_stages(("prepare", 1))
    assert read_result()["stage"] == "started"
    write_stages(("prepare", 0), ("agent", 0))
    (run_dir / "task/baseline.json").write_text('{"m=1": 9.0}')
    (run_dir / "report.md").write_text("all Points 3x faster")
    assert (read_result()["stage"], read_result()["baseline"]) == ("prepare", {"m=1": 9.0})
    (run_dir / "task/forge_loop.log").write_text("round 1 kept\n")
    assert read_result()["stage"] == "prepare"
    write_loop_state(run_dir, "paused", "force_stop")
    assert read_result()["stage"] == "loop"
    (run_dir / "validation.json").write_text(json.dumps({"points": [{"axes": {"m": 1}}], "problems": []}))
    assert read_result()["validation"] == {"points": [{"axes": {"m": 1}}], "problems": []}
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    delivered = read_result()
    assert (delivered["stage"], delivered["commits"]) == ("finalize", 1)
    head = head_sha(git)
    assert delivered["head"] == head
    assert delivered["changed_files"] == [str(Path(SCHEMA).with_name("kernel.py"))]
    write_stages(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 0), ("stress", 0))
    (run_dir / "stress.log").write_text("stress: FAIL\n")
    assert read_result()["stage"] == "finalize"
    (run_dir / "stress.log").write_text("...\nstress: PASS\n")
    assert read_result()["stage"] == "validated"
    write_stages(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 1), ("stress", 0))
    assert (read_result()["stage"], read_result()["checks"]["validate"]) == ("finalize", 1)


def write_loop_state(run_dir, status, reason=""):
    state = run_dir / "task/workspace/forge_experiments/run_state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"session_status": status, "termination_reason": reason, "iteration": 4}))
    (run_dir / "loop.json").write_text('{"exit_code": 0}')


def test_result_reports_stop_reason_and_knowledge_commit(tmp_path):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "stages.jsonl").write_text(json.dumps({"stage": "prepare", "exit_code": 0}))
    (run_dir / "task/forge_loop.log").write_text("round 4: no gain\n")

    def read_result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    assert read_result()["ended"] is None
    write_loop_state(run_dir, "paused", "directions_exhausted")
    assert read_result()["ended"] == "directions_exhausted"
    assert read_result()["loop"] == {
        "session_status": "paused",
        "termination_reason": "directions_exhausted",
        "iteration": 4,
    }
    (run_dir / "ended").write_text("hours")
    assert read_result()["ended"] == "directions_exhausted"
    page = root / "harness/skills/kernel-optimization-book/flydsl/split_k.md"
    page.parent.mkdir(parents=True)
    page.write_text("split-K pays below m=64\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "knowledge"], check=True)
    knowledge_result = read_result()
    head = head_sha(git)
    assert (knowledge_result["stage"], knowledge_result["knowledge_commit"]) == ("loop", head)
    assert knowledge_result["changed_files"] == ["harness/skills/kernel-optimization-book/flydsl/split_k.md"]
    assert knowledge_result["issue"] == "5"
    assert "goal" not in knowledge_result
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    rejected = read_result()
    assert (rejected["stage"], rejected["knowledge_commit"]) == ("finalize", head)


@pytest.mark.parametrize(
    ("state", "ended"),
    [
        (None, None),
        (("running", ""), "crashed"),
        (("interrupted", "stale_running_session_reconciled"), "crashed"),
        (("paused", "budget_exhausted"), "budget_exhausted"),
        (("paused", "round_budget_exhausted"), "round_budget_exhausted"),
        (("paused", "force_stop"), "force_stop"),
        (("paused", "roofline_target_met"), "roofline_target_met"),
        (("paused", "directions_exhausted"), "directions_exhausted"),
        (("paused", "round_cap_reached"), "round_cap_reached"),
        (("completed", "gate_met"), "gate_met"),
        (("paused", "device_contended"), "crashed"),
        (("paused", "orchestration_failed"), "crashed"),
        (("paused", "a reason of a later KernelForge"), "crashed"),
    ],
    ids=lambda value: str(value),
)
def test_loop_ending_is_kernelforges_terminal_state(tmp_path, state, ended):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "task/forge_loop.log").write_text("round 3\n")
    steps = [{"stage": "prepare", "exit_code": 0}, {"stage": "agent", "exit_code": 0}]
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    if state:
        write_loop_state(run_dir, *state)
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == ended


def test_unreadable_loop_state_is_a_crash(tmp_path):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    state = run_dir / "task/workspace/forge_experiments/run_state.json"
    state.parent.mkdir(parents=True)
    (run_dir / "loop.json").write_text('{"exit_code": 0}')
    state.write_text('{"session_status": "pau')
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == "crashed"
    state.write_text('["paused"]')
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == "crashed"


def load_result_module():
    module_spec = importlib.util.spec_from_file_location("campaign_pod_result", RESULT)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("stages", "ended", "failure"),
    [
        (["prepare", "agent", "end"], "budget_exhausted", None),
        (["clone", "prepare", "baseline-stress", "agent", "end"], "directions_exhausted", None),
        (["end"], "directions_exhausted", "prepare"),
        (["prepare", "end"], "directions_exhausted", "agent"),
        (["agent", "end"], "directions_exhausted", "prepare"),
        (["agent", "prepare", "end"], "directions_exhausted", "prepare"),
        (["prepare", "agent", "agent", "end"], "directions_exhausted", "end"),
        (["prepare", "agent", "end", "end"], "directions_exhausted", "end"),
        (["prepare", "agent", "end", "verify-clone"], "directions_exhausted", "end"),
        (["prepare", "agent", "end"], "bogus", "loop"),
        (["prepare", "agent", "end"], None, "loop"),
        (["prepare", "agent", "end"], "crashed", "loop"),
    ],
    ids=lambda value: str(value),
)
def test_only_a_whole_campaign_succeeds(stages, ended, failure):
    steps = [{"stage": stage, "exit_code": 0} for stage in stages]
    expected = None if failure is None else {"stage": failure, "code": None}
    assert load_result_module().find_failure(steps, ended) == expected


def bench_record(m, schema=DELIVERED):
    return {
        "schema_path": schema,
        "workload": {"axes": {"m": m}},
        "verdict": "passed",
        "is_demoted": False,
        "versus": "baseline",
        "versus_name": "aiter",
        "threshold": "hard_entry",
        "comparison": {"candidate_ms": [0.006], "opponent_ms": [0.009], "ratio": 1.4, "speedup": 1.4},
        "kernel_hash": "abc",
        "trace_trials": [],
    }


def validation_report(head, base, measured=(1, 2, 512), findings=(), schema=DELIVERED):
    evaluations = {
        f"m={m}": {"axes": {"m": m}, "accuracy": "passed", "speedup": 1.5, "microseconds": 6.0}
        for m in measured
    }
    return {
        "head_sha": head,
        "base_sha": base,
        "bench_paths": [schema],
        "validators": [
            {"name": "audit", "status": "passed", "detail": "", "findings": [], "elapsed_secs": 1.0},
            {
                "name": "bench",
                "status": "failed" if findings else "passed",
                "detail": "",
                "findings": list(findings),
                "elapsed_secs": 9.0,
                "records": [bench_record(m, schema) for m in measured],
                "evaluations": {schema: evaluations} if measured else {},
            },
        ],
    }


def summarize(tmp_path, root, base, head, report, code=0, **more):
    report_dir = tmp_path / "validation"
    report_dir.mkdir()
    if report is not None:
        text = report if isinstance(report, str) else json.dumps(report(head, base))
        (report_dir / "report.json").write_text(text)
    return json.loads(run("validation", spec(tmp_path, **more), report_dir, root, base, code=code))


def check_validation(tmp_path, report, code=0, added=(DELIVERED,), removed=(), **more):
    root, git, base = clone(tmp_path)
    head = commit(root, git, added, removed)
    return summarize(tmp_path, root, base, head, report, code, **more)


def test_validation_summarizes_every_point_of_the_schema(tmp_path):
    rows = [{"kind": "performance", "metric": "speedup", "op": "at_least", "value": 1.05}]
    summary = check_validation(tmp_path, validation_report, rows=rows)
    assert summary["problems"] == [] and summary["missing_points"] == []
    assert "gate" not in summary
    assert summary["schema_path"] == DELIVERED
    assert summary["validators"] == {"audit": "passed", "bench": "passed"}
    assert [point["axes"] for point in summary["points"]] == [{"m": 1}, {"m": 2}, {"m": 512}]
    assert summary["points"][2] == {
        "axes": {"m": 512},
        "verdict": "passed",
        "accuracy": "passed",
        "speedup": 1.5,
        "microseconds": 6.0,
        "versus": "baseline aiter",
        "opponent": "baseline",
        "ratio": 1.4,
        "direct_speedup": 1.4,
        "opponent_ms": 0.009,
        "candidate_ms": 0.006,
    }


@pytest.mark.parametrize("opponent", ["baseline", "incumbent"])
def test_validation_keeps_same_pass_medians_even_without_stored_incumbent_latency(tmp_path, opponent):
    def report(head, base):
        report = validation_report(head, base)
        bench = report["validators"][1]
        for record in bench["records"]:
            record.update(versus=opponent, versus_name=SCHEMA if opponent == "incumbent" else "aiter")
            record["comparison"].update(candidate_ms=[1, 1, 1], opponent_ms=[0.55, 1.375, 1.76], speedup=1.1)
        for evaluation in bench["evaluations"][DELIVERED].values():
            evaluation["microseconds"] = None if opponent == "incumbent" else 1000
        return report

    summary = check_validation(tmp_path, report, mode="reoptimize")
    assert not summary["missing_points"]
    assert [(p["opponent_ms"], p["candidate_ms"]) for p in summary["points"]] == [(1.375, 1)] * 3
    score = "comparison" if opponent == "incumbent" else "provider"
    assert summary["scored"][score]["geomean"] == pytest.approx(1.1)


@pytest.mark.parametrize("readings", [[], [0], [float("nan")], [1, 2]])
def test_incumbent_needs_valid_paired_timings(tmp_path, readings):
    def report(head, base):
        report = validation_report(head, base)
        bench = report["validators"][1]
        last_evaluation(bench)["microseconds"] = None
        bench["records"][2]["versus"] = "incumbent"
        bench["records"][2]["comparison"]["candidate_ms"] = readings
        return report

    assert check_validation(tmp_path, report, code=1)["missing_points"] == [{"m": 512}]


@pytest.mark.parametrize(
    ("report", "problem"),
    [
        (None, "no report.json"),
        ('{"head_sha": ', "no report.json"),
        ("[]", "no report.json"),
        (lambda head, base: validation_report("c" * 40, base), "not of HEAD"),
        (lambda head, base: validation_report(head, "c" * 40), "not against"),
        (lambda head, base: validation_report(head, base, measured=(1, 2)), "1 of the schema's 3 Points"),
        (lambda head, base: validation_report(head, base, measured=()), "3 of the schema's 3 Points"),
    ],
    ids=[
        "missing",
        "truncated",
        "not-an-object",
        "other-head",
        "other-base",
        "a-point-unmeasured",
        "skipped",
    ],
)
def test_validation_without_a_whole_report_fails_closed(tmp_path, report, problem):
    summary = check_validation(tmp_path, report, code=1)
    assert any(problem in text for text in summary["problems"]), summary["problems"]


def test_validation_keeps_its_findings_bounded(tmp_path):
    finding = {
        "code": "regressed",
        "schema_path": SCHEMA,
        "workload": {"axes": {"m": 2}},
        "detail": "x" * 5000,
    }
    summary = check_validation(
        tmp_path, lambda head, base: validation_report(head, base, findings=[finding] * 80)
    )
    assert summary["validators"]["bench"] == "failed" and summary["findings_total"] == 80
    assert len(summary["findings"]) == 50 and len(summary["findings"][0]["detail"]) == 500
    assert summary["findings"][0]["workload"] == {"m": 2}


@pytest.mark.parametrize("removed", [(), (SCHEMA,)], ids=["target-kept", "target-replaced"])
def test_validation_measures_the_schema_publish_wrote_under_a_new_uuid(tmp_path, removed):
    summary = check_validation(tmp_path, validation_report, removed=removed)
    assert summary["problems"] == [] and summary["missing_points"] == []
    assert summary["schema_path"] == DELIVERED
    assert [point["axes"] for point in summary["points"]] == [{"m": 1}, {"m": 2}, {"m": 512}]


def test_validation_of_the_target_path_alone_misses_every_point(tmp_path):
    report = lambda head, base: validation_report(head, base, schema=SCHEMA)
    summary = check_validation(tmp_path, report, code=1)
    assert summary["schema_path"] == DELIVERED and summary["points"] == []
    assert summary["problems"] == [
        f"3 of the schema's 3 Points have no complete measurement of {DELIVERED} in the report"
    ]


def test_validation_finds_a_kernel_delivered_in_another_backend(tmp_path):
    target = SCHEMA.replace("/flydsl/", "/triton/").replace("abc.json", "old.json")
    delivered = SCHEMA.replace("abc.json", "new.json")
    root, git, base = clone(tmp_path, schema=target)
    head = commit(root, git, [delivered])
    report = lambda head, base: validation_report(head, base, schema=delivered)
    summary = summarize(tmp_path, root, base, head, report, target={"schema": target, "points": None})
    assert summary["problems"] == [] and summary["schema_path"] == delivered
    assert len(summary["points"]) == 3


def test_validation_without_a_delivered_schema_keeps_its_diagnosis(tmp_path):
    finding = {"code": "regressed", "schema_path": SCHEMA, "workload": {"axes": {"m": 2}}, "detail": "slow"}
    report = lambda head, base: validation_report(head, base, findings=[finding])
    summary = check_validation(tmp_path, report, code=1, added=["harness/notes.txt"])
    delivered_dir = SCHEMA.rsplit("/", 1)[0]
    assert summary["problems"] == [f"no schema under {delivered_dir} was changed"]
    assert summary["schema_path"] is None and summary["points"] == []
    assert summary["missing_points"] == [{"m": 1}, {"m": 2}, {"m": 512}]
    assert summary["validators"] == {"audit": "passed", "bench": "failed"}
    assert summary["findings_total"] == 1 and summary["findings"][0]["code"] == "regressed"


def test_validation_with_two_delivered_schemas_is_refused(tmp_path):
    other = SCHEMA.replace("abc.json", "fedcba9876543210.json")
    summary = check_validation(tmp_path, validation_report, code=1, added=[DELIVERED, other])
    delivered_dir = SCHEMA.rsplit("/", 1)[0]
    assert summary["problems"] == [
        f"more than one schema under {delivered_dir} was changed: {DELIVERED}, {other}"
    ]
    assert summary["schema_path"] is None and summary["points"] == []
    assert summary["validators"] == {"audit": "passed", "bench": "passed"}


@pytest.mark.parametrize("sha", ["--output=pwned", "C" * 40, "main"], ids=lambda sha: repr(sha)[:12])
def test_validation_refuses_a_revision_that_is_not_a_sha_before_git(tmp_path, sha):
    root, git, base = clone(tmp_path)
    report_dir = tmp_path / "validation"
    report_dir.mkdir()
    run("validation", spec(tmp_path), report_dir, root, sha, code=2)
    assert not (root / "pwned").exists() and not Path("pwned").exists()


def last_evaluation(bench):
    return bench["evaluations"][DELIVERED]["m=512"]


def drop_accuracy(bench):
    last_evaluation(bench).pop("accuracy")


def drop_timing(bench):
    last_evaluation(bench).pop("microseconds")


def drop_speedup(bench):
    last_evaluation(bench).pop("speedup")


def drop_verdict(bench):
    bench["records"][2].pop("verdict")


def empty_verdict(bench):
    bench["records"][2]["verdict"] = ""


def fail_accuracy(bench):
    evaluation = last_evaluation(bench)
    evaluation["accuracy"] = "failed"
    evaluation.pop("speedup")
    evaluation.pop("microseconds")


def rename_evaluation_keys(bench):
    evaluations = bench["evaluations"][DELIVERED]
    bench["evaluations"][DELIVERED] = {
        f"point {index}": value for index, value in enumerate(evaluations.values())
    }


def repeat_record(bench):
    bench["records"].append(bench["records"][2] | {"comparison": {"speedup": 9.0}})


def repeat_evaluation(bench):
    bench["evaluations"][DELIVERED]["again"] = last_evaluation(bench) | {"speedup": 9.0}


@pytest.mark.parametrize(
    ("change", "complete"),
    [
        (drop_accuracy, False),
        (drop_timing, False),
        (drop_speedup, False),
        (drop_verdict, False),
        (empty_verdict, False),
        (fail_accuracy, True),
        (rename_evaluation_keys, True),
        (repeat_record, False),
        (repeat_evaluation, False),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_validation_takes_only_a_complete_measurement_as_a_point(tmp_path, change, complete):
    def build(head, base):
        report = validation_report(head, base)
        change(report["validators"][1])
        return report

    summary = check_validation(tmp_path, build, code=0 if complete else 1)
    assert (summary["missing_points"] == []) is complete
    assert len(summary["points"]) == (3 if complete else 2)


@pytest.mark.parametrize(
    ("comparison", "direct_speedup"),
    [
        ({"speedup": 2}, 2.0),
        (None, None),
        ({"speedup": 0}, None),
        ({"speedup": -1.0}, None),
        ({"speedup": True}, None),
        ({"speedup": "8.0"}, None),
        ({"speedup": float("inf")}, None),
        ({"speedup": float("nan")}, None),
        ({"speedup": 10**400}, None),
    ],
    ids=[
        "integer",
        "no-comparison",
        "zero",
        "negative",
        "bool",
        "string",
        "infinity",
        "nan",
        "giant-integer",
    ],
)
def test_validation_keeps_only_a_positive_finite_direct_speedup(tmp_path, comparison, direct_speedup):
    def build(head, base):
        report = validation_report(head, base)
        report["validators"][1]["records"][2]["comparison"] = comparison
        return report

    summary = check_validation(tmp_path, build)
    assert summary["points"][2]["direct_speedup"] == direct_speedup
    json.dumps(summary, allow_nan=False)


def test_failed_unscored_point_prevents_a_goal_claim(tmp_path):
    def build(head, base):
        report = validation_report(head, base)
        last_evaluation(report["validators"][1])["accuracy"] = "failed"
        return report

    summary = check_validation(tmp_path, build, target={"schema": SCHEMA, "points": [{"m": 1}]})
    assert summary["scored"] == {"original": None, "provider": None}
    assert summary["points"][-1]["accuracy"] == "failed"


def set_opponent(record):
    record["versus"] = "incumbent"


def drop_direct_speedup(record):
    record["comparison"] = None


def fail_scored_accuracy(record):
    record["accuracy"] = "failed"


@pytest.mark.parametrize(
    ("change", "provider"),
    [
        (None, {"versus": "baseline aiter", "geomean": 4.0, "mean": 5.0, "min": 2.0}),
        (set_opponent, None),
        (drop_direct_speedup, None),
        (fail_scored_accuracy, None),
    ],
    ids=["one-opponent", "mixed-opponents", "missing-direct-speedup", "scored-accuracy-failed"],
)
def test_validation_scores_the_requested_points_against_one_opponent(tmp_path, change, provider):
    def build(head, base):
        report = validation_report(head, base)
        bench = report["validators"][1]
        for record, speedup in zip(bench["records"], (2.0, 8.0, 0.5)):
            record["comparison"]["speedup"] = speedup
        if change is fail_scored_accuracy:
            change(bench["evaluations"][DELIVERED]["m=2"])
        elif change:
            change(bench["records"][1])
        return report

    summary = check_validation(tmp_path, build, target={"schema": SCHEMA, "points": [{"m": 1}, {"m": 2}]})
    assert summary["scored"] == {"original": None, "provider": provider}


@pytest.mark.parametrize("admitted", [True, False])
def test_new_kernel_measures_the_provider_when_admission_used_an_incumbent(tmp_path, admitted):
    root, git, base = clone(tmp_path)
    head = commit(root, git, (DELIVERED,))
    admission = validation_report(head, base)
    bench = admission["validators"][1]
    bench["records"][0].update(versus="incumbent", versus_name="older.json")
    bench["evaluations"][DELIVERED]["m=1"]["microseconds"] = None
    (tmp_path / "report.json").write_text(json.dumps(admission))
    provider = validation_report(head, None)
    if not admitted:
        provider["validators"][1].update(status="failed", findings=[{"code": "no_qualifying_workload"}])
    for record in provider["validators"][1]["records"]:
        record["comparison"].update(opponent_ms=[0.012], speedup=2)
    (root / "aklr/__init__.py").touch()
    (root / "aklr/__main__.py").write_text(
        "import pathlib, sys\n"
        "assert sys.argv[1:4] == ['validate', '--validators', 'bench'] and '--base' not in sys.argv\n"
        f"assert sys.argv[-1] == {DELIVERED!r}\n"
        f"pathlib.Path(sys.argv[sys.argv.index('--out') + 1], 'report.json').write_text({json.dumps(provider)!r})\n"
        f"sys.exit({int(not admitted)})\n"
    )

    summary = json.loads(run("validation", spec(tmp_path), tmp_path, root, base, root / "forge_task"))
    assert summary["scored"]["provider"]["geomean"] == 2
    assert summary["points"][0]["versus"] == "incumbent older.json"
    assert [point["opponent_ms"] for point in summary["provider_points"]] == [0.012] * 3


def test_ranked_confirmation_remeasures_both_kernels(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "forge_task"))
    from fake_aklr import install_aklr, schema_payload

    root, git, base = clone(tmp_path, sources=["kernel.py"])
    install_aklr(root, ranks=8, passing="# kernel")
    schema = schema_payload(name="name", sources=[{"path": "kernel.py", "content": "# kernel v2\n"}])
    schema["workloads"] = [{"axes": {"m": m}} for m in (1, 2, 512)]
    (root / DELIVERED).write_text(json.dumps(schema))
    head = commit(root, git)
    (tmp_path / "report.json").write_text(json.dumps(validation_report(head, base)))
    request = spec(
        tmp_path,
        slug="gemm",
        mode="reoptimize",
        repeat_benchmark=True,
        target={"schema": SCHEMA, "points": [{"m": 1}]},
    )
    forge_task = Path(__file__).parents[2] / "scripts/forge_task"

    summary = json.loads(run("validation", request, tmp_path, root, base, forge_task))

    assert summary["original_comparison"]["repeated"]
    assert (root / "validate_calls").read_text() == "4"
    assert [point["original_ms"] for point in summary["points"]] == [0.01, 0.02, 0.03]


FAKE_SCHEMA = """
import json
from types import SimpleNamespace

def load(path):
    workloads = json.loads(path.read_text())["workloads"]
    return SimpleNamespace(
        path=path,
        workloads=[SimpleNamespace(case_id=f"m{w['axes']['m']}", axes=w["axes"]) for w in workloads],
    )
"""
FAKE_WORKSPACE = """
from pathlib import Path
from types import SimpleNamespace

DRIVER = '''import json, pathlib
log = pathlib.Path(LOG)
with log.open("a") as file:
    file.write(NAME + "\\\\n")
run = log.read_text().split().count(NAME) - 1
for case, ms in json.loads(pathlib.Path(TIMES).read_text())[NAME][run].items():
    print(f"case_ms: {case} {ms}")
'''

def materialize(schema, root, **_):
    root.mkdir(parents=True)
    fake = Path(__file__).parents[1]
    values = {"LOG": repr(str(fake / "runs.log")), "TIMES": repr(str(fake / "times.json")), "NAME": repr(root.name)}
    text = DRIVER
    for name, value in values.items():
        text = text.replace(name, value)
    (root / "driver.py").write_text(text)
    return SimpleNamespace(driver=root / "driver.py", workspace=root)
"""


@pytest.mark.parametrize(
    ("goal", "original", "delivered", "runs", "comparison", "times"),
    [
        (
            None,
            [2.0],
            [1.0],
            ["original_ms", "delivered_ms"],
            {"available": True, "repeated": False},
            (2.0, 1.0),
        ),
        (
            None,
            [1.0, 0.9],
            [1.01, 0.95],
            ["original_ms", "delivered_ms", "delivered_ms", "original_ms"],
            {"available": True, "repeated": True},
            (0.9, 0.95),
        ),
        (
            "Goal: Reach at least 1.2x over its original incumbent",
            [1.2, 1.19],
            [1.0, 1.0],
            ["original_ms", "delivered_ms", "delivered_ms", "original_ms"],
            {"available": True, "repeated": True},
            (1.19, 1.0),
        ),
        (None, [2.0], [None], ["original_ms", "delivered_ms"], {"available": False, "repeated": False}, None),
    ],
    ids=["clear", "near-tie-repeated", "reach-repeated", "driver-misses-a-point"],
)
def test_validation_times_the_original_kernel_on_the_same_driver(
    tmp_path, goal, original, delivered, runs, comparison, times
):
    fake = tmp_path / "fake"
    (fake / "forge_task").mkdir(parents=True)
    (fake / "forge_task/__init__.py").write_text("")
    (fake / "forge_task/schema.py").write_text(FAKE_SCHEMA)
    (fake / "forge_task/workspace.py").write_text(FAKE_WORKSPACE)

    def readings(values):
        return [{f"m{m}": value for m in (1, 2, 512) if value is not None or m != 512} for value in values]

    (fake / "times.json").write_text(
        json.dumps({"original_ms": readings(original), "delivered_ms": readings(delivered)})
    )
    root, git, base = clone(tmp_path, sources=["kernel.py"])
    head = commit(root, git, (DELIVERED,))
    report_dir = tmp_path / "validation"
    report_dir.mkdir()
    (report_dir / "report.json").write_text(json.dumps(validation_report(head, base)))
    summary = json.loads(
        run(
            "validation",
            spec(tmp_path, mode="reoptimize", goal=goal),
            report_dir,
            root,
            base,
            fake / "forge_task",
        )
    )
    assert summary["problems"] == []
    assert (fake / "runs.log").read_text().split() == runs
    assert summary["original_comparison"].items() >= comparison.items()
    for point in summary["points"]:
        if times is None:
            assert "original_ms" not in point and "original_speedup" not in point
        else:
            assert (point["original_ms"], point["delivered_ms"]) == times
            assert point["original_speedup"] == pytest.approx(times[0] / times[1])
    original = None if times is None else dict.fromkeys(("geomean", "mean", "min"), times[0] / times[1])
    assert summary["scored"]["original"] == (original and pytest.approx(original))
    assert summary["scored"]["provider"] == {
        "versus": "baseline aiter",
        "geomean": 1.4,
        "mean": 1.4,
        "min": 1.4,
    }


@pytest.mark.parametrize(
    ("steps", "loop_state", "logs", "failure", "evidence"),
    [
        (
            [("prepare", 2), ("end", 2)],
            None,
            {"prepare.log": "cannot supply 8 resources\n"},
            {"stage": "prepare", "code": 2},
            ("prepare_tail", "cannot supply 8 resources"),
        ),
        (
            [("prepare", 0), ("baseline-stress", 1), ("end", 1)],
            None,
            {"baseline_stress.log": "stress: differs from the call alone: m=528\nstress: FAIL\n"},
            {"stage": "baseline-stress", "code": 1},
            ("baseline_stress_tail", "m=528"),
        ),
        (
            [("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 0), ("stress", 1), ("end", 1)],
            ("paused", "force_stop"),
            {"stress.log": "stress: FAIL\n"},
            {"stage": "stress", "code": 1},
            ("stress_tail", "stress: FAIL"),
        ),
        (
            [("prepare", 0), ("agent", 0), ("end", 0)],
            ("running", ""),
            {},
            {"stage": "loop", "code": None},
            None,
        ),
        ([("prepare", 0), ("agent", 0), ("end", 0)], None, {}, {"stage": "loop", "code": None}, None),
        ([("prepare", 0), ("no-time", None)], None, {}, {"stage": "no-time", "code": None}, None),
        ([("prepare", 0), ("agent", 0)], ("paused", "force_stop"), {}, {"stage": "end", "code": None}, None),
        (
            [("prepare", 0), ("baseline-stress", 0), ("agent", 0), ("end", 0)],
            ("paused", "directions_exhausted"),
            {},
            None,
            None,
        ),
        (
            [("prepare", 0), ("agent", 0), ("end", 0)],
            ("paused", "budget_exhausted"),
            {},
            None,
            None,
        ),
    ],
    ids=[
        "prepare",
        "baseline-stress",
        "stress",
        "crashed",
        "loop-never-ended",
        "no-time",
        "unfinished",
        "no-gain",
        "no-gain-hours",
    ],
)
def test_result_names_the_first_failed_step_with_its_evidence(
    tmp_path, steps, loop_state, logs, failure, evidence
):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    records = [{"stage": name} | ({} if code is None else {"exit_code": code}) for name, code in steps]
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, records)))
    if loop_state:
        write_loop_state(run_dir, *loop_state)
    for name, text in logs.items():
        (run_dir / name).write_text(text)
    result = json.loads(run("result", spec(tmp_path), run_dir, root, base))
    assert result["failure"] == failure
    assert {"prepare_tail", "baseline_stress_tail"} <= set(result)
    if evidence:
        assert evidence[1] in result[evidence[0]]


ENTRY = SCRIPT.parent / "entrypoint.sh"


def run_entrypoint(tmp_path, worker, minutes="1", key="model-key", code=0):
    folder = tmp_path / "campaign"
    folder.mkdir(exist_ok=True)
    for path in (ENTRY, SCRIPT):
        shutil.copy(path, folder)
    (folder.parent / "pod").mkdir(exist_ok=True)
    shutil.copy(RESULT, folder.parent / "pod")
    (folder / "run_campaign.sh").write_text(worker)
    spec(folder)
    printed = tmp_path / "container.log"
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    with printed.open("w") as log:
        completed = subprocess.run(
            ["bash", str(folder / "entrypoint.sh")],
            env={
                **env,
                "INPUT_DIR": str(folder),
                "OUTPUT_DIR": str(tmp_path / "out"),
                "CAMPAIGN_WORK_DIR": str(tmp_path / "work"),
                "ANTHROPIC_API_KEY": key,
                "ANTHROPIC_BASE_URL": "https://gateway/Anthropic",
                "MAIN_SHA": "a" * 40,
                "TIMEOUT_MINUTES": minutes,
                "CONTAINER_LOG": str(printed),
            },
            stdout=log,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    text = printed.read_text()
    assert completed.returncode == code, completed.stderr + text
    assert "model-key" not in text
    return text


def test_entrypoint_passes_spec_and_model_gateway(tmp_path):
    log = run_entrypoint(
        tmp_path,
        'echo "$MODE $BACKEND $LOOP_HOURS $ANTHROPIC_BASE_URL $ANTHROPIC_SMALL_FAST_MODEL";'
        ' echo "${ANTHROPIC_CUSTOM_HEADERS%%:*} ${#ANTHROPIC_API_KEY}"; exit 3',
        code=3,
    )
    assert [line[7:] for line in log.splitlines() if line.startswith("step | ")] == [
        "new flydsl 1.5 https://gateway/Anthropic claude-opus-5-5",
        "Ocp-Apim-Subscription-Key 9",
    ]


def test_entrypoint_without_model_key_runs_nothing(tmp_path):
    log = run_entrypoint(tmp_path, "echo ran", key="", code=1)
    assert "step | " not in log and "ANTHROPIC_API_KEY" in log
    assert not (tmp_path / "out/result.json").exists()


def test_entrypoint_timeout_still_returns_result(tmp_path):
    run_entrypoint(tmp_path, "echo began; sleep 30", minutes="0.02", code=124)
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert (result["stage"], result["failure"]) == ("started", {"stage": "end", "code": None})
    assert "began" in (tmp_path / "out/log_tail.txt").read_text()


def test_entrypoint_streams_worker_output(tmp_path):
    log = run_entrypoint(
        tmp_path, 'echo early; sleep 2; grep -q "^step | early" "$CONTAINER_LOG" && echo "seen in time"'
    )
    assert "step | seen in time" in log


def test_entrypoint_returns_result_patch_and_log_tail(tmp_path):
    worker = """
    git clone -q "$SOURCE" "$CAMPAIGN_WORK_DIR/clone" && cd "$CAMPAIGN_WORK_DIR/clone" || exit 1
    echo '{"stage": "prepare", "exit_code": 0}' > "$CAMPAIGN_WORK_DIR/run/stages.jsonl"
    echo more > new.txt; git add new.txt
    git -c user.name=t -c user.email=t@t commit -qm "feat: a kernel"
    echo "worked"
    """
    root, git, base = clone(tmp_path)
    folder = tmp_path / "campaign"
    folder.mkdir()
    for path in (ENTRY, SCRIPT):
        shutil.copy(path, folder)
    (folder.parent / "pod").mkdir(exist_ok=True)
    shutil.copy(RESULT, folder.parent / "pod")
    (folder / "run_campaign.sh").write_text(worker)
    spec(folder)
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    completed = subprocess.run(
        ["bash", str(folder / "entrypoint.sh")],
        env={
            **env,
            "INPUT_DIR": str(folder),
            "OUTPUT_DIR": str(tmp_path / "out"),
            "CAMPAIGN_WORK_DIR": str(tmp_path / "work"),
            "SOURCE": str(root),
            "ANTHROPIC_API_KEY": "model-key",
            "ANTHROPIC_BASE_URL": "https://gateway/Anthropic",
            "MAIN_SHA": base,
            "TIMEOUT_MINUTES": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "changes.patch",
        "log_tail.txt",
        "result.json",
    ]
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert (result["id"], result["issue"], result["stage"], result["start"]) == ("c77", "5", "prepare", base)
    assert result["changed_files"] == ["new.txt"] and result["commits"] == 1
    assert "Subject: [PATCH] feat: a kernel" in (tmp_path / "out/changes.patch").read_text()
    assert "worked" in (tmp_path / "out/log_tail.txt").read_text()


FORGE_TASK = SCRIPT.parents[5] / "scripts/forge_task"
START = "a" * 40


def make_task(parent, secret=None):
    task = parent / "c77/task"
    workspace = task / "workspace"
    (workspace / "forge_experiments").mkdir(parents=True)
    (workspace / "kernel.py").write_text("KERNEL = 1\n")
    (workspace / "driver.py").write_text(f"AKLR_ROOT = {str(parent / 'c77/clone')!r}\n")
    (workspace / "program.md").write_text("# brief\n")
    git = ["git", "-C", str(workspace), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(workspace)], check=True)
    if secret:
        (workspace / "leak.txt").write_text(secret)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "leak"], check=True)
        subprocess.run([*git, "rm", "-q", "leak.txt"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "task"], check=True)
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__/kernel.cpython-310.pyc").write_bytes(b"cache")
    (workspace / ".forge_task_reference").mkdir()
    (workspace / ".forge_task_reference/example.py").write_text("HYPERLOOM = 1\n")
    (workspace / "forge_experiments/huge.trace").write_bytes(b"\0" * ((16 << 20) + 1))
    state = {"session_status": "paused", "termination_reason": "budget_exhausted", "iteration": 3}
    (workspace / "forge_experiments/run_state.json").write_text(json.dumps(state))
    (task / "baseline.json").write_text('{"wall_ms": 1.0, "case_times": {}}')
    (task / "schema.json").write_text("{}")
    (task / "forge_loop.log").write_text("round 3 kept\n")
    return task


def checkpoint(task, output, code=0, key=None):
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    completed = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "checkpoint", str(task), START, str(output), str(code)],
        capture_output=True,
        text=True,
        env=env | ({"ANTHROPIC_API_KEY": key} if key else {}),
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_time_paused_loop_checkpoint_restores_at_the_same_path(tmp_path):
    parent = tmp_path / "tasks"
    task = make_task(parent)
    jit = task / "workspace/forge_experiments/aiter_cache/jit"
    jit.mkdir(parents=True)
    (jit / "module.so").symlink_to(tmp_path / "previous-pod.so")
    archive = tmp_path / "out/checkpoint.tar.gz"
    archive.parent.mkdir()
    status = checkpoint(task, archive)
    assert status["available"] and status["skipped"] == ["workspace/forge_experiments/huge.trace"]
    assert not archive.with_name("checkpoint.tar.gz.part").exists()
    with tarfile.open(archive) as packed:
        names = packed.getnames()
    assert "task/workspace/.git/HEAD" in names and "task/baseline.json" in names
    assert not [name for name in names if "__pycache__" in name or ".forge_task_reference" in name]
    assert not any("aiter_cache" in name for name in names)
    shutil.move(parent / "c77", tmp_path / "old-pod")
    root = Path(run("restore", archive, parent, START, "triton", FORGE_TASK).strip())
    assert root == parent / "c77"
    assert (root / "task/forge_loop.log").read_text() == "round 3 kept\n"
    workspace = root / "task/workspace"
    assert (workspace / "driver.py").read_text() == f"AKLR_ROOT = {str(root / 'clone')!r}\n"
    status_output = subprocess.run(
        ["git", "-C", str(workspace), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status_output == ""
    wrapper = (root / "task/forge_loop_resume.sh").read_text()
    assert sys.executable in wrapper and "--resume" in wrapper and "--baseline-json" in wrapper
    assert str(root / "clone/harness/skills/kernel-optimization-book") in wrapper


@pytest.mark.parametrize(
    ("code", "status", "reason", "key", "secret"),
    [
        (2, "paused", "budget_exhausted", None, None),
        (0, "failed", "orchestration_failed", None, None),
        (0, "paused", "budget_exhausted", "model-key-123", "model-key-123"),
    ],
    ids=["failed-session", "failed-loop", "gateway-key-in-git-history"],
)
def test_checkpoint_is_withheld(tmp_path, code, status, reason, key, secret):
    task = make_task(tmp_path / "tasks", secret=secret)
    state = task / "workspace/forge_experiments/run_state.json"
    state.write_text(json.dumps({"session_status": status, "termination_reason": reason, "iteration": 3}))
    archive = tmp_path / "checkpoint.tar.gz"
    # The checkpoint the last round left must not outlive an ending that keeps none.
    archive.write_bytes(b"round checkpoint")
    (tmp_path / "checkpoint.sha256").write_text("0" * 64 + "\n")
    assert not checkpoint(task, archive, code, key)["available"]
    assert not archive.exists() and not (tmp_path / "checkpoint.sha256").exists()


def test_a_checkpoint_carries_only_the_end_of_the_loop_log_and_never_the_gateway_key(tmp_path):
    task = make_task(tmp_path / "tasks")
    log = task / "forge_loop.log"
    log.write_bytes(b"model-key-123\n" + b"x" * ((1 << 20) - 1) + b"\n[roofline] kept\n")
    archive = tmp_path / "checkpoint.tar.gz"
    assert checkpoint(task, archive, key="model-key-123")["available"]
    with tarfile.open(archive) as packed:
        carried = packed.extractfile("task/forge_loop.log").read()
    assert len(carried) == 1 << 20 and carried.endswith(b"\n[roofline] kept\n")
    log.write_bytes(b"round 1\nmodel-key-123\n")
    assert not checkpoint(task, archive, key="model-key-123")["available"]
    assert not archive.exists()
    log.unlink()
    (tmp_path / "outside.log").write_text("not the task's log\n")
    log.symlink_to(tmp_path / "outside.log")
    assert checkpoint(task, archive)["available"]
    with tarfile.open(archive) as packed:
        assert packed.extractfile("task/forge_loop.log").read() == b""


@pytest.mark.parametrize(
    ("status", "reason", "finalize_only"),
    [
        ("running", None, None),
        ("paused", "budget_exhausted", False),
        ("paused", "round_cap_reached", True),
        ("completed", "gate_met", True),
    ],
)
def test_a_checkpoint_resumes_the_search_only_while_it_is_open(tmp_path, status, reason, finalize_only):
    task = make_task(tmp_path / "tasks")
    state = task / "workspace/forge_experiments/run_state.json"
    state.write_text(json.dumps({"session_status": status, "termination_reason": reason, "iteration": 2}))
    archive = tmp_path / "out/checkpoint.tar.gz"
    archive.parent.mkdir()
    if status == "running":
        assert json.loads(run("round-checkpoint", task, START, archive))["available"]
    else:
        assert checkpoint(task, archive)["finalize_only"] is finalize_only
    digest = archive.with_name("checkpoint.sha256").read_text()
    assert digest == hashlib.sha256(archive.read_bytes()).hexdigest() + "\n"
    assert run("search-ended", task).strip() == ("ended" if finalize_only else "open")
    run("finalized", task, archive)
    assert archive.exists() != bool(finalize_only)


def write_archive(path, root, members, start=START):
    with tarfile.open(path, "w:gz") as packed:
        manifest = json.dumps({"root": str(root), "start": start}).encode()
        info = tarfile.TarInfo("checkpoint.json")
        info.size = len(manifest)
        packed.addfile(info, io.BytesIO(manifest))
        for member in members:
            packed.addfile(member, io.BytesIO(b"x" * member.size) if member.isfile() else None)


def symlink(name, target):
    member = tarfile.TarInfo(name)
    member.type, member.linkname = tarfile.SYMTYPE, target
    return member


@pytest.mark.parametrize(
    ("root_name", "start", "members"),
    [
        ("c77", "b" * 40, []),
        ("..", START, []),
        ("c77", START, [tarfile.TarInfo("outside")]),
        ("c77", START, [symlink("task/link", "../../sentinel")]),
        ("c77", START, [symlink("task/link", "../.."), tarfile.TarInfo("task/link/sentinel")]),
    ],
    ids=[
        "another-start",
        "root-outside-parent",
        "member-outside-task",
        "escaping-link",
        "write-through-link",
    ],
)
def test_restore_refuses_an_unsafe_checkpoint(tmp_path, root_name, start, members):
    parent = tmp_path / "tasks"
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("kept\n")
    archive = tmp_path / "checkpoint.tar.gz"
    write_archive(archive, parent / root_name, members, start)
    run("restore", archive, parent, START, "triton", FORGE_TASK, code=2)
    assert sentinel.read_text() == "kept\n"


def test_restore_never_reuses_an_existing_root(tmp_path):
    parent = tmp_path / "tasks"
    task = make_task(parent)
    archive = tmp_path / "checkpoint.tar.gz"
    assert checkpoint(task, archive)["available"]
    run("restore", archive, parent, START, "triton", FORGE_TASK, code=2)
    assert (task / "forge_loop.log").read_text() == "round 3 kept\n"


@pytest.mark.parametrize("loop_exit", [None, 1], ids=["no-loop-record", "failed-session"])
def test_result_ignores_a_loop_state_this_session_did_not_end_cleanly(tmp_path, loop_exit):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    write_loop_state(run_dir, "paused", "budget_exhausted")
    (run_dir / "loop.json").unlink()
    if loop_exit is not None:
        (run_dir / "loop.json").write_text(json.dumps({"exit_code": loop_exit}))
    result = json.loads(run("result", spec(tmp_path), run_dir, root, base))
    assert (result["loop"], result["ended"]) == (None, None)
    assert result["loop_exit_code"] == loop_exit
    assert result["checkpoint"] == {"available": False, "reason": "not written"}


def test_result_reports_native_ending_and_checkpoint(tmp_path):
    root, git, base = clone(tmp_path)
    run_dir = tmp_path / "run"
    write_loop_state(run_dir, "paused", "round_budget_exhausted")
    (run_dir / "checkpoint.json").write_text('{"available": true, "reason": null, "bytes": 9}')
    result = json.loads(run("result", spec(tmp_path), run_dir, root, base))
    assert result["loop"] == {
        "session_status": "paused",
        "termination_reason": "round_budget_exhausted",
        "iteration": 4,
    }
    assert (result["ended"], result["loop_exit_code"]) == ("round_budget_exhausted", 0)
    assert "termination_reason" not in result and "iteration" not in result
    assert result["checkpoint"]["available"]
