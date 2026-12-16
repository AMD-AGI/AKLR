import importlib.util
import json
import os
import shutil
import subprocess
import sys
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
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 1.5,
        "model": "claude-opus-5-5",
        "plateau_rounds": 3,
        **more,
    }
    (tmp_path / "spec.json").write_text(json.dumps(value))
    return tmp_path / "spec.json"


def schema_json(sources=()):
    workloads = [{"axes": {"m": m}, "speedup": 2.0, "microseconds": 9.0} for m in (1, 2, 512)]
    inline = [{"path": name, "content": "# kernel\n"} for name in sources]
    return json.dumps({"kernel": {"sources": inline}, "workloads": workloads})


def clone(tmp_path, sources=(), schema=SCHEMA):
    root = tmp_path / "clone"
    (root / schema).parent.mkdir(parents=True)
    (root / schema).write_text(schema_json(sources))
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root, git


def commit(root, git, added=(), removed=()):
    for path in added:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(schema_json(["kernel.py"]) if path.endswith(".json") else "changed\n")
    for path in removed:
        (root / path).unlink()
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "change"], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def test_schema_file_keeps_every_workload_and_writes_target_points(tmp_path):
    root, _ = clone(tmp_path)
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
    ("slot_minutes", "elapsed_seconds", "loop_hours", "printed"),
    [
        (300, 0, 4, "290 3.67"),
        (300, 0, 2, "190 2.0"),
        (150, 0, 4, "140 1.58"),
        (150, 3000, 4, "90 0.75"),
        (30, 0, 2, "no-time"),
    ],
    ids=["whole-pod", "loop-hours-ceiling", "shared-slot", "after-setup", "no-time"],
)
def test_budget_prints_the_agents_minutes_and_the_loops_hours(
    slot_minutes, elapsed_seconds, loop_hours, printed
):
    assert run("budget", slot_minutes, elapsed_seconds, loop_hours).strip() == printed


def test_reoptimization_starts_from_schema_kernel(tmp_path):
    root, _ = clone(tmp_path, sources=["kernel.py"])
    run("schema", spec(tmp_path), root, tmp_path / "new", code=2)
    path = Path(run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "t").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "t/starting_kernel/kernel.py").read_text() == "# kernel\n"


def test_env_prints_spec_as_shell_assignments(tmp_path):
    assert run("env", spec(tmp_path)).splitlines() == [
        "BACKEND=flydsl",
        "MODE=new",
        "LOOP_HOURS=1.5",
        "MODEL=claude-opus-5-5",
        f"SCHEMA_PATH={SCHEMA}",
        "NAME=name",
    ]
    start_from_spec = spec(tmp_path, start_from={"branch": "shepherd/5-abc", "sha": "c" * 40})
    assert run("env", start_from_spec).splitlines()[-2:] == [
        "START_FROM=shepherd/5-abc",
        "START_SHA=" + "c" * 40,
    ]


def test_result_reports_reached_stage(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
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
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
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


def test_result_reports_stop_reason_and_knowledge_commit(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "stages.jsonl").write_text(json.dumps({"stage": "prepare", "exit_code": 0}))
    (run_dir / "task/forge_loop.log").write_text("round 4: no gain\n")

    def read_result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    assert read_result()["ended"] is None
    write_loop_state(run_dir, "paused", "directions_exhausted")
    assert read_result()["ended"] == "plateau"
    assert read_result()["loop"] == {
        "session_status": "paused",
        "termination_reason": "directions_exhausted",
        "iteration": 4,
    }
    (run_dir / "ended").write_text("hours")
    assert read_result()["ended"] == "plateau"
    page = root / "harness/skills/kernel-optimization-book/flydsl/split_k.md"
    page.parent.mkdir(parents=True)
    page.write_text("split-K pays below m=64\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "knowledge"], check=True)
    knowledge_result = read_result()
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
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
        (("paused", "budget_exhausted"), "hours"),
        (("paused", "round_budget_exhausted"), "hours"),
        (("paused", "force_stop"), "plateau"),
        (("paused", "directions_exhausted"), "plateau"),
        (("paused", "round_cap_reached"), "rounds"),
        (("completed", "gate_met"), "gate"),
        (("paused", "device_contended"), "crashed"),
        (("paused", "orchestration_failed"), "crashed"),
        (("paused", "a reason of a later KernelForge"), "crashed"),
    ],
    ids=lambda value: str(value),
)
def test_loop_ending_is_kernelforges_terminal_state(tmp_path, state, ended):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "task/forge_loop.log").write_text("round 3\n")
    steps = [{"stage": "prepare", "exit_code": 0}, {"stage": "agent", "exit_code": 0}]
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    if state:
        write_loop_state(run_dir, *state)
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == ended


def test_unreadable_loop_state_is_a_crash(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    state = run_dir / "task/workspace/forge_experiments/run_state.json"
    state.parent.mkdir(parents=True)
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
        (["prepare", "agent", "end"], "hours", None),
        (["clone", "prepare", "baseline-stress", "agent", "end"], "plateau", None),
        (["end"], "plateau", "prepare"),
        (["prepare", "end"], "plateau", "agent"),
        (["agent", "end"], "plateau", "prepare"),
        (["agent", "prepare", "end"], "plateau", "prepare"),
        (["prepare", "agent", "agent", "end"], "plateau", "end"),
        (["prepare", "agent", "end", "end"], "plateau", "end"),
        (["prepare", "agent", "end", "verify-clone"], "plateau", "end"),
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


def check_validation(tmp_path, report, code=0, added=(DELIVERED,), removed=()):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    head = commit(root, git, added, removed)
    return summarize(tmp_path, root, base, head, report, code)


def test_validation_summarizes_every_point_of_the_schema(tmp_path):
    summary = check_validation(tmp_path, validation_report)
    assert summary["problems"] == [] and summary["missing_points"] == []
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
        "ratio": 1.4,
    }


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
    root, git = clone(tmp_path, schema=target)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    head = commit(root, git, [delivered])
    report = lambda head, base: validation_report(head, base, schema=delivered)
    summary = summarize(tmp_path, root, base, head, report, target={"schema": target, "points": None})
    assert summary["problems"] == [] and summary["schema_path"] == delivered
    assert len(summary["points"]) == 3


def test_validation_of_a_continued_campaign_measures_only_its_own_delivery(tmp_path):
    first, earlier, delivered = (SCHEMA.replace("abc.json", f"v{n}.json") for n in range(3))
    root, git = clone(tmp_path, schema=first)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    start = commit(root, git, [earlier])
    head = commit(root, git, [delivered])
    report = lambda head, base: validation_report(head, base, schema=delivered)
    summary = summarize(
        tmp_path,
        root,
        base,
        head,
        report,
        target={"schema": earlier, "points": None},
        start_from={"branch": "shepherd/5-abc", "sha": start},
    )
    assert summary["problems"] == [] and summary["schema_path"] == delivered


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


@pytest.mark.parametrize("field", ["base", "start"])
@pytest.mark.parametrize("sha", ["--output=pwned", "C" * 40, "main"], ids=lambda sha: repr(sha)[:12])
def test_validation_refuses_a_revision_that_is_not_a_sha_before_git(tmp_path, field, sha):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report_dir = tmp_path / "validation"
    report_dir.mkdir()
    more = {"start_from": {"branch": "shepherd/5-abc", "sha": sha}} if field == "start" else {}
    run("validation", spec(tmp_path, **more), report_dir, root, base if field == "start" else sha, code=2)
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
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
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


@pytest.mark.parametrize(
    "sha", ["--upload-pack=touch pwned", "C" * 40, "c" * 39, "main", "", None], ids=lambda sha: repr(sha)[:12]
)
def test_invalid_start_sha_is_refused_before_git(tmp_path, sha):
    start_from_spec = spec(tmp_path, start_from={"branch": "shepherd/5-abc", "sha": sha})
    assert run("env", start_from_spec, code=2) == ""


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
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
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
