import json
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
from result import CHECKS, build_base_result, find_failure, find_loop_ending

STAGES = ("prepare", "loop", "finalize", "validated")
BOOK_DIR = "harness/skills/kernel-optimization-book/"
LOG_TAIL_CHARS = 6000
DEADLINE_MARGIN_MINUTES = 5
AFTER_LOOP_MAX_MINUTES = 75
MIN_LOOP_MINUTES = 20
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
LOOP_STATE_FILE = "workspace/forge_experiments/run_state.json"
LOOP_STATE_FIELDS = ("session_status", "termination_reason", "iteration")
MAX_VALIDATION_FINDINGS = 50
FINDING_DETAIL_CHARS = 500


def read_tail(path, size=LOG_TAIL_CHARS):
    path = Path(path)
    return path.read_text(errors="replace")[-size:] if path.is_file() else None


def loop_budget(slot_minutes, elapsed_seconds, loop_hours):
    after_loop_minutes = min(slot_minutes // 3, AFTER_LOOP_MAX_MINUTES)
    remaining_minutes = (slot_minutes * 60 - DEADLINE_MARGIN_MINUTES * 60 - elapsed_seconds) // 60
    return min(int(loop_hours * 60), remaining_minutes - after_loop_minutes), after_loop_minutes


def format_budget(slot_minutes, elapsed_seconds, loop_hours):
    loop_minutes, after_loop_minutes = loop_budget(int(slot_minutes), int(elapsed_seconds), float(loop_hours))
    if loop_minutes < MIN_LOOP_MINUTES:
        return "no-time"
    agent_minutes = loop_minutes + after_loop_minutes - DEADLINE_MARGIN_MINUTES
    return f"{agent_minutes} {round(loop_minutes / 60, 2)}"


def write_target_schema(spec, clone, output_dir):
    target, output_dir = spec["target"], Path(output_dir)
    source = Path(clone) / target["schema"]
    schema = json.loads(source.read_text())
    points = target.get("points")
    if spec["mode"] == "reoptimize" or (spec.get("start_from") and schema["kernel"]["sources"]):
        sources = schema["kernel"]["sources"]
        if not sources:
            raise ValueError("mode reoptimize needs a schema that has a kernel")
        kernel = output_dir / "starting_kernel"
        kernel.mkdir(parents=True)
        for file in sources:
            (kernel / Path(file["path"]).name).write_text(file["content"])
        schema["kernel"]["sources"] = []
    elif schema["kernel"]["sources"]:
        raise ValueError("mode new needs a schema without a kernel")
    schema["workloads"] = [
        {key: workload[key] for key in ("axes", "scalars") if key in workload}
        for workload in schema["workloads"]
    ]
    path = output_dir / target["schema"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    if points is not None:
        (output_dir / "points.json").write_text(json.dumps(points) + "\n")
    return path


def read_stage_log(run):
    path = Path(run) / "stages.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )


def read_json_file(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_loop_state(task):
    path = Path(task) / LOOP_STATE_FILE
    if not path.is_file():
        return None
    state = read_json_file(path)
    if not isinstance(state, dict):
        return {}
    return {field: state.get(field) for field in LOOP_STATE_FIELDS}


def summarize_finding(finding):
    workload = finding.get("workload")
    return {
        "code": finding.get("code"),
        "schema_path": finding.get("schema_path"),
        "workload": workload.get("axes") if isinstance(workload, dict) else None,
        "detail": str(finding.get("detail"))[:FINDING_DETAIL_CHARS],
    }


def axes_key(axes):
    return json.dumps(axes, sort_keys=True)


def is_complete_point(record, evaluation):
    accuracy = evaluation.get("accuracy")
    timed = evaluation.get("speedup") is not None and evaluation.get("microseconds") is not None
    return (
        isinstance(record.get("verdict"), str)
        and bool(record["verdict"])
        and accuracy in ("passed", "failed")
        and (accuracy == "failed" or timed)
    )


def read_git(clone, *args):
    return subprocess.run(
        ["git", "--literal-pathspecs", "-C", str(clone), *args], capture_output=True, text=True, check=True
    ).stdout


def summarize_validation(spec, report_dir, clone, base):
    target_schema_path = spec["target"]["schema"]
    target_path = PurePosixPath(target_schema_path)
    start_from = spec.get("start_from")
    start_rev = start_from["sha"] if start_from else base
    for name, rev in (("start_from.sha", start_rev), ("base", base)):
        if not isinstance(rev, str) or not SHA_PATTERN.fullmatch(rev):
            raise ValueError(f"{name} is not a full lowercase commit sha")
    delivered_dir = (target_path.parents[3] / "impls" / spec["backend"] / target_path.parent.name).as_posix()
    workloads = json.loads(read_git(clone, "show", f"{start_rev}:{target_schema_path}"))["workloads"]
    changed = read_git(
        clone, "diff", "--name-only", "--diff-filter=d", start_rev, "HEAD", "--", delivered_dir
    )
    delivered = [
        path
        for path in changed.splitlines()
        if PurePosixPath(path).parent.as_posix() == delivered_dir and path.endswith(".json")
    ]
    delivered_schema_path = delivered[0] if len(delivered) == 1 else None
    summary = {
        "schema_path": delivered_schema_path,
        "head": None,
        "base": None,
        "validators": {},
        "findings": [],
        "findings_total": 0,
        "points": [],
        "missing_points": [workload["axes"] for workload in workloads],
        "problems": [],
    }
    report = read_json_file(Path(report_dir) / "report.json")
    if not isinstance(report, dict):
        summary["problems"].append("aklr validate wrote no report.json")
        return summary
    head = read_git(clone, "rev-parse", "HEAD").strip()
    validators = report.get("validators") or []
    findings = [finding for validator in validators for finding in validator.get("findings") or []]
    summary |= {
        "head": report.get("head_sha"),
        "base": report.get("base_sha"),
        "validators": {validator.get("name"): validator.get("status") for validator in validators},
        "findings": [summarize_finding(finding) for finding in findings[:MAX_VALIDATION_FINDINGS]],
        "findings_total": len(findings),
    }
    if summary["head"] != head:
        summary["problems"].append(f"the report is not of HEAD {head}")
    if summary["base"] != base:
        summary["problems"].append(f"the report is not against {base}")
    if not delivered:
        summary["problems"].append(f"no schema under {delivered_dir} was changed")
        return summary
    if len(delivered) > 1:
        summary["problems"].append(
            f"more than one schema under {delivered_dir} was changed: {', '.join(delivered)}"
        )
        return summary
    bench = next((validator for validator in validators if validator.get("name") == "bench"), {})
    records = {
        axes_key(record["workload"]["axes"]): record
        for record in bench.get("records") or []
        if record.get("schema_path") == delivered_schema_path
    }
    evaluations = {
        axes_key(evaluation["axes"]): evaluation
        for evaluation in ((bench.get("evaluations") or {}).get(delivered_schema_path) or {}).values()
    }
    summary["missing_points"] = []
    for workload in workloads:
        axes = workload["axes"]
        record, evaluation = records.get(axes_key(axes)), evaluations.get(axes_key(axes))
        if record is None or evaluation is None or not is_complete_point(record, evaluation):
            summary["missing_points"].append(axes)
            continue
        summary["points"].append(
            {
                "axes": axes,
                "verdict": record.get("verdict"),
                "accuracy": evaluation.get("accuracy"),
                "speedup": evaluation.get("speedup"),
                "microseconds": evaluation.get("microseconds"),
                "versus": " ".join(
                    part for part in (record.get("versus"), record.get("versus_name")) if part
                ),
                "ratio": (record.get("comparison") or {}).get("ratio"),
            }
        )
    if summary["missing_points"]:
        summary["problems"].append(
            f"{len(summary['missing_points'])} of the schema's {len(workloads)} Points have no complete measurement"
            f" of {delivered_schema_path} in the report"
        )
    return summary


def build_campaign_result(spec, run, clone, base):
    run, task = Path(run), Path(run) / "task"
    steps = read_stage_log(run)
    stage_exit_codes = {step["stage"]: step.get("exit_code") for step in steps}
    loop_log = read_tail(task / "forge_loop.log")
    finalize = read_tail(task / "workspace/forge_experiments/finalize.md")
    commits = subprocess.run(
        ["git", "-C", str(clone), "rev-list", "--count", f"{base}..HEAD"], capture_output=True, text=True
    ).stdout.strip()
    files = subprocess.run(
        ["git", "-C", str(clone), "diff", "--name-only", base, "HEAD"], capture_output=True, text=True
    ).stdout.split()
    checks = {name: stage_exit_codes.get(name) for name in CHECKS}
    stress = read_tail(run / "stress.log", 2000)
    non_book_files = [file for file in files if not file.startswith(BOOK_DIR)]
    loop_state = read_loop_state(task)
    first = subprocess.run(
        ["git", "-C", str(clone), "rev-list", "--reverse", f"{base}..HEAD"], capture_output=True, text=True
    ).stdout.split()[:1]
    first_commit_files = (
        first
        and subprocess.run(
            ["git", "-C", str(clone), "diff", "--name-only", base, first[0]], capture_output=True, text=True
        ).stdout.split()
    )
    passed = {
        "prepare": stage_exit_codes.get("prepare") == 0,
        "loop": loop_state is not None,
        "finalize": bool(non_book_files),
        "validated": bool(non_book_files)
        and all(code == 0 for code in checks.values())
        and "stress: PASS" in (stress or ""),
    }
    stage = "started"
    for name in STAGES:
        if not passed[name]:
            break
        stage = name
    baseline = task / "baseline.json"
    head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True)
    ended = find_loop_ending(loop_state)
    return build_base_result(spec, base) | {
        "stage": stage,
        "ended": ended,
        "loop": loop_state,
        "failure": find_failure(steps, ended),
        "knowledge_commit": first[0]
        if first_commit_files and all(file.startswith(BOOK_DIR) for file in first_commit_files)
        else None,
        "steps": steps,
        "head": head.stdout.strip() or None,
        "commits": int(commits or 0),
        "changed_files": files,
        "checks": checks,
        "validation": read_json_file(run / "validation.json"),
        "baseline": json.loads(baseline.read_text()) if baseline.is_file() else None,
        "publish": read_tail(task / "publish.txt", 2000),
        "validate_tail": read_tail(run / "validate.log"),
        "stress_tail": stress,
        "prepare_tail": read_tail(run / "prepare.log", 2000),
        "baseline_stress_tail": read_tail(run / "baseline_stress.log", 2000),
        "export_check_tail": read_tail(run / "export_check.log", 2000),
        "forge_loop_tail": loop_log,
        "finalize_tail": finalize,
        "knowledge_patch": (task / "knowledge_patch/knowledge_patch.diff").is_file(),
        "report": read_tail(run / "report.md", 12000),
        "agent_log_tail": read_tail(run / "agent.log", 3000),
    }


def main(argv):
    command, *args = argv
    if command == "budget":
        print(format_budget(*args))
        return 0
    spec = json.loads(Path(args[0]).read_text())
    if command == "env":
        target = Path(spec["target"]["schema"])
        values = {
            "BACKEND": spec["backend"],
            "MODE": spec["mode"],
            "LOOP_HOURS": spec["loop_hours"],
            "MODEL": spec["model"],
            "SCHEMA_PATH": target,
            "NAME": target.parts[-2],
        }
        if spec.get("start_from"):
            sha = spec["start_from"]["sha"]
            if not isinstance(sha, str) or not SHA_PATTERN.fullmatch(sha):
                raise ValueError("start_from.sha is not a full lowercase commit sha")
            values |= {"START_FROM": spec["start_from"]["branch"], "START_SHA": sha}
        print("\n".join(f"{name}={shlex.quote(str(value))}" for name, value in values.items()))
    elif command == "schema":
        print(write_target_schema(spec, args[1], args[2]))
    elif command == "result":
        print(json.dumps(build_campaign_result(spec, *args[1:4])))
    elif command == "validation":
        summary = summarize_validation(spec, *args[1:4])
        print(json.dumps(summary))
        return 1 if summary["problems"] else 0
    else:
        raise ValueError(f"unknown command {command}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"campaign_io.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
