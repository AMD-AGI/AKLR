import io
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
from result import CHECKPOINT_MAX_BYTES, CHECKS, build_base_result, find_failure, find_loop_ending

STAGES = ("prepare", "loop", "finalize", "validated")
BOOK_DIR = "harness/skills/kernel-optimization-book/"
LOG_TAIL_CHARS = 6000
DEADLINE_MARGIN_MINUTES = 5
AFTER_LOOP_MINUTES = 40
FINAL_CHECK_MINUTES = 15
# The pinned KernelForge CLI rejects --max-hours below 1.0.
MIN_LOOP_MINUTES = 60
DRIVER_TIMEOUT_SECONDS = 600
# A ratio this close to 1.0 is measured once more before it counts as faster or slower.
REPEAT_BAND = 0.03
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
LOOP_STATE_FILE = "workspace/forge_experiments/run_state.json"
LOOP_STATE_FIELDS = ("session_status", "termination_reason", "iteration")
MAX_VALIDATION_FINDINGS = 50
FINDING_DETAIL_CHARS = 500
TASK_ROOT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
TIME_PAUSES = ("budget_exhausted", "round_budget_exhausted")
CHECKPOINT_MANIFEST = "checkpoint.json"
CHECKPOINT_FILE_MAX_BYTES = 16 << 20
CHECKPOINT_TASK_FILES = ("baseline.json", "schema.json")
# Caches, build output and KernelForge's copied Hyperloom examples are rebuilt or not needed on resume.
CHECKPOINT_SKIPPED_DIRS = {
    ".forge_task_reference",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "aiter_cache",
    "build",
    "flydsl_cache",
    "jit_cache",
}
CHECKPOINT_SKIPPED_SUFFIXES = (".pyc", ".pyo")
MAX_SKIPPED_FILES = 50


def read_tail(path, size=LOG_TAIL_CHARS):
    path = Path(path)
    return path.read_text(errors="replace")[-size:] if path.is_file() else None


def loop_budget(slot_minutes, elapsed_seconds, loop_hours):
    remaining_minutes = (slot_minutes * 60 - DEADLINE_MARGIN_MINUTES * 60 - elapsed_seconds) // 60
    return min(int(loop_hours * 60), remaining_minutes - AFTER_LOOP_MINUTES), AFTER_LOOP_MINUTES


def format_budget(slot_minutes, elapsed_seconds, loop_hours, deadline_unix, now):
    slot_minutes, elapsed_seconds, deadline_unix, now = map(
        int, (slot_minutes, elapsed_seconds, deadline_unix, now)
    )
    loop_minutes, after_loop_minutes = loop_budget(slot_minutes, elapsed_seconds, float(loop_hours))
    end = now - elapsed_seconds + slot_minutes * 60
    if deadline_unix:
        request_minutes = (deadline_unix - now) // 60 - after_loop_minutes - DEADLINE_MARGIN_MINUTES
        loop_minutes = min(loop_minutes, request_minutes)
        end = min(end, deadline_unix)
    if loop_minutes < MIN_LOOP_MINUTES:
        return "no-time"
    agent_deadline = end - (DEADLINE_MARGIN_MINUTES + FINAL_CHECK_MINUTES) * 60
    return f"{round(loop_minutes / 60, 2)} {now + loop_minutes * 60} {agent_deadline}"


def read_deadline(value):
    if value is None:
        return 0
    if not isinstance(value, str):
        raise ValueError("deadline is not an ISO time")
    deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("deadline has no UTC offset")
    return int(deadline.timestamp())


def is_reach(goal):
    return re.search(r"\bReach\b", goal or "") is not None


def read_roofline_target(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("roofline_target is not a fraction from 0 to 1")
    return str(float(value)) if value else "0"


def checkpoint_paths(task):
    skipped = []
    paths = [task / name for name in CHECKPOINT_TASK_FILES if (task / name).is_file()]
    for directory, subdirs, files in os.walk(task / "workspace"):
        directory = Path(directory)
        subdirs[:] = sorted(
            name for name in subdirs if name not in CHECKPOINT_SKIPPED_DIRS and not name.endswith(".egg-info")
        )
        paths.append(directory)
        links = [name for name in subdirs if (directory / name).is_symlink()]
        for name in sorted(files + links):
            path = directory / name
            if path.suffix in CHECKPOINT_SKIPPED_SUFFIXES:
                continue
            if not path.is_symlink() and path.stat().st_size > CHECKPOINT_FILE_MAX_BYTES:
                skipped.append(path.relative_to(task).as_posix())
                continue
            paths.append(path)
    return paths, skipped


def holds_secret(task, paths, secrets):
    objects = subprocess.run(
        ["git", "-C", str(task / "workspace"), "cat-file", "--batch-all-objects", "--batch"],
        capture_output=True,
        check=True,
    ).stdout
    contents = [objects, *(path.read_bytes() for path in paths if path.is_file() and not path.is_symlink())]
    return any(secret in content for secret in secrets for content in contents)


def write_checkpoint(task, start, output, loop_exit_code):
    task, output = Path(task), Path(output)
    if int(loop_exit_code):
        return {"available": False, "reason": f"KernelForge exited {loop_exit_code}", "bytes": None}
    if task.name != "task" or not TASK_ROOT_NAME.fullmatch(task.parent.name):
        raise ValueError(f"{task} is not a task under a stable root")
    state = read_loop_state(task) or {}
    reason = state.get("termination_reason")
    if state.get("session_status") != "paused" or reason not in TIME_PAUSES:
        return {"available": False, "reason": f"the loop did not pause for time: {reason!r}", "bytes": None}
    paths, skipped = checkpoint_paths(task)
    secrets = [value.encode() for value in (os.environ.get("ANTHROPIC_API_KEY"),) if value]
    if holds_secret(task, paths, secrets):
        return {"available": False, "reason": "the workspace holds the model gateway key", "bytes": None}
    partial = output.with_name(output.name + ".part")
    manifest = json.dumps({"root": str(task.parent), "start": start}).encode()
    try:
        with tarfile.open(partial, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            info = tarfile.TarInfo(CHECKPOINT_MANIFEST)
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))
            for path in paths:
                archive.add(path, f"task/{path.relative_to(task).as_posix()}", recursive=False)
        size = partial.stat().st_size
        if size > CHECKPOINT_MAX_BYTES:
            return {
                "available": False,
                "reason": f"the checkpoint is over {CHECKPOINT_MAX_BYTES} bytes",
                "bytes": size,
            }
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return {"available": True, "reason": None, "bytes": size, "skipped": skipped[:MAX_SKIPPED_FILES]}


def write_wrappers(task, aklr_root, backend, forge_task):
    sys.path.insert(0, str(Path(forge_task).parent))
    from forge_task import workspace

    run = workspace.Run.at(task)
    start, resume = workspace.forge_loop_commands(
        run,
        aklr_root=Path(aklr_root),
        language=backend,
        gpu_target="gfx950",
        anchored=run.baseline_json.is_file(),
    )
    workspace.write_script(run.start_script, start)
    workspace.write_script(run.resume_script, resume)


def restore_checkpoint(archive_path, parent, start, backend, forge_task):
    if not hasattr(tarfile, "data_filter"):
        raise ValueError("this Python cannot extract a checkpoint safely")
    parent = Path(parent)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        manifest_member = archive.getmember(CHECKPOINT_MANIFEST)
        if not manifest_member.isfile() or manifest_member.size > 1 << 16:
            raise ValueError("the checkpoint manifest is not a small file")
        manifest = json.loads(archive.extractfile(manifest_member).read())
        root = Path(manifest["root"])
        if root.parent != parent or not TASK_ROOT_NAME.fullmatch(root.name):
            raise ValueError(f"the checkpoint's root is not under {parent}")
        if manifest["start"] != start:
            raise ValueError(f"the checkpoint starts from {manifest['start']}, not {start}")
        task_members = [member for member in members if member.name != CHECKPOINT_MANIFEST]
        for member in task_members:
            if not member.name.startswith("task/") or not (
                member.isfile() or member.isdir() or member.issym()
            ):
                raise ValueError(f"the checkpoint holds {member.name!r}, which is not a task file")
            if member.size > CHECKPOINT_FILE_MAX_BYTES:
                raise ValueError(f"the checkpoint's {member.name} is over {CHECKPOINT_FILE_MAX_BYTES} bytes")
        parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(mode=0o700)
        archive.extractall(root, members=task_members, filter="data")
    write_wrappers(root / "task", root / "clone", backend, forge_task)
    return root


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


def unique_by_axes(items, read_axes):
    unique = {}
    for item in items:
        key = axes_key(read_axes(item))
        unique[key] = None if key in unique else item
    return unique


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


def is_positive_finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= sys.float_info.max


def direct_speedup(record):
    value = (record.get("comparison") or {}).get("speedup")
    return float(value) if is_positive_finite(value) else None


def speedup_summary(values):
    if not all(is_positive_finite(value) for value in values):
        return None
    return {"geomean": statistics.geometric_mean(values), "min": min(values)}


def score_points(spec, summary):
    requested = spec["target"].get("points")
    wanted = {axes_key(axes) for axes in requested} if requested else None
    points = [point for point in summary["points"] if wanted is None or axes_key(point["axes"]) in wanted]
    validated = (
        points
        and not summary["problems"]
        and len(points) == len(wanted or summary["points"])
        and all(point["accuracy"] == "passed" for point in points)
    )
    if not validated:
        return {"original": None, "provider": None}
    opponents = {point["versus"] for point in points}
    provider = speedup_summary([point["direct_speedup"] for point in points])
    return {
        "original": speedup_summary([point.get("original_speedup") for point in points]),
        "provider": provider | {"versus": points[0]["versus"]} if provider and len(opponents) == 1 else None,
    }


def bench_times(run, workloads):
    bench = subprocess.run(
        [sys.executable, str(run.driver), "--bench-mode"],
        cwd=run.workspace,
        capture_output=True,
        text=True,
        timeout=DRIVER_TIMEOUT_SECONDS,
        check=True,
    )
    times = {
        case: float(ms) for case, ms in re.findall(r"^case_ms: (\S+) ([0-9.]+)$", bench.stdout, re.MULTILINE)
    }
    if not all(is_positive_finite(times.get(workload.case_id)) for workload in workloads):
        raise ValueError("the driver did not time every Point")
    return {workload.case_id: times[workload.case_id] for workload in workloads}


def compare_original(spec, summary, clone, start, forge_task):
    """AKLR may time a replacement against the provider baseline even on reoptimization: time both sources on the
    task's driver, and once more in reverse order for a Reach goal or when a Point is within REPEAT_BAND of a tie."""
    sys.path.insert(0, str(Path(forge_task).parent))
    from forge_task import schema, workspace

    original = json.loads(read_git(clone, "show", f"{start}:{spec['target']['schema']}"))
    delivered = schema.load(Path(clone) / summary["schema_path"])
    points = {axes_key(point["axes"]): point for point in summary["points"]}
    measured = {axes_key(workload.axes): workload.case_id for workload in delivered.workloads}
    if measured.keys() != points.keys():
        raise ValueError("the delivered schema's Points are not the validated Points")
    runs = {}
    with tempfile.TemporaryDirectory() as folder:
        for field, data in (("original_ms", original), ("delivered_ms", read_json_file(delivered.path))):
            sources = {Path(f["path"]).name: f["content"] for f in data["kernel"]["sources"]}
            runs[field] = workspace.materialize(
                delivered,
                Path(folder) / field,
                aklr_root=Path(clone),
                language=data["kernel"]["language"],
                starting_kernel=sources,
                anchor="start",
            )
        times = {field: bench_times(run, delivered.workloads) for field, run in runs.items()}
        repeated = is_reach(spec.get("goal")) or any(
            abs(times["original_ms"][workload.case_id] / times["delivered_ms"][workload.case_id] - 1)
            <= REPEAT_BAND
            for workload in delivered.workloads
        )
        if repeated:
            for field in reversed(runs):
                again = bench_times(runs[field], delivered.workloads)
                times[field] = {case: min(ms, again[case]) for case, ms in times[field].items()}
    for key, case in measured.items():
        points[key] |= {field: field_times[case] for field, field_times in times.items()}
        points[key]["original_speedup"] = points[key]["original_ms"] / points[key]["delivered_ms"]
    return {"available": True, "repeated": repeated, "reason": None}


def summarize_validation(spec, report_dir, clone, base, forge_task=None):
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
        "scored": {"original": None, "provider": None},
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
    records = unique_by_axes(
        (
            record
            for record in bench.get("records") or []
            if record.get("schema_path") == delivered_schema_path
        ),
        lambda record: record["workload"]["axes"],
    )
    evaluations = unique_by_axes(
        ((bench.get("evaluations") or {}).get(delivered_schema_path) or {}).values(),
        lambda evaluation: evaluation["axes"],
    )
    summary["missing_points"] = []
    for workload in workloads:
        axes = workload["axes"]
        key = axes_key(axes)
        record, evaluation = records.get(key), evaluations.get(key)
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
                "opponent": record.get("versus"),
                "ratio": (record.get("comparison") or {}).get("ratio"),
                "direct_speedup": direct_speedup(record),
            }
        )
    if summary["missing_points"]:
        summary["problems"].append(
            f"{len(summary['missing_points'])} of the schema's {len(workloads)} Points have no complete measurement"
            f" of {delivered_schema_path} in the report"
        )
    if forge_task and spec["mode"] == "reoptimize" and not summary["problems"]:
        try:
            summary["original_comparison"] = compare_original(spec, summary, clone, start_rev, forge_task)
        except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            summary["original_comparison"] = {
                "available": False,
                "repeated": False,
                "reason": f"{type(error).__name__}: {error}"[:FINDING_DETAIL_CHARS],
            }
    summary["scored"] = score_points(spec, summary)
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
    loop_exit = read_json_file(run / "loop.json")
    loop_exit_code = loop_exit.get("exit_code") if isinstance(loop_exit, dict) else None
    # A state left by an earlier session, or by a session that failed, is not this run's ending.
    loop_state = read_loop_state(task) if loop_exit_code == 0 else None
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
    checkpoint = read_json_file(run / "checkpoint.json") or {"available": False, "reason": "not written"}
    return build_base_result(spec, base) | {
        "stage": stage,
        "ended": ended,
        "loop": loop_state,
        "loop_exit_code": loop_exit_code,
        "checkpoint": checkpoint,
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
    if command == "loop-status":
        print((read_loop_state(args[0]) or {}).get("session_status") or "none")
        return 0
    if command == "checkpoint":
        print(json.dumps(write_checkpoint(*args)))
        return 0
    if command == "restore":
        print(restore_checkpoint(*args))
        return 0
    spec = json.loads(Path(args[0]).read_text())
    if command == "env":
        target = Path(spec["target"]["schema"])
        goal, max_rounds = spec.get("goal") or "", spec.get("max_rounds", 0)
        if not isinstance(goal, str):
            raise ValueError("goal is not text")
        if type(max_rounds) is not int or max_rounds < 0:
            raise ValueError("max_rounds is not a whole number")
        if not isinstance(spec["id"], str) or not TASK_ROOT_NAME.fullmatch(spec["id"]):
            raise ValueError("id is not letters, digits and hyphens")
        values = {
            "ID": spec["id"],
            "GOAL": goal,
            "DEADLINE_UNIX": read_deadline(spec.get("deadline")),
            "MAX_ROUNDS": max_rounds,
            "ROOFLINE_TARGET": read_roofline_target(spec.get("roofline_target", 0)),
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
        if spec.get("resume") is not None:
            values["RESUME"] = 1
        print("\n".join(f"{name}={shlex.quote(str(value))}" for name, value in values.items()))
    elif command == "schema":
        print(write_target_schema(spec, args[1], args[2]))
    elif command == "result":
        print(json.dumps(build_campaign_result(spec, *args[1:4])))
    elif command == "validation":
        summary = summarize_validation(spec, *args[1:])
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
        tarfile.TarError,
    ) as exc:
        print(f"campaign_io.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
