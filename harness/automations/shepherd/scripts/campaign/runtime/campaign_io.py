import hashlib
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
import result as pod_result

STAGES = ("prepare", "loop", "finalize", "validated")
BOOK_DIR = "harness/skills/kernel-optimization-book/"
LOG_TAIL_CHARS = 6000
DEADLINE_MARGIN_MINUTES = 5
AFTER_LOOP_MINUTES = 40
FINAL_CHECK_MINUTES = 15
# Reserve a full search hour, also supported by older pinned engines.
MIN_LOOP_MINUTES = 60
DRIVER_TIMEOUT_SECONDS = 600
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
LOOP_STATE_FILE = "workspace/forge_experiments/run_state.json"
LOOP_STATE_FIELDS = ("session_status", "termination_reason", "iteration")
MAX_VALIDATION_FINDINGS = 50
FINDING_DETAIL_CHARS = 500
TASK_ROOT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
CHECKPOINT_MANIFEST = "checkpoint.json"
CHECKPOINT_FILE_MAX_BYTES = 16 << 20
CHECKPOINT_TASK_FILES = ("baseline.json", "schema.json")
# A finalization resumed from a checkpoint reads the end of the loop's log for its evidence.
CHECKPOINT_LOOP_LOG = "forge_loop.log"
CHECKPOINT_LOOP_LOG_BYTES = 1 << 20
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


def format_budget(slot_minutes, elapsed_seconds, loop_hours, deadline_unix, now):
    elapsed_seconds, deadline_unix, now = map(int, (elapsed_seconds, deadline_unix, now))
    end = now - elapsed_seconds + round(float(slot_minutes) * 60)
    if deadline_unix:
        end = min(end, deadline_unix)
    available = (end - now) // 60 - DEADLINE_MARGIN_MINUTES - AFTER_LOOP_MINUTES
    loop_minutes = min(int(float(loop_hours) * 60), available)
    # No loop hours ask only for the time to finalize a search that has ended.
    if loop_minutes < (MIN_LOOP_MINUTES if float(loop_hours) else 0):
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
    """Replace the last round's checkpoint once the loop exits. A pause for time resumes the loop; any other
    clean ending resumes only the finalization of what it kept. A failed session leaves none."""
    task, output = Path(task), Path(output)
    ending = pod_result.find_loop_ending(read_loop_state(task))
    if int(loop_exit_code):
        status = {"available": False, "reason": f"KernelForge exited {loop_exit_code}", "bytes": None}
    elif ending not in pod_result.COMPLETED_ENDINGS:
        status = {"available": False, "reason": f"the loop did not end cleanly: {ending!r}", "bytes": None}
    else:
        status = archive_task(task, start, output) | {"finalize_only": search_ended(task)}
    if not status["available"]:
        remove_checkpoint(output)
    return status


def search_ended(task):
    """Whether the loop ended for good: a clean ending that is not a pause for time."""
    return pod_result.find_loop_ending(read_loop_state(task)) in pod_result.SEARCH_ENDINGS


def remove_checkpoint(output):
    output.with_name(pod_result.CHECKPOINT_DIGEST_FILE).unlink(missing_ok=True)
    output.unlink(missing_ok=True)


def read_loop_log_tail(task):
    path = task / CHECKPOINT_LOOP_LOG
    if path.is_symlink() or not path.is_file():
        return b""
    with path.open("rb") as log:
        log.seek(max(log.seek(0, os.SEEK_END) - CHECKPOINT_LOOP_LOG_BYTES, 0))
        return log.read(CHECKPOINT_LOOP_LOG_BYTES)


def archive_task(task, start, output):
    if task.name != "task" or not TASK_ROOT_NAME.fullmatch(task.parent.name):
        raise ValueError(f"{task} is not a task under a stable root")
    paths, skipped = checkpoint_paths(task)
    if skipped:
        tracked = set(read_git(task / "workspace", "ls-files", "-z").split("\0"))
        for name in skipped:
            relative = name.removeprefix("workspace/")
            if (
                relative in tracked
                or relative.startswith(".git/")
                or not relative.endswith((".log", ".trace"))
            ):
                return {"available": False, "reason": f"oversized required file: {name}", "bytes": None}
    secrets = [value.encode() for value in (os.environ.get("ANTHROPIC_API_KEY"),) if value]
    loop_log = read_loop_log_tail(task)
    if holds_secret(task, paths, secrets) or any(secret in loop_log for secret in secrets):
        return {"available": False, "reason": "the workspace holds the model gateway key", "bytes": None}
    partial = output.with_name(output.name + ".part")
    digest_partial = output.with_name(pod_result.CHECKPOINT_DIGEST_FILE + ".part")
    manifest = json.dumps({"root": str(task.parent), "start": start}).encode()
    try:
        with tarfile.open(partial, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            info = tarfile.TarInfo(CHECKPOINT_MANIFEST)
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))
            for path in paths:
                archive.add(path, f"task/{path.relative_to(task).as_posix()}", recursive=False)
            info = tarfile.TarInfo(f"task/{CHECKPOINT_LOOP_LOG}")
            info.size = len(loop_log)
            archive.addfile(info, io.BytesIO(loop_log))
        size = partial.stat().st_size
        if size > pod_result.CHECKPOINT_MAX_BYTES:
            return {
                "available": False,
                "reason": f"the checkpoint is over {pod_result.CHECKPOINT_MAX_BYTES} bytes",
                "bytes": size,
            }
        digest = hashlib.sha256(partial.read_bytes()).hexdigest()
        partial.replace(output)
        digest_partial.write_text(digest + "\n")
        digest_partial.replace(output.with_name(pod_result.CHECKPOINT_DIGEST_FILE))
    finally:
        partial.unlink(missing_ok=True)
        digest_partial.unlink(missing_ok=True)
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
    if spec["mode"] == "reoptimize":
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
    if "contract_id" in schema:
        from aklr.core.contract.registry import ContractRegistry

        contract = ContractRegistry.default().for_schema_json(schema)
        point = contract.point_from_json(schema, schema["workloads"][0]["axes"])
        text = contract.narrow(point, workloads=schema["workloads"], kernel=schema["kernel"]).schema_text()
    else:
        text = json.dumps(schema, indent=2) + "\n"
    path.write_text(text)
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


def scored_axes(spec):
    requested = spec["target"].get("points")
    return {axes_key(axes) for axes in requested} if requested is not None else None


def read_git(clone, *args, check=True):
    return subprocess.run(
        ["git", "--literal-pathspecs", "-C", str(clone), *args], capture_output=True, text=True, check=check
    ).stdout


def is_positive_finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= sys.float_info.max


def validation_point(record, evaluation, scored):
    if record is None or not evaluation or evaluation.get("accuracy") not in ("passed", "failed"):
        return None
    verdict, opponent = record.get("verdict"), record.get("versus")
    comparison = record.get("comparison") or {}
    speedup = comparison.get("speedup")
    before, after = comparison.get("opponent_ms"), comparison.get("candidate_ms")
    paired = (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after) > 0
        and all(map(is_positive_finite, before))
        and all(map(is_positive_finite, after))
    )
    if scored and (not isinstance(verdict, str) or not verdict):
        return None
    if scored and evaluation["accuracy"] == "passed":
        # Only baseline comparisons populate the rounded, stored microseconds.
        timed = paired if opponent == "incumbent" else is_positive_finite(evaluation.get("microseconds"))
        if not timed or not is_positive_finite(evaluation.get("speedup")):
            return None
    return {
        "axes": evaluation["axes"],
        "verdict": verdict,
        "accuracy": evaluation["accuracy"],
        "speedup": evaluation.get("speedup"),
        "microseconds": evaluation.get("microseconds"),
        "versus": " ".join(part for part in (opponent, record.get("versus_name")) if part),
        "opponent": opponent,
        "ratio": comparison.get("ratio"),
        "direct_speedup": speedup if is_positive_finite(speedup) else None,
        "opponent_ms": statistics.median(before) if paired else None,
        "candidate_ms": statistics.median(after) if paired else None,
    }


def speedup_summary(values):
    if not all(is_positive_finite(value) for value in values):
        return None
    return {"geomean": statistics.geometric_mean(values), "mean": statistics.mean(values), "min": min(values)}


def score_points(spec, measured):
    wanted = scored_axes(spec)
    points = [point for point in measured if wanted is None or axes_key(point["axes"]) in wanted]
    if (
        not points
        or (wanted and len(points) != len(wanted))
        or any(point["accuracy"] != "passed" for point in measured)
    ):
        return {"original": None, "provider": None}
    opponents = {point["versus"] for point in points}
    comparison = speedup_summary([point["direct_speedup"] for point in points])
    scores = {
        "original": speedup_summary([point.get("original_speedup") for point in points]),
        "provider": None,
    }
    if comparison and len(opponents) == 1:
        versus = points[0]["versus"]
        key = "provider" if versus.partition(" ")[0] in ("baseline", "provider") else "comparison"
        scores[key] = comparison | {"versus": versus}
    return scores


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
    """Confirm requested measurements and near ties in reverse order, keeping each pair intact."""
    sys.path.insert(0, str(Path(forge_task).parent))
    from forge_task import schema, workspace

    original = json.loads(read_git(clone, "show", f"{start}:{spec['target']['schema']}"))
    delivered = schema.load(Path(clone) / summary["schema_path"])
    points = {axes_key(point["axes"]): point for point in summary["points"]}
    if {axes_key(workload.axes) for workload in delivered.workloads} != points.keys():
        raise ValueError("the delivered schema's Points are not the validated Points")
    workloads = delivered.workloads
    # Ranked drivers cache validate by kernel and remove the published schema. Materialize
    # both orders before the first measurement, with independent validation directories.
    with tempfile.TemporaryDirectory() as folder:
        first_runs, reverse_runs = {}, {}
        for field, data in (("original_ms", original), ("delivered_ms", read_json_file(delivered.path))):
            sources = {Path(f["path"]).name: f["content"] for f in data["kernel"]["sources"]}
            for order, runs in (("first", first_runs), ("reverse", reverse_runs)):
                runs[field] = workspace.materialize(
                    delivered,
                    Path(folder) / order / field,
                    aklr_root=Path(clone),
                    language=data["kernel"]["language"],
                    starting_kernel=sources,
                    anchor="start",
                )
        first = {field: bench_times(run, workloads) for field, run in first_runs.items()}
        repeated = spec.get("repeat_benchmark", False) or any(
            abs(ms / first["delivered_ms"][case] - 1) <= 0.03 for case, ms in first["original_ms"].items()
        )
        times = first
        if repeated:
            times = {field: bench_times(run, workloads) for field, run in reversed(reverse_runs.items())}
    for workload in workloads:
        point = points[axes_key(workload.axes)]
        if repeated:
            point["first"] = {field: readings[workload.case_id] for field, readings in first.items()}
        point.update({field: readings[workload.case_id] for field, readings in times.items()})
        point["original_speedup"] = point["original_ms"] / point["delivered_ms"]
    return {"available": True, "repeated": repeated, "reason": None}


def measured_points(validators, path, workloads, wanted):
    bench = next((v for v in validators if v.get("name") == "bench"), {})
    records = unique_by_axes(
        (r for r in bench.get("records") or [] if r.get("schema_path") == path),
        lambda record: record["workload"]["axes"],
    )
    evaluations = unique_by_axes(
        ((bench.get("evaluations") or {}).get(path) or {}).values(), lambda evaluation: evaluation["axes"]
    )
    points, missing = [], []
    for workload in workloads:
        axes = workload["axes"]
        key = axes_key(axes)
        point = validation_point(records.get(key, {}), evaluations.get(key), wanted is None or key in wanted)
        if point is None:
            missing.append(axes)
        else:
            points.append(point)
    return points, missing


def compare_provider(clone, head, path, workloads, spec):
    # With no --base AKLR benchmarks the contract provider, including on incumbent Points.
    with tempfile.TemporaryDirectory() as out:
        bench = subprocess.run(
            [sys.executable, "-m", "aklr", "validate", "--validators", "bench", "--out", out, path],
            cwd=clone,
            stdout=sys.stderr,
            timeout=DRIVER_TIMEOUT_SECONDS,
        )
        report = read_json_file(Path(out) / "report.json")
    if not report or report["head_sha"] != head or report["base_sha"] is not None:
        raise ValueError("no provider report for this candidate")
    # AKLR writes verified timings even when no workload clears its admission bar.
    if bench.returncode:
        codes = {f["code"] for v in report["validators"] for f in v.get("findings", [])}
        if bench.returncode != 1 or codes != {"no_qualifying_workload"}:
            bench.check_returncode()
    points, missing = measured_points(report["validators"], path, workloads, scored_axes(spec))
    score = score_points(spec, points)["provider"]
    if missing or not score:
        raise ValueError("incomplete provider measurements")
    return points, score


def summarize_validation(spec, report_dir, clone, base, forge_task=None):
    target_schema_path = spec["target"]["schema"]
    target_path = PurePosixPath(target_schema_path)
    if not isinstance(base, str) or not SHA_PATTERN.fullmatch(base):
        raise ValueError("base is not a full lowercase commit sha")
    delivered_dir = (target_path.parents[3] / "impls" / spec["backend"] / target_path.parent.name).as_posix()
    workloads = json.loads(read_git(clone, "show", f"{base}:{target_schema_path}"))["workloads"]
    changed = read_git(clone, "diff", "--name-only", "--diff-filter=d", base, "HEAD", "--", delivered_dir)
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
    summary["points"], summary["missing_points"] = measured_points(
        validators, delivered_schema_path, workloads, scored_axes(spec)
    )
    if summary["missing_points"]:
        summary["problems"].append(
            f"{len(summary['missing_points'])} of the schema's {len(workloads)} Points have no complete measurement"
            f" of {delivered_schema_path} in the report"
        )
    if summary["problems"] or any(p["accuracy"] != "passed" for p in summary["points"]):
        return summary
    reoptimize = spec["mode"] == "reoptimize"
    if forge_task and reoptimize:
        try:
            summary["original_comparison"] = compare_original(spec, summary, clone, base, forge_task)
        except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            summary["original_comparison"] = {
                "available": False,
                "repeated": False,
                "reason": f"{type(error).__name__}: {error}"[:FINDING_DETAIL_CHARS],
            }
    summary["scored"] = score_points(spec, summary["points"])
    if forge_task and not reoptimize and not summary["scored"]["provider"]:
        try:
            summary["provider_points"], summary["scored"]["provider"] = compare_provider(
                clone, head, delivered_schema_path, workloads, spec
            )
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            summary["provider_error"] = str(error)[:FINDING_DETAIL_CHARS]
    return summary


def build_campaign_result(spec, run, clone, base):
    run, task = Path(run), Path(run) / "task"
    steps = read_stage_log(run)
    stage_exit_codes = {step["stage"]: step.get("exit_code") for step in steps}
    loop_log = read_tail(task / "forge_loop.log")
    finalize = read_tail(task / "workspace/forge_experiments/finalize.md")
    # Even a failed clone must return the stages and logs already recorded.
    head = read_git(clone, "rev-parse", "--verify", "HEAD", check=False).strip()
    commits = read_git(clone, "rev-list", "--reverse", f"{base}..HEAD", check=False).splitlines()
    files = read_git(clone, "diff", "--name-only", base, "HEAD", check=False).splitlines()
    first_files = read_git(clone, "diff", "--name-only", base, commits[0]).splitlines() if commits else []
    checks = {name: stage_exit_codes.get(name) for name in pod_result.CHECKS}
    stress = read_tail(run / "stress.log", 2000)
    loop_exit = read_json_file(run / "loop.json")
    loop_exit_code = loop_exit.get("exit_code") if isinstance(loop_exit, dict) else None
    # A failed resume can leave the previous pause on disk. Only carry its failure signal.
    loop_state = read_loop_state(task) if loop_exit_code is not None else None
    if loop_exit_code and loop_state and loop_state.get("termination_reason") not in pod_result.LOOP_FAILURES:
        loop_state = None
    if loop_state and loop_state.get("termination_reason") == "roofline_target_met":
        # Keep the native evidence with the result even when the full log is unavailable later.
        loop_state["roofline"] = [
            line.strip()
            for line in (loop_log or "").splitlines()
            if "ROOFLINE TARGET MET" in line or "[roofline]" in line
        ]
    passed = {
        "prepare": stage_exit_codes.get("prepare") == 0,
        "loop": loop_exit_code == 0 and loop_state is not None,
        "finalize": any(not name.startswith(BOOK_DIR) for name in files),
        "validated": all(code == 0 for code in checks.values()) and "stress: PASS" in (stress or ""),
    }
    stage = "started"
    for name in STAGES:
        if not passed[name]:
            break
        stage = name
    checkpoint = read_json_file(run / "checkpoint.json") or {"available": False, "reason": "not written"}
    return pod_result.build_base_result(spec, base) | {
        "stage": stage,
        "loop": loop_state,
        "loop_started": (run / "loop.json").exists(),
        "loop_exit_code": loop_exit_code,
        "candidate": (read_tail(run / "candidate", 64) or "").strip() or None,
        "checkpoint": checkpoint,
        "knowledge_commit": commits[0]
        if first_files and all(name.startswith(BOOK_DIR) for name in first_files)
        else None,
        "steps": steps,
        "head": head or None,
        "commits": len(commits),
        "changed_files": files,
        "checks": checks,
        "validation": read_json_file(run / "validation.json"),
        "baseline": read_json_file(task / "baseline.json"),
        "publish": read_tail(task / "publish.txt", 2000),
        "validate_tail": read_tail(run / "validate.log"),
        "stress_tail": stress,
        "prepare_tail": read_tail(run / "prepare.log", 2000),
        "baseline_stress_tail": read_tail(run / "baseline_stress.log", 2000),
        "export_check_tail": read_tail(run / "export_check.log", 2000),
        "forge_loop_tail": loop_log,
        "finalize_tail": finalize,
        "report": read_tail(run / "report.md", 12000),
        "agent_log_tail": read_tail(run / "agent.log", 3000),
    }


def main(argv):
    command, *args = argv
    if command == "budget":
        print(format_budget(*args))
        return 0
    if command == "candidate":
        task, output, previous = args
        state_path = Path(task) / LOOP_STATE_FILE
        if state_path.with_name("run.json").is_file() and not os.environ.get("HYPERLOOM_SHA"):
            from kernelforge.utils.campaign import Campaign

            best = Campaign(Path(task) / "workspace").best()
            iteration, commit = best["iter"], best["commit"]
        else:
            best = (read_json_file(state_path) or {}).get("best") or {}
            iteration, commit = best.get("iteration"), best.get("commit_hash")
        # An incomplete state cannot prove that there is no pending candidate.
        if type(iteration) is not int:
            return 0
        if iteration == 0:
            print("unchanged")
        elif iteration > 0 and SHA_PATTERN.fullmatch(commit or ""):
            Path(output).write_text(commit)
            if commit == previous:
                print("unchanged")
        return 0
    if command == "loop-status":
        state = read_loop_state(args[0]) or {}
        reason = state.get("termination_reason")
        print(reason if reason in pod_result.LOOP_FAILURES else state.get("session_status") or "none")
        return 0
    if command == "checkpoint":
        print(json.dumps(write_checkpoint(*args)))
        return 0
    if command == "round-checkpoint":
        print(json.dumps(archive_task(Path(args[0]), args[1], Path(args[2]))))
        return 0
    if command == "search-ended":
        print("ended" if search_ended(args[0]) else "open")
        return 0
    if command == "finalized":
        # A finalized campaign no longer needs the checkpoint kept only to redo its finalization.
        if search_ended(args[0]):
            remove_checkpoint(Path(args[1]))
        return 0
    if command == "restore":
        print(restore_checkpoint(*args))
        return 0
    spec = json.loads(Path(args[0]).read_text())
    legacy = "slug" not in spec
    if command == "env":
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
            **({"MODE": spec["mode"]} if legacy else {}),
            "LOOP_HOURS": spec["loop_hours"],
            "MODEL": spec["model"],
        }
        if legacy:
            target = Path(spec["target"]["schema"])
            values.update(SCHEMA_PATH=target, NAME=target.parts[-2])
        if spec.get("validated_candidate"):
            values["VALIDATED_CANDIDATE"] = spec["validated_candidate"]
        if spec.get("resume") is not None:
            values["RESUME"] = 1
        print("\n".join(f"{name}={shlex.quote(str(value))}" for name, value in values.items()))
    elif command == "schema":
        print(write_target_schema(spec, args[1], args[2]))
    elif command == "result":
        result = build_campaign_result(spec, *args[1:4])
        if legacy:
            result["ended"] = pod_result.find_loop_ending(result["loop"])
            result["failure"] = pod_result.find_failure(result["steps"], result["ended"])
        print(json.dumps(result))
    elif command == "validation":
        if legacy:
            spec.setdefault("repeat_benchmark", bool(spec.get("goal")))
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
