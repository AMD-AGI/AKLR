import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
from result import CHECKS, build_base_result, find_failure

STAGES = ("prepare", "loop", "finalize", "validated")
ENDINGS = ("gate", "plateau", "rounds", "hours", "crashed")
BOOK_DIR = "harness/skills/kernel-optimization-book/"
LOG_TAIL_CHARS = 6000
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


def read_tail(path, size=LOG_TAIL_CHARS):
    path = Path(path)
    return path.read_text(errors="replace")[-size:] if path.is_file() else None


def write_target_schema(spec, clone, output_dir):
    target, output_dir = spec["target"], Path(output_dir)
    source = Path(clone) / target["schema"]
    schema = json.loads(source.read_text())
    points = target.get("points")
    if points is not None:
        if any(point not in [workload.get("axes") for workload in schema["workloads"]] for point in points):
            raise ValueError("target.points names axes the schema has no workload for")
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
    path = output_dir.joinpath(*source.parts[-5:])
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
    stop_reason = read_tail(run / "ended", 40)
    if stop_reason is None and loop_log is not None and stage_exit_codes.get("agent") == 0:
        stop_reason = "hours"
    stop_reason = (stop_reason or "").strip()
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
        "loop": loop_log is not None,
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
    ended = stop_reason if stop_reason in ENDINGS else None
    return build_base_result(spec, base) | {
        "stage": stage,
        "ended": ended,
        "failure": find_failure(steps, ended),
        "knowledge_commit": first[0]
        if first_commit_files and all(file.startswith(BOOK_DIR) for file in first_commit_files)
        else None,
        "steps": steps,
        "head": head.stdout.strip() or None,
        "commits": int(commits or 0),
        "changed_files": files,
        "checks": checks,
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
    else:
        raise ValueError(f"unknown command {command}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"campaign_io.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
