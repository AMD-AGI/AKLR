import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

STAGES = ("prepare", "loop", "finalize", "validated")
ENDINGS = ("gate", "plateau", "rounds", "hours", "crashed")
BOOK = "harness/skills/kernel-optimization-book/"
TAIL = 6000


def tail(path, size=TAIL):
    path = Path(path)
    return path.read_text(errors="replace")[-size:] if path.is_file() else None


def schema_file(spec, clone, out):
    target, out = spec["target"], Path(out)
    source = Path(clone) / target["schema"]
    schema = json.loads(source.read_text())
    points = target.get("points")
    if points is not None:
        kept = [w for w in schema["workloads"] if w.get("axes") in points]
        if len(kept) != len(points):
            raise ValueError("target.points names axes the schema has no workload for")
        schema["workloads"] = kept
    if spec["mode"] == "reoptimize" or (spec.get("start_from") and schema["kernel"]["sources"]):
        sources = schema["kernel"]["sources"]
        if not sources:
            raise ValueError("mode reoptimize needs a schema that has a kernel")
        kernel = out / "starting_kernel"
        kernel.mkdir(parents=True)
        for file in sources:  # each {path, content}: the schema holds its kernel's files inline
            (kernel / Path(file["path"]).name).write_text(file["content"])
        schema["kernel"]["sources"] = []
    elif schema["kernel"]["sources"]:
        raise ValueError("mode new needs a schema without a kernel")
    schema["workloads"] = [{k: w[k] for k in ("axes", "scalars") if k in w} for w in schema["workloads"]]
    path = out.joinpath(*source.parts[-5:])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path


def carry(clone, remote, sha):
    """Check the clone out at sha, the tip of the branch a campaign starts from, fetched from remote."""
    git = ["git", "-C", str(clone)]
    for attempt in range(1, 4):
        fetched = subprocess.run([*git, "fetch", "-q", remote, sha], capture_output=True, text=True)
        if fetched.returncode == 0 or attempt == 3:
            break
        time.sleep(int(os.environ.get("RETRY_PAUSE", "20")) * attempt)
    checked = subprocess.run([*git, "checkout", "-q", "--detach", sha], capture_output=True, text=True)
    if fetched.returncode or checked.returncode:
        said = (fetched.stderr + checked.stderr).strip()[-300:]
        raise ValueError(f"the campaign cannot start from {sha} of {remote}: {said}")
    return f"started from {sha}"


def stages(run):
    path = Path(run) / "stages.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )


def result(spec, run, clone, base):
    run, task = Path(run), Path(run) / "task"
    steps = stages(run)
    ended = {step["stage"]: step.get("exit_code") for step in steps}
    loop_log = tail(task / "forge_loop.log")
    finalize = tail(task / "workspace/forge_experiments/finalize.md")
    commits = subprocess.run(
        ["git", "-C", str(clone), "rev-list", "--count", f"{base}..HEAD"], capture_output=True, text=True
    ).stdout.strip()
    files = subprocess.run(
        ["git", "-C", str(clone), "diff", "--name-only", base, "HEAD"], capture_output=True, text=True
    ).stdout.split()
    checks = {name: ended.get(name) for name in ("export-check", "validate", "stress")}
    stress = tail(run / "stress.log", 2000)
    kernel = [file for file in files if not file.startswith(BOOK)]
    why = tail(run / "ended", 40)
    if why is None and loop_log is not None and ended.get("agent") == 0:
        why = "hours"
    why = (why or "").strip()
    first = subprocess.run(
        ["git", "-C", str(clone), "rev-list", "--reverse", f"{base}..HEAD"], capture_output=True, text=True
    ).stdout.split()[:1]
    learned = (
        first
        and subprocess.run(
            ["git", "-C", str(clone), "diff", "--name-only", base, first[0]], capture_output=True, text=True
        ).stdout.split()
    )
    passed = {
        "prepare": ended.get("prepare") == 0,
        "loop": loop_log is not None,
        "finalize": bool(kernel),
        "validated": bool(kernel)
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
    return {
        "id": spec["id"],
        "issue": spec.get("issue"),
        "target": spec["target"],
        "start": base,
        "start_from": spec.get("start_from"),
        "stage": stage,
        "ended": why if why in ENDINGS else None,
        "knowledge_commit": first[0] if learned and all(file.startswith(BOOK) for file in learned) else None,
        "steps": steps,
        "head": head.stdout.strip() or None,
        "commits": int(commits or 0),
        "changed_files": files,
        "checks": checks,
        "baseline": json.loads(baseline.read_text()) if baseline.is_file() else None,
        "publish": tail(task / "publish.txt", 2000),
        "validate_tail": tail(run / "validate.log"),
        "stress_tail": stress,
        "export_check_tail": tail(run / "export_check.log", 2000),
        "forge_loop_tail": loop_log,
        "finalize_tail": finalize,
        "knowledge_patch": (task / "knowledge_patch/knowledge_patch.diff").is_file(),
        "report": tail(run / "report.md", 12000),
        "agent_log_tail": tail(run / "agent.log", 3000),
    }


def main(argv):
    command, *args = argv
    if command == "carry":
        print(carry(*args[:3]))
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
            values |= {"START_FROM": spec["start_from"]["branch"], "START_SHA": spec["start_from"]["sha"]}
        print("\n".join(f"{name}={shlex.quote(str(value))}" for name, value in values.items()))
    elif command == "schema":
        print(schema_file(spec, args[1], args[2]))
    elif command == "result":
        print(json.dumps(result(spec, *args[1:4])))
    else:
        raise ValueError(f"unknown command {command}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"campaign_io.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
