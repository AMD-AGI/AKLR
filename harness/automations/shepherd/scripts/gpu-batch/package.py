"""What a batch's script needs from a campaign's spec, and the campaign's result. Standard library only:
it runs in the pod before anything is installed.

`package.py specs <specs.json> <dir>` writes each campaign's spec to `<dir>/<id>.json` and prints the IDs.
`package.py env <spec.json>` prints the spec's fields as shell assignments.
`package.py schema <spec.json> <AKLR clone> <dir>` writes the schema file the campaign optimizes under
`<dir>`, at a path shaped like AKLR's, and prints it: the target's Points only (`target.points`, a list of
workload axes; null takes them all), without measurements; for `mode: reoptimize`, emptied of its kernel,
whose files go to `<dir>/starting_kernel/`.
`package.py result <spec.json> <run dir> <AKLR clone> <main SHA>` prints the campaign's result: the stage it
reached, how each step ended, and the files the run left, read as they are. Nothing here is the in-batch
agent's word except `report`, which is labeled as such.
"""

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# In the order a campaign passes them. A campaign's `stage` is the last one it passed.
STAGES = ("prepare", "loop", "finalize", "validated")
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
    if spec["mode"] == "reoptimize":
        sources = schema["kernel"]["sources"]
        if not sources:
            raise ValueError("mode reoptimize needs a schema that has a kernel")
        kernel = out / "starting_kernel"
        kernel.mkdir(parents=True)
        for name in sources:
            shutil.copy(source.parent / name, kernel / Path(name).name)
        schema["kernel"]["sources"] = []
    elif schema["kernel"]["sources"]:
        raise ValueError("mode new needs a schema without a kernel")
    # What was measured on a workload is not part of the problem.
    schema["workloads"] = [{k: w[k] for k in ("axes", "scalars") if k in w} for w in schema["workloads"]]
    # <op>/impls/<language>/<name>/<file>.json, as forge_task reads the op from the path.
    path = out.joinpath(*source.parts[-5:])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path


def result(spec, run, clone, base):
    run, task = Path(run), Path(run) / "task"
    steps = []
    if (run / "stages.jsonl").is_file():
        steps = [json.loads(line) for line in (run / "stages.jsonl").read_text().splitlines() if line.strip()]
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
    passed = {
        "prepare": ended.get("prepare") == 0,
        "loop": loop_log is not None,
        "finalize": bool(files),
        "validated": bool(files)
        and all(code == 0 for code in checks.values())
        and "stress: PASS" in (stress or ""),
    }
    stage = "started"
    for name in STAGES:
        if not passed[name]:
            break
        stage = name
    baseline = task / "baseline.json"
    return {
        "id": spec["id"],
        "target": spec["target"],
        "goal": spec.get("goal"),
        "stage": stage,
        "steps": steps,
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
        # The in-batch agent's own account: read it as a claim, against the fields above.
        "report": tail(run / "report.md", 12000),
        "agent_log_tail": tail(run / "agent.log", 3000),
    }


def main(argv):
    command, *args = argv
    if command == "specs":
        specs, out = json.loads(Path(args[0]).read_text()), Path(args[1])
        for spec in specs:
            (out / f"{spec['id']}.json").write_text(json.dumps(spec))
            print(spec["id"])
        return 0
    spec = json.loads(Path(args[0]).read_text())
    if command == "env":
        target = Path(spec["target"]["schema"])
        values = {
            "CARD": spec["card"],
            "BACKEND": spec["backend"],
            "MODE": spec["mode"],
            "LOOP_HOURS": spec["loop_hours"],
            "MODEL": spec["model"],
            "SCHEMA_PATH": target,
            "NAME": target.parts[-2],
        }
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
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"package.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
