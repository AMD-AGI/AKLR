import base64
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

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
    schema["workloads"] = [{k: w[k] for k in ("axes", "scalars") if k in w} for w in schema["workloads"]]
    path = out.joinpath(*source.parts[-5:])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path


def stages(run):
    path = Path(run) / "stages.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )


def begin(run, clone, now):
    run = Path(run)
    steps = stages(run)
    state = {"FROM": "agent", "RESUMED": 0, "USED_MINUTES": 0}
    if (run / "done").exists():
        return state | {"FROM": "done"}
    prepared = any(step["stage"] == "prepare" and step.get("exit_code") == 0 for step in steps)
    record = run / "agent.json"
    if not prepared or not (Path(clone) / ".git").exists():
        record.write_text(json.dumps({"starts": [now], "used_seconds": 0}))
        return state | {"FROM": "prepare"}
    if any(step["stage"] == "agent" for step in steps):
        return state | {"FROM": "checks"}
    kept = json.loads(record.read_text()) if record.is_file() else {"starts": [], "used_seconds": 0}
    if kept["starts"] and (run / "task/forge_loop.log").is_file():
        written = [path.stat().st_mtime for path in (run / "task").rglob("*") if path.is_file()]
        last = int(max(written, default=0))
        kept["used_seconds"] += max(0, last - max(kept["starts"][-1], kept.get("counted", 0)))
        kept["counted"] = max(last, kept.get("counted", 0))
        state |= {"RESUMED": 1, "USED_MINUTES": kept["used_seconds"] // 60}
    kept["starts"].append(now)
    record.write_text(json.dumps(kept))
    return state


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
        "report": tail(run / "report.md", 12000),
        "agent_log_tail": tail(run / "agent.log", 3000),
    }


def unpack(log, output):
    log, output = Path(log).read_bytes().decode(errors="replace"), Path(output)
    if output.exists():
        raise ValueError(f"{output} exists")
    try:
        lines = json.loads(log)["logs"]
    except (ValueError, KeyError, TypeError):
        lines = log.split("\n")
    lines = [line.rstrip() for line in lines if isinstance(line, str)]

    def marked(pattern):
        return [found.groups() for line in lines if (found := re.fullmatch(pattern, line))]

    done = marked(r"SHEPHERD_DONE (\d+) (\d+) ([0-9a-f]{64})")
    if not done:
        error = marked(r"SHEPHERD_ERROR (.*)")
        raise ValueError(f"the worker has not ended: {error[0][0] if error else 'no SHEPHERD_DONE line'}")
    code, count, checksum = done[-1]
    found = [chunk for (chunk,) in marked(r"SHEPHERD_DATA ([A-Za-z0-9+/=]+)")]
    chunks = found[max(0, len(found) - int(count)) :]
    archive = b"".join(base64.b64decode(chunk, validate=True) for chunk in chunks)
    if len(chunks) != int(count) or hashlib.sha256(archive).hexdigest() != checksum:
        raise ValueError("the log does not hold the output whole: read further back")
    files = []
    try:
        packed = tarfile.open(fileobj=io.BytesIO(archive))
        members = packed.getmembers()
    except tarfile.TarError as error:
        raise ValueError(f"the output is not an archive: {error}") from None
    with packed:
        for member in members:
            path = Path(member.name)
            if not (member.isreg() or member.isdir()) or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{member.name} is not a regular file under the output")
        output.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(dir=output.parent, prefix=output.name + "."))
        try:
            for member in members:
                target = staged / member.name
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(packed.extractfile(member).read())
                files.append(Path(member.name).as_posix())
            staged.rename(output)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
    return {"exit_code": int(code), "sha256": checksum, "files": sorted(files)}


def main(argv):
    command, *args = argv
    if command == "carried":
        batch = os.environ["SHEPHERD_BATCH"]
        carried = json.loads(base64.b64decode(os.environ["SHEPHERD_SPECS"]))
        specs = [{"id": f"{batch}-c{card}", "card": card, **spec} for card, spec in enumerate(carried)]
        Path(args[0]).write_text(json.dumps(specs))
        return 0
    if command == "unpack":
        print(json.dumps(unpack(*args[:2])))
        return 0
    if command == "begin":
        state = begin(args[0], args[1], int(time.time()))
        print("\n".join(f"{name}={value}" for name, value in state.items()))
        return 0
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
    except (OSError, ValueError, KeyError, IndexError, TypeError, tarfile.TarError) as exc:
        print(f"campaign_io.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
