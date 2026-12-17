import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result import (
    CAMPAIGN_ARTIFACT_FILES,
    CHECKPOINT_FILE,
    CHECKPOINT_MAX_BYTES,
    OUTPUT_MAX_BYTES,
    build_base_result,
)

READ_SECONDS = 60
UNSTARTED_LOG_CHARS = 20000
READ_OUTPUT_SCRIPT = Path(__file__).resolve().with_name("read_output.py")
CAMPAIGN_PHASES = ("running", "validating")
PHASES_MAX_BYTES = 4096


def read_as_user(uid, source, max_bytes, stdout):
    setpriv_args = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    setpriv_args += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    with READ_OUTPUT_SCRIPT.open("rb") as script:
        try:
            return subprocess.run(
                [*setpriv_args, sys.executable, "-I", "-", str(source), str(max_bytes)],
                stdin=script,
                stdout=stdout,
                stderr=subprocess.DEVNULL,
                env={"PATH": os.environ.get("PATH", os.defpath)},
                timeout=READ_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return None


def copy_as_user(uid, source, target, max_bytes):
    partial = target.with_name(target.name + ".part")
    with partial.open("wb") as copy:
        process_result = read_as_user(uid, source, max_bytes, copy)
    if process_result is None or process_result.returncode != 0 or partial.stat().st_size > max_bytes:
        partial.unlink()
        return False
    partial.replace(target)
    return True


def read_phases(uid, campaign_dir, ended):
    process_result = read_as_user(uid, f"{campaign_dir}/out/phases", PHASES_MAX_BYTES, subprocess.PIPE)
    recorded = process_result.stdout.split() if process_result and process_result.returncode == 0 else []
    phases = [phase for phase in CAMPAIGN_PHASES if phase.encode() in recorded]
    if ended:
        phases.append("finished")
    return phases


def snapshot_checkpoint(uid, source, checkpoint_dir):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / CHECKPOINT_FILE
    with (checkpoint_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return target.is_file() or copy_as_user(
            uid, f"{source}/{CHECKPOINT_FILE}", target, CHECKPOINT_MAX_BYTES
        )


def collect_campaign_outputs(uid, source, artifact_dir, checkpoint_dir):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = [
        name
        for name in CAMPAIGN_ARTIFACT_FILES
        if copy_as_user(uid, f"{source}/{name}", artifact_dir / name, OUTPUT_MAX_BYTES)
    ]
    if snapshot_checkpoint(uid, source, checkpoint_dir):
        returned.append(CHECKPOINT_FILE)
    return returned


def write_unstarted_outputs(spec_path, main_sha, reason, log, artifact_dir):
    spec = json.loads(Path(spec_path).read_text())
    start = (spec.get("start_from") or {}).get("sha") or main_sha
    text = Path(log).read_text(errors="replace") if log else ""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        text = text.replace(key, "[redacted]")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "result.json").write_text(json.dumps(build_base_result(spec, start)) + "\n")
    (artifact_dir / "changes.patch").write_text("")
    (artifact_dir / "log_tail.txt").write_text(f"{reason}\n{text[-UNSTARTED_LOG_CHARS:]}")


def main(argv):
    parser = argparse.ArgumentParser(description="Take in the pod what a campaign returned, as root.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="read a campaign's returned files as its user")
    collect.add_argument("--uid", type=int, required=True)
    collect.add_argument("--from", dest="source", required=True)
    collect.add_argument("--to", required=True)
    collect.add_argument("--checkpoint-to", required=True)
    snapshot = commands.add_parser("snapshot", help="keep each running campaign's first paused checkpoint")
    snapshot.add_argument("--uid", type=int, required=True)
    snapshot.add_argument("--dirs", required=True, help="a file naming each campaign's directory, in order")
    snapshot.add_argument("--to", required=True)
    phases = commands.add_parser("phases", help="list each campaign's phases: its own, then the root's end")
    phases.add_argument("--uid", type=int, required=True)
    phases.add_argument("--dirs", required=True, help="a file naming each campaign's directory, in order")
    phases.add_argument(
        "--finished", required=True, help="a file run.sh lists each ended campaign's index in"
    )
    unstarted = commands.add_parser("unstarted", help="write the outputs of a campaign that did not start")
    unstarted.add_argument("--spec", required=True)
    unstarted.add_argument("--main-sha", required=True)
    unstarted.add_argument("--reason", required=True)
    unstarted.add_argument("--log", default="")
    unstarted.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.command != "unstarted" and args.uid <= 0:
        parser.error(f"{args.command} reads as the campaign's user, not root")
    if args.command == "snapshot":
        campaign_dirs = Path(args.dirs).read_text().splitlines()
        for index, campaign_dir in enumerate(campaign_dirs):
            if snapshot_checkpoint(args.uid, f"{campaign_dir}/out", Path(args.to) / str(index)):
                print(index)
        return 0
    if args.command == "phases":
        finished = Path(args.finished).read_text().split() if Path(args.finished).is_file() else []
        for index, campaign_dir in enumerate(Path(args.dirs).read_text().splitlines()):
            for phase in read_phases(args.uid, campaign_dir, str(index) in finished):
                print(index, phase)
        return 0
    if args.command == "collect":
        returned = collect_campaign_outputs(args.uid, args.source, Path(args.to), Path(args.checkpoint_to))
        print(json.dumps({"returned": returned}))
        return 0
    write_unstarted_outputs(args.spec, args.main_sha, args.reason, args.log, Path(args.to))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"collect_outputs.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
