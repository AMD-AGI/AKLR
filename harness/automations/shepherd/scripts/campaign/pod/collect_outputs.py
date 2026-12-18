import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result import (
    CAMPAIGN_ARTIFACT_FILES,
    CHECKPOINT_DIGEST_FILE,
    CHECKPOINT_FILE,
    CHECKPOINT_MAX_BYTES,
    LIVE_PHASES,
    OUTPUT_MAX_BYTES,
    build_base_result,
)

READ_SECONDS = 60
UNSTARTED_LOG_CHARS = 20000
READ_OUTPUT_SCRIPT = Path(__file__).resolve().with_name("read_output.py")


def copy_as_user(uid, source, target, max_bytes):
    setpriv_args = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    setpriv_args += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    partial = target.with_name(target.name + ".part")
    with READ_OUTPUT_SCRIPT.open("rb") as script, partial.open("wb") as copy:
        try:
            process_result = subprocess.run(
                [*setpriv_args, sys.executable, "-I", "-", str(source), str(max_bytes)],
                stdin=script,
                stdout=copy,
                stderr=subprocess.DEVNULL,
                env={"PATH": os.environ.get("PATH", os.defpath)},
                timeout=READ_SECONDS,
            )
        except subprocess.TimeoutExpired:
            process_result = None
    if process_result is None or process_result.returncode != 0 or partial.stat().st_size > max_bytes:
        partial.unlink()
        return False
    partial.replace(target)
    return True


def is_removed(path):
    """Whether ``path`` is confirmed gone. Root reads only whether it exists; an error is no confirmation."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    return False


def snapshot_checkpoint(uid, source, checkpoint_dir, final=False):
    """Keep a copy of the campaign's current checkpoint and return its digest, or None without one. While the
    campaign runs, a read that fails keeps the last copy. Once it ended, the copy is read again, and dropped
    only when the campaign removed its checkpoint: a read that fails still keeps the last copy."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target, kept_digest = checkpoint_dir / CHECKPOINT_FILE, checkpoint_dir / CHECKPOINT_DIGEST_FILE
    source_digest = checkpoint_dir / f"source-{CHECKPOINT_DIGEST_FILE}"
    with (checkpoint_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if copy_as_user(uid, f"{source}/{CHECKPOINT_DIGEST_FILE}", source_digest, 65):
            changed = not kept_digest.is_file() or source_digest.read_bytes() != kept_digest.read_bytes()
            # A campaign stopped between writing its checkpoint and its digest leaves the older digest.
            if (final or changed) and copy_as_user(
                uid, f"{source}/{CHECKPOINT_FILE}", target, CHECKPOINT_MAX_BYTES
            ):
                # The copy may be newer than the digest read before it: keep the copy's own digest.
                kept_digest.write_text(hashlib.sha256(target.read_bytes()).hexdigest() + "\n")
        elif final and is_removed(f"{source}/{CHECKPOINT_DIGEST_FILE}"):
            kept_digest.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
        return kept_digest.read_text().strip() if kept_digest.is_file() else None


def collect_campaign_outputs(uid, source, artifact_dir, checkpoint_dir):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = [
        name
        for name in CAMPAIGN_ARTIFACT_FILES
        if copy_as_user(uid, f"{source}/{name}", artifact_dir / name, OUTPUT_MAX_BYTES)
    ]
    if snapshot_checkpoint(uid, source, checkpoint_dir, final=True):
        returned.append(CHECKPOINT_FILE)
    return returned


def write_unstarted_outputs(spec_path, main_sha, reason, log, artifact_dir):
    spec = json.loads(Path(spec_path).read_text())
    text = Path(log).read_text(errors="replace") if log else ""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        text = text.replace(key, "[redacted]")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "result.json").write_text(json.dumps(build_base_result(spec, main_sha)) + "\n")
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
    snapshot = commands.add_parser("snapshot", help="keep each running campaign's current checkpoint")
    snapshot.add_argument("--uid", type=int, required=True)
    snapshot.add_argument("--dirs", required=True, help="a file naming each campaign's directory, in order")
    snapshot.add_argument("--to", required=True)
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
            digest = snapshot_checkpoint(args.uid, f"{campaign_dir}/out", Path(args.to) / str(index))
            if digest:
                print(index, digest)
        phase = Path(args.to) / "phase"
        if campaign_dirs and copy_as_user(args.uid, f"{campaign_dirs[-1]}/out/phase", phase, 32):
            value = phase.read_text(errors="replace").strip()
            if value in LIVE_PHASES:
                print("phase", len(campaign_dirs) - 1, value)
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
