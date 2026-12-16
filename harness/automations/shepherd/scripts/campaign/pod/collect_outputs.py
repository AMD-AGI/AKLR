import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result import CAMPAIGN_ARTIFACT_FILES, OUTPUT_MAX_BYTES, build_base_result

READ_SECONDS = 60
UNSTARTED_LOG_CHARS = 20000
READ_OUTPUT_SCRIPT = Path(__file__).resolve().with_name("read_output.py")


def collect_campaign_outputs(uid, source, artifact_dir):
    setpriv_args = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    setpriv_args += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = []
    for name in CAMPAIGN_ARTIFACT_FILES:
        with READ_OUTPUT_SCRIPT.open("rb") as script:
            try:
                process_result = subprocess.run(
                    [*setpriv_args, sys.executable, "-I", "-", f"{source}/{name}", str(OUTPUT_MAX_BYTES)],
                    stdin=script,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.environ.get("PATH", os.defpath)},
                    timeout=READ_SECONDS,
                )
            except subprocess.TimeoutExpired:
                continue
        if process_result.returncode == 0 and len(process_result.stdout) <= OUTPUT_MAX_BYTES:
            (artifact_dir / name).write_bytes(process_result.stdout)
            returned.append(name)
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
    unstarted = commands.add_parser("unstarted", help="write the outputs of a campaign that did not start")
    unstarted.add_argument("--spec", required=True)
    unstarted.add_argument("--main-sha", required=True)
    unstarted.add_argument("--reason", required=True)
    unstarted.add_argument("--log", default="")
    unstarted.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.command == "collect":
        if args.uid <= 0:
            parser.error("collect reads as the campaign's user, not root")
        print(json.dumps({"returned": collect_campaign_outputs(args.uid, args.source, Path(args.to))}))
        return 0
    write_unstarted_outputs(args.spec, args.main_sha, args.reason, args.log, Path(args.to))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"collect_outputs.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
