"""Run the weekly claims in the shared SaFE pod, without runner credentials."""

import contextlib
import io
import json
import os
import re
import shlex
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.run_on_safe import build_run_url

from safe import client, config, ssh

POD_DIR = "/root/book-verify"
IMAGE_ENVIRON = "/proc/1/environ"
IMAGE_SWITCHES = (
    "ROCM_HOME",
    "ROCM_PATH",
    "SGLANG_USE_AITER",
    "SGLANG_INT4_WEIGHT",
    "SGLANG_MOE_PADDING",
    "SGLANG_ROCM_DISABLE_LINEARQUANT",
    "SGLANG_ROCM_FUSED_DECODE_MLA",
    "SGLANG_USE_ROCM700A",
    "HIP_FORCE_DEV_KERNARG",
    "HSA_NO_SCRATCH_RECLAIM",
    "TORCHINDUCTOR_MAX_AUTOTUNE",
    "TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE",
)


def collect(data, output):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not re.fullmatch(r"results\.json|[\w.-]+\.log", name):
                continue
            with archive.extractfile(member) as source:
                (output / name).write_bytes(source.read())


def run_book(pod, claims, folder, env):
    head = env["BOOK_HEAD"]
    aiter = json.loads(Path("stack.json").read_text())["aiter"]
    if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (head, aiter)):
        raise ValueError("Book and AITER revisions must be full SHAs")
    if claims.is_symlink():
        raise ValueError("Links in book claims are not supported")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz", dereference=False) as archive:
        for path in claims.rglob("*"):
            if path.is_symlink():
                raise ValueError("Links in book claims are not supported")
            if path.is_file():
                archive.add(path, arcname=path.relative_to(claims), recursive=False)
    script = Path(__file__).with_name("book.sh").read_text()
    state = f"/tmp/book-{uuid.uuid4().hex}"
    command = (
        "groups=$(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u | grep -vx 0 | paste -sd,); "
        "mapfile -d '' image_env < <(grep -zE "
        + shlex.quote(f"^({'|'.join(IMAGE_SWITCHES)})=")
        + f" {shlex.quote(IMAGE_ENVIRON)}); "
        'cd /tmp && exec setpriv --reuid=65534 --regid=65534 --groups="65534${groups:+,$groups}" '
        '--bounding-set=-all --no-new-privs env -i PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" '
        '"${image_env[@]}" timeout -k 1m 150m bash -c '
        + shlex.join([script, "book", env["GITHUB_REPOSITORY"], head, aiter, state])
    )
    enter = f"cd {shlex.quote(POD_DIR)} || exit 90\n"
    launch = ssh.start_worker(f"({command}) < claims.tgz > report.tgz", "cat > claims.tgz")
    pod.run_command(
        "starting book checks",
        f"umask 077\nmkdir -p {shlex.quote(POD_DIR)}\n" + enter + launch,
        ssh.START_REPLY,
        bundle.getvalue(),
    )
    # Read the worker's file as the same unprivileged user, including during cancellation.
    snapshot = (
        "setpriv --reuid=65534 --regid=65534 --clear-groups --bounding-set=-all --no-new-privs "
        f"env -i timeout 2 head -c 16777216 {state}/results/results.json 2>/dev/null || :"
    )
    reply = re.compile(rb"(?:" + ssh.WORKER_REPLY.pattern + rb")(?P<snapshot>.*)", re.S)
    output = folder / "results"
    output.mkdir()
    destination = claims.parent / "book-verify-results"

    def publish(data):
        data.update(
            pr=int(env["BOOK_PR"]),
            round=int(env["BOOK_ROUND"]),
            run_url=build_run_url(env, env["GITHUB_RUN_ID"]),
        )
        result = output / "results.json"
        result.write_text(json.dumps(data))
        if destination.exists():
            result.replace(destination / result.name)
            return
        for name in ("manifest.json", "corrections.tsv"):
            if (claims / name).is_file():
                (output / name).write_bytes((claims / name).read_bytes())
        output.rename(destination)
        output.mkdir()

    def checkpoint(raw):
        if not raw:
            return
        try:
            data = json.loads(raw)
        except ValueError:
            return  # A truncated snapshot must not replace the last good one.
        # Leave the infrastructure fallback in place until a test actually ran.
        if (
            isinstance(data, dict)
            and isinstance(entries := data.get("claims"), dict)
            and any(
                isinstance(e, dict) and (e.get("runs") or e.get("status") in ("PASS", "FAIL"))
                for e in entries.values()
            )
        ):
            publish(data)

    try:
        code = pod.wait_for_worker(
            "book checks",
            enter + ssh.worker_status(snapshot),
            reply,
            on_running=lambda s: checkpoint(s["snapshot"]),
        )
        report = folder / "report.tgz"
        pod.download_file(f"{POD_DIR}/report.tgz", report)
        if not report.stat().st_size:
            tail = pod.run_command(
                "reading book failure", enter + "tail -c 2000 run.log", re.compile(rb".*", re.S)
            )
            detail = " ".join(client.redact(tail.group().decode(errors="replace")).split())
            raise client.SafeRequestError(f"book worker exited {code} without results: {detail}")
        collect(report.read_bytes(), output)
        publish(json.loads((output / "results.json").read_text()))
        for log in output.glob("*.log"):
            log.replace(destination / log.name)
    except ssh.RunnerInterrupted:
        # One bounded read before the session revokes its key. The always() upload uses the last good copy.
        with contextlib.suppress(client.SafeRequestError, OSError):
            checkpoint(pod.run_ssh_command(snapshot, timeout=3))
        raise
    return 1 if code is None else code


def main():
    env = os.environ
    temp = Path(env["RUNNER_TEMP"])
    settings = config.read_config(Path(__file__).resolve().parents[2] / "workflows/shared/safe-mcp.md")
    identity = ssh.workload_identity_from_env(env, settings)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        with ssh.open_pod_session(
            client.SafeClient(settings, env), settings, env, *identity, Path(folder)
        ) as (pod, _):
            return run_book(pod, temp / "book-verify", Path(folder), env)


if __name__ == "__main__":
    sys.exit(main())
