"""Run the weekly claims in the shared SaFE pod, without runner credentials."""

import io
import json
import os
import re
import shlex
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safe import client, config, ssh


def collect(data, output):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not re.fullmatch(r"results\.json|[\w.-]+\.log", name):
                continue
            with archive.extractfile(member) as source:
                (output / name).write_bytes(source.read())


def main():
    env = os.environ
    temp = Path(env["RUNNER_TEMP"])
    claims = temp / "book-verify"
    output = temp / "book-verify-results"
    output.mkdir()
    head = env["BOOK_HEAD"]
    aiter = json.loads(Path("stack.json").read_text())["aiter"]
    if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (head, aiter)):
        raise ValueError("Book and AITER revisions must be full SHAs")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz", dereference=False) as archive:
        for path in claims.rglob("*"):
            if path.is_symlink():
                raise ValueError("Links in book claims are not supported")
            if path.is_file():
                archive.add(path, arcname=path.relative_to(claims), recursive=False)
    script = Path(__file__).with_name("book.sh").read_text()
    command = (
        "groups=$(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u | grep -vx 0 | paste -sd,); "
        'cd /tmp && exec setpriv --reuid=65534 --regid=65534 --groups="65534${groups:+,$groups}" '
        '--bounding-set=-all --no-new-privs env -i PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" '
        "timeout -k 1m 150m bash -c " + shlex.join([script, "book", env["GITHUB_REPOSITORY"], head, aiter])
    )
    settings = config.read_config(Path(__file__).resolve().parents[2] / "workflows/shared/safe-mcp.md")
    identity = ssh.workload_identity_from_env(env, settings)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        with ssh.open_pod_session(
            client.SafeClient(settings, env), settings, env, *identity, Path(folder)
        ) as (pod, _):
            code, report = pod.run_ssh_command(command, bundle.getvalue(), timeout=155 * 60)
    if code:
        raise RuntimeError(f"Book verification exited {code}")
    collect(report, output)
    result = output / "results.json"
    data = json.loads(result.read_text())
    data.update(
        pr=int(env["BOOK_PR"]),
        round=int(env["BOOK_ROUND"]),
        run_url=f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}",
    )
    result.write_text(json.dumps(data))
    for name in ("manifest.json", "corrections.tsv"):
        if (claims / name).is_file():
            (output / name).write_bytes((claims / name).read_bytes())


if __name__ == "__main__":
    main()
