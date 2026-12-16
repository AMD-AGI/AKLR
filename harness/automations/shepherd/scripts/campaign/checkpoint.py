import json
import os
import subprocess
import zipfile

from campaign.pod.result import CHECKPOINT_MAX_BYTES
from github.api import GitHubClient
from github.run_on_safe import is_strict_integer

KEY_VARIABLE = "SHEPHERD_CHECKPOINT_KEY"
SEALED_FILE = "checkpoint.bin"
NONCE_BYTES = 12
SEALED_MAX_BYTES = CHECKPOINT_MAX_BYTES + NONCE_BYTES + 16
ARTIFACT_OVERHEAD_BYTES = 64 << 10
DOWNLOAD_SECONDS = 1800


def artifact_name(attempt):
    return f"campaign-checkpoint-{attempt}"


def read_cipher(environ):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    try:
        key = bytes.fromhex(environ.get(KEY_VARIABLE, ""))
    except ValueError:
        key = b""
    if len(key) != 32:
        raise ValueError(f"{KEY_VARIABLE} is not 64 hexadecimal digits")
    return AESGCM(key)


def binding(spec, main_sha, repository, run_id, attempt, index):
    return {
        "repository": repository,
        "run_id": run_id,
        "attempt": attempt,
        "index": index,
        "issue": spec["issue"],
        "goal": spec.get("goal"),
        "target": spec["target"],
        "mode": spec["mode"],
        "backend": spec["backend"],
        "max_rounds": spec.get("max_rounds"),
        "roofline_target": spec.get("roofline_target"),
        "main_sha": main_sha,
    }


def associated_data(manifest):
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def seal(path, spec, main_sha, environ, index, checkpoint_dir):
    cipher = read_cipher(environ)
    if path.is_symlink() or not path.is_file():
        raise ValueError("did not come back as a regular file")
    if not 0 < path.stat().st_size <= CHECKPOINT_MAX_BYTES:
        raise ValueError(f"is empty or larger than {CHECKPOINT_MAX_BYTES} bytes")
    run_id, attempt = int(environ["GITHUB_RUN_ID"]), int(environ["GITHUB_RUN_ATTEMPT"])
    bound = binding(spec, main_sha, environ["GITHUB_REPOSITORY"], run_id, attempt, index)
    nonce = os.urandom(NONCE_BYTES)
    sealed = nonce + cipher.encrypt(nonce, path.read_bytes(), associated_data(bound))
    path.unlink()
    folder = checkpoint_dir / str(index)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SEALED_FILE).write_bytes(sealed)


def find_artifact(client, run_id, attempt):
    name = artifact_name(attempt)
    listed = client.request("GET", f"/actions/runs/{run_id}/artifacts?name={name}")
    artifacts = [
        item
        for item in (listed or {}).get("artifacts", [])
        if item.get("name") == name and not item.get("expired")
    ]
    if len(artifacts) != 1:
        raise ValueError(f"run {run_id} has {len(artifacts)} unexpired artifacts {name}, not one")
    return artifacts[0]


def download_artifact(client, artifact, max_bytes, archive_path):
    size = artifact.get("size_in_bytes")
    if not is_strict_integer(artifact.get("id")) or not is_strict_integer(size) or not 0 < size <= max_bytes:
        raise ValueError(f"artifact {artifact.get('name')} is not 1 to {max_bytes} bytes")
    path = f"repos/{client.repository}/actions/artifacts/{artifact['id']}/zip"
    gh_environ = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": os.environ.get("HOME", "/"),
        "GH_TOKEN": client.token,
    }
    with open(archive_path, "wb") as archive:
        fetched = subprocess.run(
            ["timeout", "--kill-after=10", str(DOWNLOAD_SECONDS), "gh", "api", path],
            stdin=subprocess.DEVNULL,
            stdout=archive,
            stderr=subprocess.DEVNULL,
            env=gh_environ,
        )
    if fetched.returncode:
        raise ValueError(f"gh api {path}: exit {fetched.returncode}")
    if archive_path.stat().st_size > max_bytes:
        raise ValueError(f"artifact {artifact['name']} is larger than {max_bytes} bytes")


def restore(spec, main_sha, environ, work_dir, max_campaigns, destination):
    from cryptography.exceptions import InvalidTag

    cipher = read_cipher(environ)
    resume = spec["resume"]
    client = GitHubClient(environ)
    archive_path = work_dir / f"checkpoint-{resume['run_id']}-{resume['attempt']}.zip"
    if not archive_path.exists():
        artifact = find_artifact(client, resume["run_id"], resume["attempt"])
        max_bytes = max_campaigns * (SEALED_MAX_BYTES + ARTIFACT_OVERHEAD_BYTES)
        download_artifact(client, artifact, max_bytes, archive_path)
    name = f"{resume['index']}/{SEALED_FILE}"
    try:
        with zipfile.ZipFile(archive_path) as packed:
            member = packed.getinfo(name)
            if member.is_dir() or member.file_size > SEALED_MAX_BYTES:
                raise ValueError(f"{name} is not a file of at most {SEALED_MAX_BYTES} bytes")
            with packed.open(member) as source:
                sealed = source.read(SEALED_MAX_BYTES + 1)
    except (zipfile.BadZipFile, KeyError) as error:
        raise ValueError(f"the checkpoint artifact has no readable {name}: {error}") from None
    expected = binding(spec, main_sha, client.repository, **resume)
    try:
        plain = cipher.decrypt(sealed[:NONCE_BYTES], sealed[NONCE_BYTES:], associated_data(expected))
    except InvalidTag:
        raise ValueError(
            f"run {resume['run_id']}'s checkpoint {resume['index']} is not this campaign's"
        ) from None
    destination.write_bytes(plain)
