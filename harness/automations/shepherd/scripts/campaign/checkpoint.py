import json
import os
import stat

from campaign.pod.result import CHECKPOINT_MAX_BYTES

KEY_VARIABLE = "SHEPHERD_CHECKPOINT_KEY"
SEALED_FILE = "checkpoint.bin"
LISTING_FILE = "checkpoints.json"
LISTING_MAX_BYTES = 64 << 10
NONCE_BYTES = 12
SEALED_MAX_BYTES = CHECKPOINT_MAX_BYTES + NONCE_BYTES + 16
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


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
    partial = folder / f"{SEALED_FILE}.part"
    try:
        partial.write_bytes(sealed)
        partial.replace(folder / SEALED_FILE)
    finally:
        partial.unlink(missing_ok=True)


def write_listing(checkpoint_dir, listing_path):
    indices = sorted(
        int(path.parent.name)
        for path in checkpoint_dir.glob(f"*/{SEALED_FILE}")
        if path.parent.name.isdigit()
    )
    partial = listing_path.with_name(f"{listing_path.name}.part")
    try:
        partial.write_text(json.dumps(indices) + "\n")
        partial.replace(listing_path)
    finally:
        partial.unlink(missing_ok=True)


def read_listing(listing_path):
    try:
        folder = os.open(listing_path.parent, DIRECTORY_FLAGS)
        try:
            descriptor = os.open(
                listing_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder
            )
        finally:
            os.close(folder)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError(f"{listing_path} is not a file: {error.strerror}") from None
    with os.fdopen(descriptor, "rb") as listing_file:
        status = os.fstat(listing_file.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_size > LISTING_MAX_BYTES:
            raise ValueError(f"{listing_path} is not a file of at most {LISTING_MAX_BYTES} bytes")
        text = listing_file.read(LISTING_MAX_BYTES + 1)
    return parse_listing(text)


def parse_listing(text):
    try:
        indices = json.loads(text)
    except ValueError:
        indices = None
    if not (
        isinstance(indices, list)
        and all(type(index) is int and index >= 0 for index in indices)
        and indices == sorted(set(indices))
    ):
        raise ValueError("metadata is not an ordered list of checkpoint indices")
    return indices


def check_saved(client, resume, campaign_count, listing_path):
    """Refuse a resume unless its run saved the checkpoint of its index."""
    run_id, attempt, index = resume["run_id"], resume["attempt"], resume["index"]
    indices = read_listing(listing_path)
    if indices is None:
        if campaign_count != 1 or index != 0:
            raise ValueError(f"run {run_id} attempt {attempt} lists no saved checkpoints for index {index}")
        find_artifact(client, run_id, attempt)
    elif index not in indices:
        raise ValueError(f"run {run_id} attempt {attempt} saved no checkpoint {index}")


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


def read_sealed(prior_dir, index):
    path = prior_dir / str(index) / SEALED_FILE
    try:
        descriptor = os.open(prior_dir, DIRECTORY_FLAGS)
        for name, flags in (
            (str(index), DIRECTORY_FLAGS),
            (SEALED_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK),
        ):
            parent = descriptor
            try:
                descriptor = os.open(name, flags, dir_fd=parent)
            finally:
                os.close(parent)
        with os.fdopen(descriptor, "rb") as sealed_file:
            status = os.fstat(sealed_file.fileno())
            if stat.S_ISREG(status.st_mode) and status.st_size <= SEALED_MAX_BYTES:
                return sealed_file.read(SEALED_MAX_BYTES + 1)
    except OSError as error:
        raise ValueError(f"{path} is missing or reached through a link: {error.strerror}") from None
    raise ValueError(f"{path} is not a file of at most {SEALED_MAX_BYTES} bytes")


def restore(spec, main_sha, environ, prior_dir, destination):
    from cryptography.exceptions import InvalidTag

    cipher = read_cipher(environ)
    resume = spec["resume"]
    sealed = read_sealed(prior_dir, resume["index"])
    expected = binding(spec, main_sha, environ["GITHUB_REPOSITORY"], **resume)
    try:
        plain = cipher.decrypt(sealed[:NONCE_BYTES], sealed[NONCE_BYTES:], associated_data(expected))
    except InvalidTag:
        raise ValueError(
            f"run {resume['run_id']}'s checkpoint {resume['index']} is not this campaign's"
        ) from None
    destination.write_bytes(plain)
