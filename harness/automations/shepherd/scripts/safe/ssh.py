import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safe import workload

POD_POLL_INTERVAL_SECONDS = 30
POD_WAIT_SECONDS = workload.PENDING_TIMEOUT_SECONDS + 5 * 60
PENDING_TIMEOUT_MESSAGE = "the workload has been pending longer than its pending timeout"
MAX_RETRY_ATTEMPTS = 20
SSH_TIMEOUT_SECONDS = 600
KEY_MARKER_PREFIX = "aklr-shepherd:"
KEY_PAGE_SIZE = 100
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
SSH_COMMAND_PATTERN = re.compile(
    r"ssh -o ServerAliveInterval=[0-9]{1,5} (?P<user>[A-Za-z0-9_.-]+)@(?P<host>[a-z0-9.-]+) -p (?P<port>[0-9]{1,5})"
)
SSH_USER_PATTERN = re.compile(
    r"(?P<user>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<pod>[A-Za-z0-9][A-Za-z0-9_-]*)\."
    r"(?P<container>[A-Za-z0-9][A-Za-z0-9_.-]*)\.(?P<shell>[A-Za-z0-9][A-Za-z0-9_-]*)\."
    r"(?P<workspace>[A-Za-z0-9][A-Za-z0-9_-]*)"
)
PUBLIC_KEY_BODY_PATTERN = re.compile(r"[A-Za-z0-9+/]+={0,2}")
OPENSSH_UNREADABLE_PATH_PATTERN = re.compile(r'["\\\x00-\x1f]|\$\{')
NON_RETRYABLE_ERROR_PATTERN = re.compile(
    r"Host key verification failed|REMOTE HOST IDENTIFICATION HAS CHANGED|no matching host key type"
    r"|Permission denied|No such file or directory|not a regular file"
)


class RunnerInterrupted(BaseException):
    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class SshConnectionError(workload.SafeTransientError):
    pass


def log_message(text, to_stdout=False, script="ssh.py"):
    print(workload.redact(f"{script}: {text}"), file=sys.stdout if to_stdout else sys.stderr, flush=True)


def retry_transient_errors(operation, operation_fn):
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        try:
            return operation_fn()
        except workload.SafeTransientError as error:
            if attempt == MAX_RETRY_ATTEMPTS:
                raise workload.SafeRequestError(
                    f"{operation}: {attempt} attempts failed, the last: {error}"
                ) from None
            log_message(f"{operation}: {error}; trying again")
            time.sleep(POD_POLL_INTERVAL_SECONDS)


def workload_name_from_env(environ, attempt_variable):
    run_id, attempt = environ.get("GITHUB_RUN_ID", ""), environ.get(attempt_variable, "")
    if not workload.RUN_ID_PATTERN.fullmatch(run_id) or not workload.RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError(f"GITHUB_RUN_ID or {attempt_variable} is not a whole number of at least 1")
    return workload.workload_name(run_id, attempt)


def workload_identity_from_env(environ):
    workload_id = environ.get("WORKLOAD_ID", "")
    if not workload.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    return workload_id, workload_name_from_env(environ, "GITHUB_RUN_ATTEMPT")


def load_pinned_gateways(environ):
    hosts = set()
    for line in environ.get("SHEPHERD_SAFE_KNOWN_HOSTS", "").splitlines():
        fields = line.split()
        if len(fields) >= 3 and not fields[0].startswith(("#", "@")):
            hosts.update(fields[0].split(","))
    if not hosts:
        raise ValueError("SHEPHERD_SAFE_KNOWN_HOSTS has no known_hosts entry")
    return hosts


def openssh_path(path):
    text = str(path)
    if OPENSSH_UNREADABLE_PATH_PATTERN.search(text):
        raise ValueError(f"{text} has a quote, backslash, control character or ${{, which ssh cannot take")
    return text.replace("%", "%%")


def parse_ssh_command(text, pod_id, workspace, safe_host, gateways):
    match = SSH_COMMAND_PATTERN.fullmatch(text) if isinstance(text, str) else None
    user = SSH_USER_PATTERN.fullmatch(match["user"]) if match else None
    if not user:
        raise workload.SafeRequestError(
            f"the pod's sshCommand {text!r} is not ssh -o ServerAliveInterval=<s> <user>@<host> -p <port>"
        )
    host, port = match["host"], match["port"]
    wrong = []
    if user["pod"] != pod_id:
        wrong.append(f"its pod is {user['pod']!r}, not {pod_id!r}")
    if user["workspace"] != workspace:
        wrong.append(f"its workspace is {user['workspace']!r}, not {workspace!r}")
    if user["shell"] != "bash":
        wrong.append(f"its shell is {user['shell']!r}, not bash")
    if host != safe_host:
        wrong.append(f"its host is {host!r}, not SaFE's {safe_host!r}")
    elif (f"[{host}]:{port}" if port != "22" else host) not in gateways:
        wrong.append(f"known_hosts pins no key for {host} port {port}")
    if wrong:
        raise workload.SafeRequestError(f"the pod's sshCommand is not this pod's: {'; '.join(wrong)}")
    return match["user"], host, port


def stopped_for_pending_timeout(workload_details):
    conditions = workload_details.get("conditions")
    return (
        workload_details.get("phase") == "Stopped"
        and not workload_details.get("startTime")
        and isinstance(conditions, list)
        and any(
            isinstance(condition, dict)
            and condition.get("type") == "AdminStopped"
            and condition.get("status") == "True"
            and condition.get("message") == PENDING_TIMEOUT_MESSAGE
            for condition in conditions
        )
    )


def resolve_ssh_target(workload_details, workload_id, config, gateways):
    phase = workload_details.get("phase")
    if stopped_for_pending_timeout(workload_details):
        raise workload.SafeRequestError(
            f"{workload_details['displayName']} waited in SaFE's queue longer than its pending timeout of "
            f"{workload.PENDING_TIMEOUT_SECONDS} seconds: its pod never started"
        )
    if phase in workload.TERMINAL_WORKLOAD_PHASES:
        raise workload.SafeRequestError(f"workload {workload_id} is {phase}: its pod will not run")
    pods = workload_details.get("pods") or []
    if not isinstance(pods, list) or not all(isinstance(pod, dict) for pod in pods) or len(pods) > 1:
        raise workload.SafeRequestError(f"workload {workload_id} has not one pod")
    if phase != "Running" or not pods or pods[0].get("phase") != "Running" or not pods[0].get("sshCommand"):
        return None
    safe_host = urllib.parse.urlsplit(config["url"]).hostname
    target = parse_ssh_command(
        pods[0]["sshCommand"], pods[0].get("podId"), workload_details["workspaceId"], safe_host, gateways
    )
    return pods[0]["podId"], target


def wait_for_pod(args, environ):
    config = workload.read_config(args.config)
    workload_id, workload_name = workload_identity_from_env(environ)
    gateways = load_pinned_gateways(environ)
    api_client = workload.WorkflowApiClient(config, environ, enable_github=False)
    last, deadline = None, time.monotonic() + POD_WAIT_SECONDS

    def fetch_before_deadline():
        if time.monotonic() >= deadline:
            raise workload.SafeRequestError(
                f"{workload_name} did not run with SSH within {POD_WAIT_SECONDS // 60} minutes"
            )
        return workload.fetch_verified_workload(api_client, config, workload_id, workload_name)

    try:
        while True:
            workload_details = retry_transient_errors(
                f"reading workload {workload_id}", fetch_before_deadline
            )
            ready = resolve_ssh_target(workload_details, workload_id, config, gateways)
            if ready:
                log_message(
                    f"pod {ready[0]} of {workload_name} is ready: it runs and takes SSH", to_stdout=True
                )
                return 0
            pods = workload_details.get("pods") or []
            state = (workload_details.get("phase"), *[pod.get("phase") for pod in pods])
            if state != last:
                log_message(
                    f"{workload_name} is {' / pod '.join(str(part) for part in state)}; waiting",
                    to_stdout=True,
                )
                last = state
            time.sleep(POD_POLL_INTERVAL_SECONDS)
    except workload.SafeRequestError as error:
        log_message(f"refused: {error}")
        return 1


class PodSshClient:
    def __init__(self, target, key_file, known_hosts_file, environment):
        self.user, self.host, self.port = target
        self.key_file, self.environment = str(key_file), environment
        self.known_hosts_file = str(known_hosts_file)

    def ssh_options(self):
        settings = (
            f'IdentityFile="{openssh_path(self.key_file)}"',
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            f'UserKnownHostsFile="{openssh_path(self.known_hosts_file)}"',
            "GlobalKnownHostsFile=/dev/null",
            "HostKeyAlgorithms=rsa-sha2-512,rsa-sha2-256",
            "ConnectTimeout=30",
            "ServerAliveInterval=60",
            "ServerAliveCountMax=3",
            "LogLevel=ERROR",
        )
        return ["-F", "/dev/null", *(part for item in settings for part in ("-o", item))]

    def run_subprocess(self, argv, data=b""):
        try:
            process_result = subprocess.run(
                argv, input=data, capture_output=True, env=self.environment, timeout=SSH_TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired:
            raise SshConnectionError(f"{argv[0]} did not end within {SSH_TIMEOUT_SECONDS} seconds") from None
        stderr = process_result.stderr.decode(errors="replace").strip()[-300:]
        return process_result.returncode, process_result.stdout, stderr

    def raise_transfer_error(self, tool, exit_code, stderr):
        if NON_RETRYABLE_ERROR_PATTERN.search(stderr):
            raise workload.SafeRequestError(f"{tool}: {stderr}")
        raise SshConnectionError(stderr or f"{tool} exited {exit_code}")

    def run_ssh_command(self, command, data=b""):
        exit_code, stdout, stderr = self.run_subprocess(
            ["ssh", "-T", *self.ssh_options(), "-p", self.port, f"{self.user}@{self.host}", command], data
        )
        if exit_code == 255:
            self.raise_transfer_error("ssh", exit_code, stderr)
        return exit_code, stdout

    def read_reply(self, command, data, reply):
        exit_code, stdout = self.run_ssh_command(command, data)
        if exit_code != 0:
            return exit_code, None
        match = reply.fullmatch(stdout)
        if not match:
            raise SshConnectionError(f"the pod's reply is incomplete or malformed ({len(stdout)} bytes)")
        return exit_code, match

    def run_command(self, operation, command, reply, data=b""):
        exit_code, match = retry_transient_errors(operation, lambda: self.read_reply(command, data, reply))
        if exit_code != 0:
            raise workload.SafeRequestError(f"{operation}: the pod's command exited {exit_code}")
        return match

    def download_file(self, remote_path, local_path):

        def copy():
            exit_code, _, stderr = self.run_subprocess(
                [
                    "scp",
                    *self.ssh_options(),
                    "-P",
                    self.port,
                    f"{self.user}@{self.host}:{remote_path}",
                    str(local_path),
                ]
            )
            if exit_code != 0:
                self.raise_transfer_error("scp", exit_code, stderr)

        retry_transient_errors(f"fetching {remote_path}", copy)


def list_public_keys(api_client):
    keys, offset, total = [], 0, None
    while total is None or offset < total:
        query = urllib.parse.urlencode({"limit": KEY_PAGE_SIZE, "offset": offset})
        _, listed = api_client.request_safe("GET", f"/publickeys?{query}")
        listed = listed if isinstance(listed, dict) else {}
        total, items = listed.get("totalCount"), listed.get("items") or []
        if not workload.is_strict_integer(total) or not isinstance(items, list):
            raise workload.SafeRequestError("GET /api/v1/publickeys: not a list of keys")
        if offset < total and not items:
            raise workload.SafeRequestError("GET /api/v1/publickeys: fewer keys than it counts")
        keys.extend(item for item in items if isinstance(item, dict))
        offset += len(items)
    return keys


def delete_public_keys(api_client, key_filter):
    deleted = []
    for key in list_public_keys(api_client):
        if key_filter(key) and workload.is_strict_integer(key.get("id")):
            api_client.request_safe("DELETE", f"/publickeys/{key['id']}")
            deleted.append(key["id"])
    return deleted


def key_owner_filter(marker):

    def is_attempt_key(key):
        public_key = key.get("publicKey")
        parts = public_key.split(" ") if isinstance(public_key, str) else []
        return (
            key.get("description") == marker
            and len(parts) == 3
            and parts[0] == "ssh-ed25519"
            and PUBLIC_KEY_BODY_PATTERN.fullmatch(parts[1]) is not None
            and parts[2] == marker
        )

    return is_attempt_key


def stop_on_signal(signum, frame):
    raise RunnerInterrupted(signum)


def register_public_key(api_client, work_dir, marker, environment, registered):
    key_file = work_dir / "id_ed25519"
    argv = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", marker, "-f", str(key_file)]
    process_result = subprocess.run(argv, capture_output=True, env=environment, timeout=60)
    if process_result.returncode != 0:
        raise workload.SafeRequestError(f"ssh-keygen exited {process_result.returncode}")
    public_key = key_file.with_name("id_ed25519.pub").read_text(encoding="utf-8").strip()
    registered.append(public_key)
    body = {"name": marker, "description": marker, "publicKey": public_key}
    retry_transient_errors(
        "registering the SSH key", lambda: api_client.request_safe("POST", "/publickeys", body)
    )
    return key_file


@contextlib.contextmanager
def open_pod_session(api_client, config, environ, workload_id, workload_name, work_dir):
    gateways = load_pinned_gateways(environ)
    openssh_path(work_dir)
    known_hosts_file = work_dir / "known_hosts"
    known_hosts_file.write_text(environ["SHEPHERD_SAFE_KNOWN_HOSTS"], encoding="utf-8")
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop_on_signal)
    registered, failing = [], False
    try:
        workload_details = retry_transient_errors(
            f"reading workload {workload_id}",
            lambda: workload.fetch_verified_workload(api_client, config, workload_id, workload_name),
        )
        ready = resolve_ssh_target(workload_details, workload_id, config, gateways)
        if not ready:
            raise workload.SafeRequestError(f"pod {workload_name} does not run with an sshCommand")
        environment = {"PATH": environ.get("PATH") or os.defpath, "HOME": str(work_dir), "LC_ALL": "C.UTF-8"}
        marker = f"{KEY_MARKER_PREFIX}{workload_name}"
        key_file = register_public_key(api_client, work_dir, marker, environment, registered)
        yield PodSshClient(ready[1], key_file, known_hosts_file, environment), ready[0]
    except BaseException:
        failing = True
        raise
    finally:
        for signum in STOP_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
        try:
            for public_key in registered:
                try:
                    removed = retry_transient_errors(
                        "removing the SSH key",
                        lambda public_key=public_key: delete_public_keys(
                            api_client, lambda key: key.get("publicKey") == public_key
                        ),
                    )
                    log_message(
                        f"removed SSH key {', '.join(map(str, removed)) or '(none was registered)'}",
                        to_stdout=True,
                    )
                except workload.SafeRequestError as error:
                    problem = f"could not remove the SSH key {public_key.split()[-1]}: {error}"
                    if not failing:
                        raise workload.SafeRequestError(problem) from None
                    log_message(problem)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def revoke_attempt_keys(args, environ):
    config = workload.read_config(args.config)
    if not environ.get("PROVISION_ATTEMPT"):
        raise ValueError("needs PROVISION_ATTEMPT, the attempt whose pod the key signed in to")
    marker = f"{KEY_MARKER_PREFIX}{workload_name_from_env(environ, 'PROVISION_ATTEMPT')}"
    api_client = workload.WorkflowApiClient(config, environ, enable_github=False)
    try:
        revoked = retry_transient_errors(
            "revoking the SSH keys", lambda: delete_public_keys(api_client, key_owner_filter(marker))
        )
    except workload.SafeRequestError as error:
        log_message(f"refused: {error}")
        return 1
    print(json.dumps({"revoked": revoked}))
    return 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description="Reach one attempt's Primus-SaFE pod over SSH.")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("wait", "revoke"):
        commands.add_parser(command).add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return {"wait": wait_for_pod, "revoke": revoke_attempt_keys}[args.command](args, environ)
    except (OSError, ValueError, KeyError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
