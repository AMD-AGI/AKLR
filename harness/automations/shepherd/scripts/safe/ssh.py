import argparse
import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.run_on_safe import RUN_ATTEMPT_PATTERN, RUN_ID_PATTERN
from http_transport import ERROR_PREVIEW_CHARS

from safe import client, workload
from safe import config as safe_config
from safe.client import SafeRequestError, SafeTransientError

POD_POLL_INTERVAL_SECONDS = 30
POD_WAIT_SECONDS = workload.PENDING_TIMEOUT_SECONDS + 5 * 60
PENDING_TIMEOUT_MESSAGE = "the workload has been pending longer than its pending timeout"
QUEUE_EXPIRED = "exceeded its SaFE queue timeout before its pod started"
MAX_RETRY_ATTEMPTS = 20
SSH_TIMEOUT_SECONDS = 600
SHELL_ACK = "shepherd-exec"
START_REPLY = re.compile(rb"(?P<state>launched|launched-before)\n")
WORKER_REPLY = re.compile(rb"(?P<state>running|lost|unlaunched)\n|ended (?P<exit_code>[0-9]{1,3})\n")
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
    r"|Permission denied|No such file or directory|not a regular file",
    re.IGNORECASE,
)


class RunnerInterrupted(BaseException):
    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class SshConnectionError(SafeTransientError):
    pass


def log_message(text, to_stdout=False, script="ssh.py"):
    print(client.redact(f"{script}: {text}"), file=sys.stdout if to_stdout else sys.stderr, flush=True)


def error_summary(text):
    return " ".join(client.redact(text).strip()[:ERROR_PREVIEW_CHARS].split())


def retry_transient_errors(operation, operation_fn, *, before_retry=None):
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        try:
            return operation_fn()
        except SafeTransientError as error:
            if attempt == MAX_RETRY_ATTEMPTS:
                raise SafeRequestError(f"{operation}: {attempt} attempts failed, the last: {error}") from None
            if before_retry is not None:
                try:
                    before_retry()
                except SafeTransientError as unavailable:
                    log_message(f"{operation}: SaFE status unavailable: {unavailable}")
                except SafeRequestError as stopped:
                    raise SafeRequestError(client.redact(f"{operation}: {error}; {stopped}")) from None
            log_message(f"{operation}: {error}; trying again")
            time.sleep(POD_POLL_INTERVAL_SECONDS)
        except SafeRequestError as error:
            raise SafeRequestError(client.redact(f"{operation}: {error}")) from None


def workload_name_from_env(environ, attempt_variable):
    run_id, attempt = environ.get("GITHUB_RUN_ID", ""), environ.get(attempt_variable, "")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError(f"GITHUB_RUN_ID or {attempt_variable} is not a whole number of at least 1")
    return safe_config.workload_name(run_id, attempt)


def workload_identity_from_env(environ, config):
    repo_id = environ.get("GITHUB_REPOSITORY_ID", "")
    if not safe_config.REPO_ID_PATTERN.fullmatch(repo_id):
        raise ValueError("GITHUB_REPOSITORY_ID is not a whole number of at least 1")
    workload_name = workload_name_from_env(environ, "GITHUB_RUN_ATTEMPT")
    workload_id = environ.get("WORKLOAD_ID", "")
    if not safe_config.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    expected_id = safe_config.workload_id(repo_id, environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if workload_id != expected_id:
        raise ValueError(f"WORKLOAD_ID {workload_id!r} is not this attempt's workload {expected_id}")
    workspace = environ.get("WORKSPACE", "")
    if workspace not in config["allowed_workspaces"]:
        raise ValueError(f"WORKSPACE {workspace!r} is not one of allowed_workspaces")
    return workload_id, workload_name, workspace


def fetch_safe_user_id(api_client):
    return retry_transient_errors("reading the SaFE user", lambda: workload.fetch_current_user_id(api_client))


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
        raise SafeRequestError(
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
        raise SafeRequestError(f"the pod's sshCommand is not this pod's: {'; '.join(wrong)}")
    return match["user"], host, port


def phase_reason(resource):
    reason = resource.get("reason") or resource.get("message")
    conditions = resource.get("conditions")
    if not isinstance(conditions, list):
        return reason
    for condition in reversed(conditions):
        if not isinstance(condition, dict) or condition.get("status") not in ("True", True):
            continue
        if (
            resource.get("phase") == "Stopped"
            and not resource.get("startTime")
            and condition.get("type") == "AdminStopped"
            and condition.get("message") == PENDING_TIMEOUT_MESSAGE
        ):
            return QUEUE_EXPIRED
        reason = reason or condition.get("reason") or condition.get("message")
    return reason


def resolve_ssh_target(workload_details, workload_id, config, gateways):
    phase = workload_details.get("phase")
    pods = workload_details.get("pods") or []
    if not isinstance(pods, list) or not all(isinstance(pod, dict) for pod in pods) or len(pods) > 1:
        raise SafeRequestError(f"workload {workload_id} has not one pod")
    pod = pods[0] if pods else {}
    pod_phase = pod.get("phase")
    pod_ended = pod_phase in workload.TERMINAL_WORKLOAD_PHASES
    if phase in workload.TERMINAL_WORKLOAD_PHASES or pod_ended:
        state = f"workload {workload_id} is {phase}"
        if pod_ended:
            state += f", pod {pod.get('podId')} is {pod_phase}"
        reason = phase_reason(pod) if pod_ended else None
        reason = reason or phase_reason(workload_details) or "no reason reported"
        # SaFE appends the replica failure after the job and node identifiers.
        detail = " ".join(client.redact(str(reason)).split())
        raise SafeRequestError(f"{state}: {detail[-ERROR_PREVIEW_CHARS:]}")
    if phase != "Running" or pod_phase != "Running" or not pod.get("sshCommand"):
        return None
    safe_host = urllib.parse.urlsplit(config["url"]).hostname
    target = parse_ssh_command(
        pod["sshCommand"], pod.get("podId"), workload_details["workspaceId"], safe_host, gateways
    )
    return pod["podId"], target


def wait_for_pod(args, environ):
    config = safe_config.read_config(args.config)
    workload_id, workload_name, workspace = workload_identity_from_env(environ, config)
    gateways = load_pinned_gateways(environ)
    wait_seconds = POD_WAIT_SECONDS
    cutoff, shortest = safe_config.pod_window(environ)
    if cutoff is not None:
        wait_seconds = min(wait_seconds, cutoff - shortest * 60 - int(time.time()))
    api_client = client.SafeClient(config, environ)
    last, deadline, user_id = None, time.monotonic() + wait_seconds, None
    allocation = Path(environ["RUNNER_TEMP"]) / "allocation.json" if environ.get("RUNNER_TEMP") else None

    def fetch_before_deadline():
        if time.monotonic() >= deadline:
            raise SafeRequestError(
                f"{workload_name} did not run with SSH within {max(wait_seconds, 0) // 60} minutes,"
                f" before its queue limit or the last start leaving a {shortest}-minute pod"
            )
        return workload.fetch_verified_workload(
            api_client, config, workload_id, workload_name, workspace, user_id
        )

    try:
        user_id = fetch_safe_user_id(api_client)
        while True:
            workload_details = retry_transient_errors(
                f"reading workload {workload_id}", fetch_before_deadline
            )
            start = workload_details.get("startTime")
            if allocation and (start or phase_reason(workload_details) == QUEUE_EXPIRED):
                allocation.write_text(json.dumps({"workload_id": workload_id, "start": start}))
                allocation = None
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
    except SafeRequestError as error:
        log_message(f"refused: {error}")
        return 1


def start_worker(command, prepare):
    """The detached supervisor holds the lock until the exit code is visible."""
    worker = f"{command} 9>&-; echo $? > exit_code.tmp; mv -f exit_code.tmp exit_code"
    return (
        "exec 9>> lock || exit 92\n"
        "flock -n 9 && [ ! -e started ] || { cat >/dev/null; echo launched-before; exit 0; }\n"
        f"{prepare} || exit 91\n"
        ": > started || exit 93\n"
        f"setsid bash -c {shlex.quote(worker)} < /dev/null > run.log 2>&1 &\n"
        "echo launched\n"
    )


def worker_status(while_running=""):
    return (
        "[ -e started ] || { echo unlaunched; exit 0; }\n"
        "exec 9>> lock || exit 92\n"
        "flock -n -E 75 9; held=$?\n"
        f"if [ $held = 75 ]; then\n  echo running\n{while_running}\n  exit 0\nfi\n"
        "[ $held = 0 ] || exit 94\n"
        "[ -e exit_code ] || { echo lost; exit 0; }\n"
        "code=$(cat exit_code) || exit 95\n"
        "case $code in ''|*[!0-9]*) exit 96;; esac\n"
        "printf 'ended %s\\n' \"$code\"\n"
    )


class PodSshClient:
    def __init__(self, target, key_file, known_hosts_file, environment, *, check_pod=None):
        self.user, self.host, self.port = target
        self.key_file, self.environment = str(key_file), environment
        self.known_hosts_file = str(known_hosts_file)
        self.check_pod = check_pod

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

    def run_subprocess(self, argv, data=b"", timeout=SSH_TIMEOUT_SECONDS, *, reply=None):
        try:
            result = subprocess.run(
                argv, input=data, capture_output=True, env=self.environment, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            raise SshConnectionError(f"{argv[0]} did not end within {timeout} seconds") from None
        code = result.returncode
        marker = f"{SHELL_ACK}\n".encode()
        entered = reply is not None and result.stdout.startswith(marker)
        stdout = result.stdout[len(marker) :] if entered else result.stdout
        if not code:
            return stdout
        # SaFE can return 1 on an authenticated connection before forwarding exec to the pod.
        unconfirmed = code == 1 and reply is not None and not entered and not reply.fullmatch(stdout)
        detail = (result.stderr if result.stderr.strip() else stdout).decode(errors="replace")
        message = f"{argv[0]} exited {code}"
        if unconfirmed:
            message += " without a pod acknowledgement"
        if summary := error_summary(detail):
            message += f": {summary}"
        transient = argv[0] == "scp" or code == 255 or unconfirmed
        if transient and not NON_RETRYABLE_ERROR_PATTERN.search(detail):
            raise SshConnectionError(message)
        raise SafeRequestError(message)

    def run_ssh_command(self, command, data=b"", *, timeout=SSH_TIMEOUT_SECONDS, reply=None):
        if reply is not None:
            command = f"echo {SHELL_ACK}\n{command}"
        return self.run_subprocess(
            ["ssh", "-T", *self.ssh_options(), "-p", self.port, f"{self.user}@{self.host}", command],
            data,
            timeout=timeout,
            reply=reply,
        )

    def run_command(self, operation, command, reply, data=b""):
        """Only replay idempotent commands. A lost reply can hide a successful execution."""

        def read_reply():
            stdout = self.run_ssh_command(command, data, reply=reply)
            match = reply.fullmatch(stdout)
            if not match:
                raise SshConnectionError(f"the pod's reply is incomplete or malformed ({len(stdout)} bytes)")
            return match

        return retry_transient_errors(operation, read_reply, before_retry=self.check_pod)

    def download_file(self, remote_path, local_path):
        remote = f"{self.user}@{self.host}:{remote_path}"
        argv = ["scp", *self.ssh_options(), "-P", self.port, remote, str(local_path)]
        retry_transient_errors(
            f"fetching {remote_path}", lambda: self.run_subprocess(argv), before_retry=self.check_pod
        )

    def wait_for_worker(self, name, command, reply=WORKER_REPLY, on_running=None):
        while True:
            status = self.run_command(f"reading the {name}", command, reply)
            if status["state"] == b"lost":
                return None
            if status["state"] == b"unlaunched":
                raise SafeRequestError(f"the pod has no started {name} to read")
            if status["exit_code"] is not None:
                return int(status["exit_code"])
            if on_running:
                on_running(status)
            time.sleep(60)


def list_public_keys(api_client):
    keys, offset, total = [], 0, None
    while total is None or offset < total:
        query = urllib.parse.urlencode({"limit": KEY_PAGE_SIZE, "offset": offset})
        _, listed = api_client.request("GET", f"/publickeys?{query}")
        listed = listed if isinstance(listed, dict) else {}
        total, items = listed.get("totalCount"), listed.get("items") or []
        if not safe_config.is_strict_integer(total) or not isinstance(items, list):
            raise SafeRequestError("GET /api/v1/publickeys: not a list of keys")
        if offset < total and not items:
            raise SafeRequestError("GET /api/v1/publickeys: fewer keys than it counts")
        keys.extend(item for item in items if isinstance(item, dict))
        offset += len(items)
    return keys


def delete_public_keys(api_client, key_filter):
    deleted = []
    for key in list_public_keys(api_client):
        if key_filter(key) and safe_config.is_strict_integer(key.get("id")):
            api_client.request("DELETE", f"/publickeys/{key['id']}")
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
        raise SafeRequestError(f"ssh-keygen exited {process_result.returncode}")
    public_key = key_file.with_name("id_ed25519.pub").read_text(encoding="utf-8").strip()
    registered.append(public_key)
    body = {"name": marker, "description": marker, "publicKey": public_key}
    retry_transient_errors("registering the SSH key", lambda: api_client.request("POST", "/publickeys", body))
    return key_file


@contextlib.contextmanager
def open_pod_session(api_client, config, environ, workload_id, workload_name, workspace, work_dir):
    gateways = load_pinned_gateways(environ)
    openssh_path(work_dir)
    known_hosts_file = work_dir / "known_hosts"
    known_hosts_file.write_text(environ["SHEPHERD_SAFE_KNOWN_HOSTS"], encoding="utf-8")
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop_on_signal)
    registered, failing = [], False
    try:
        user_id = fetch_safe_user_id(api_client)

        def read_target():
            workload_details = workload.fetch_verified_workload(
                api_client, config, workload_id, workload_name, workspace, user_id
            )
            return resolve_ssh_target(workload_details, workload_id, config, gateways)

        ready = retry_transient_errors(f"reading workload {workload_id}", read_target)
        if not ready:
            raise SafeRequestError(f"pod {workload_name} does not run with an sshCommand")
        environment = {"PATH": environ.get("PATH") or os.defpath, "HOME": str(work_dir), "LC_ALL": "C.UTF-8"}
        marker = f"{KEY_MARKER_PREFIX}{workload_name}"
        key_file = register_public_key(api_client, work_dir, marker, environment, registered)
        yield PodSshClient(ready[1], key_file, known_hosts_file, environment, check_pod=read_target), ready[0]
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
                except SafeRequestError as error:
                    problem = f"could not remove the SSH key {public_key.split()[-1]}: {error}"
                    if not failing:
                        raise SafeRequestError(problem) from None
                    log_message(problem)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def revoke_attempt_keys(args, environ):
    config = safe_config.read_config(args.config)
    if not environ.get("PROVISION_ATTEMPT"):
        raise ValueError("needs PROVISION_ATTEMPT, the attempt whose pod the key signed in to")
    marker = f"{KEY_MARKER_PREFIX}{workload_name_from_env(environ, 'PROVISION_ATTEMPT')}"
    api_client = client.SafeClient(config, environ)
    try:
        revoked = retry_transient_errors(
            "revoking the SSH keys", lambda: delete_public_keys(api_client, key_owner_filter(marker))
        )
    except SafeRequestError as error:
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
