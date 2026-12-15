"""Reach one attempt's Primus-SaFE pod over SSH, from the shepherd's CPU runner for SaFE: the step `Wait for
SaFE pod` of run-on-safe.yml's job execute, a fallback of its job cleanup, and the transport
scripts/campaign/execute.py runs a campaign through.

    ssh.py wait   --config safe-mcp.md
    ssh.py revoke --config safe-mcp.md

Each reads Primus-SaFE with the key SaFE injects as USER_APIKEY, or else SAFE_API_KEY, at the origin of the
primus-safe MCP server's url in --config (harness/automations/shepherd/workflows/shared/safe-mcp.md),
trusting SHEPHERD_SAFE_CA's PEM chain for SaFE alone when one is given. The pod is the workload WORKLOAD_ID,
which must be shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT> in an allowed workspace.

wait returns 0 once the workload and its one pod run and SaFE gives the pod's sshCommand, and 1 once the
workload has ended, is another pod, or SaFE refused a read or failed it MAX_RETRY_ATTEMPTS times in a row.
Its step's timeout is the queue's.

open_pod_session signs in to the pod: it reads the pod's sshCommand, which must be
`ssh -o ServerAliveInterval=<s> <user>.<pod>.<container>.bash.<workspace>@<host> -p <port>` for this pod and
workspace on SaFE's own host, whose key known_hosts beside this script pins; the command is parsed, never
run. It makes a one-time ed25519 key whose comment is `aklr-shepherd:<pod name>`, registers it with SaFE
under that description, and, however the session ends, cancelled included, deletes that exact public key
and no other. ssh, scp and ssh-keygen run with PATH, LC_ALL and a HOME of their own alone: no key, token or
agent of the runner's reaches them, and they read no configuration but their arguments. A call that does not
reach the pod, or a SaFE call that fails transiently (workload.SafeTransientError), is made again, at most
MAX_RETRY_ATTEMPTS times in a row; a host key or sign-in refused, a file the pod lacks and any other refusal
are final.

revoke is cleanup's fallback for an execute that was killed before it removed its key: it deletes the keys
of the attempt PROVISION_ATTEMPT of GITHUB_RUN_ID whose description is `aklr-shepherd:<pod name>` and whose
public key is `ssh-ed25519 <key> aklr-shepherd:<pod name>`, and no other. It prints {"revoked": [ids]}.

Each exits 2 when its configuration or environment is wrong, having done nothing.
"""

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
from safe import workload  # noqa: E402

KNOWN_HOSTS_FILE = Path(__file__).resolve().with_name("known_hosts")
POD_POLL_INTERVAL_SECONDS = 30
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
NON_RETRYABLE_ERROR_PATTERN = re.compile(
    r"Host key verification failed|REMOTE HOST IDENTIFICATION HAS CHANGED|no matching host key type"
    r"|Permission denied|No such file or directory|not a regular file"
)


class RunnerInterrupted(BaseException):
    """A stop the runner sent: the job was cancelled or its step timed out."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class SshConnectionError(workload.SafeTransientError):
    """An ssh or scp call that did not reach the pod, or did not come back."""


def log_message(text, to_stdout=False, script="ssh.py"):
    print(workload.redact(f"{script}: {text}"), file=sys.stdout if to_stdout else sys.stderr, flush=True)


def retry_transient_errors(operation, operation_fn):
    """operation_fn(), again after each transient failure, MAX_RETRY_ATTEMPTS times in a row at most."""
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
    """The pod's name, shepherd-<GITHUB_RUN_ID>-<attempt>."""
    run_id, attempt = environ.get("GITHUB_RUN_ID", ""), environ.get(attempt_variable, "")
    if not workload.RUN_ID_PATTERN.fullmatch(run_id) or not workload.RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError(f"GITHUB_RUN_ID or {attempt_variable} is not a whole number of at least 1")
    return workload.workload_name(run_id, attempt)


def workload_identity_from_env(environ):
    workload_id = environ.get("WORKLOAD_ID", "")
    if not workload.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    return workload_id, workload_name_from_env(environ, "GITHUB_RUN_ATTEMPT")


def load_pinned_gateways():
    """The host patterns known_hosts pins a key for."""
    if re.search(r"\s", str(KNOWN_HOSTS_FILE)):
        raise ValueError(f"{KNOWN_HOSTS_FILE} has a space in its path, which ssh's options cannot take")
    hosts = set()
    for line in KNOWN_HOSTS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            hosts.update(line.split()[0].split(","))
    return hosts


def parse_ssh_command(text, pod_id, workspace, safe_host, gateways):
    """The (user, host, port) of the pod's sshCommand, when it is SaFE's command for this pod."""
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


def resolve_ssh_target(workload_details, workload_id, config, gateways):
    """(pod id, (user, host, port)) once the workload and its one pod run with an sshCommand; None while it
    waits. SafeRequestError once it has ended, or for a pod that is not as SaFE starts this one."""
    phase = workload_details.get("phase")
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
    gateways = load_pinned_gateways()
    api_client = workload.WorkflowApiClient(config, environ, enable_github=False)
    last = None
    try:
        while True:
            workload_details = retry_transient_errors(
                f"reading workload {workload_id}",
                lambda: workload.fetch_verified_workload(api_client, config, workload_id, workload_name),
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
    """ssh and scp into the pod, signed in with the one key, trusting the one pinned gateway key."""

    def __init__(self, target, key_file, environment):
        self.user, self.host, self.port = target
        self.key_file, self.environment = str(key_file), environment

    def ssh_options(self):
        settings = (
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            f"UserKnownHostsFile={KNOWN_HOSTS_FILE}",
            "GlobalKnownHostsFile=/dev/null",
            "HostKeyAlgorithms=rsa-sha2-512,rsa-sha2-256",
            "ConnectTimeout=30",
            "ServerAliveInterval=60",
            "ServerAliveCountMax=3",
            "LogLevel=ERROR",
        )
        return ["-F", "/dev/null", "-i", self.key_file, *(part for item in settings for part in ("-o", item))]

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
        """Raise a failure of ssh's or scp's own: final for what another try cannot change, else
        SshConnectionError."""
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

    def run_command(self, operation, command, data=b""):
        """The stdout of the command in the pod, which must exit 0; reconnecting while it does not get there
        or back."""
        exit_code, stdout = retry_transient_errors(operation, lambda: self.run_ssh_command(command, data))
        if exit_code != 0:
            raise workload.SafeRequestError(f"{operation}: the pod's command exited {exit_code}")
        return stdout

    def download_file(self, remote_path, local_path):
        """Copy the pod's file remote_path to local_path, again while scp does not reach the pod. scp exits 1
        for any failure, its connection's included, and says which on stderr: it runs without -q, which would
        hide that."""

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
    """Delete the listed keys key_filter(key) picks; their ids."""
    deleted = []
    for key in list_public_keys(api_client):
        if key_filter(key) and workload.is_strict_integer(key.get("id")):
            api_client.request_safe("DELETE", f"/publickeys/{key['id']}")
            deleted.append(key["id"])
    return deleted


def key_owner_filter(marker):
    """A filter of whether a listed key is the one-time key of the attempt marker names: its description and
    the comment of its ed25519 public key are both exactly the marker."""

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
    """A new ed25519 key, registered with SaFE; its public key is put in registered before SaFE has it."""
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
    """(PodSshClient, pod id) of the attempt's running pod, signed in with a one-time key kept in work_dir. A
    stop the runner sends raises RunnerInterrupted inside. The key is deleted on the way out, with stops
    ignored; when that fails, SafeRequestError, unless the session is already failing."""
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop_on_signal)
    registered, failing = [], False
    try:
        workload_details = retry_transient_errors(
            f"reading workload {workload_id}",
            lambda: workload.fetch_verified_workload(api_client, config, workload_id, workload_name),
        )
        ready = resolve_ssh_target(workload_details, workload_id, config, load_pinned_gateways())
        if not ready:
            raise workload.SafeRequestError(f"pod {workload_name} does not run with an sshCommand")
        environment = {"PATH": environ.get("PATH") or os.defpath, "HOME": str(work_dir), "LC_ALL": "C.UTF-8"}
        marker = f"{KEY_MARKER_PREFIX}{workload_name}"
        key_file = register_public_key(api_client, work_dir, marker, environment, registered)
        yield PodSshClient(ready[1], key_file, environment), ready[0]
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
                        lambda: delete_public_keys(
                            api_client,
                            lambda key: key.get("publicKey") == public_key,  # noqa: B023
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
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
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
