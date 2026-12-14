"""Drive one attempt's campaign in its Primus-SaFE pod over SSH, from the shepherd's CPU runner for SaFE: the
steps `Wait for SaFE pod` and `Run campaigns as UID 65534` of run-on-safe.yml's job execute, and a fallback
of its job cleanup.

    driver.py wait    --config safe-mcp.md
    driver.py execute --config safe-mcp.md
    driver.py revoke  --config safe-mcp.md

Each reads Primus-SaFE with the key SaFE injects as USER_APIKEY, or else SAFE_API_KEY, at the origin of the
primus-safe MCP server's url in --config (harness/automations/shepherd/workflows/shared/safe-mcp.md),
trusting SHEPHERD_SAFE_CA's PEM chain for SaFE alone when one is given. The pod is the workload WORKLOAD_ID,
which must be shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT> in an allowed workspace.

wait returns 0 once the workload and its one pod run and SaFE gives the pod's sshCommand, and 1 once the
workload has ended, is another pod, or SaFE could not be read MAX_FAILED_READS times in a row. Its step's
timeout is the queue's.

execute first takes the campaign manager.py check wrote to RUNNER_TEMP/campaign: container.env, and
spec.json for one campaign or 0/spec.json ... <n-1>/spec.json for several; anything else there, a stale
output included, refuses the run before anything is done. It reads the pod's sshCommand, which must be
`ssh -o ServerAliveInterval=<s> <user>.<pod>.<container>.bash.<workspace>@<host> -p <port>` for this pod and
workspace on SaFE's own host, whose key known_hosts beside this script pins; the command is parsed, never
run. It makes a one-time ed25519 key whose comment is `aklr-shepherd:<pod name>`, registers it with SaFE
under that description, and, signed in with it alone, puts this checkout's scripts/ (no bytecode) and the
campaign under POD_DIR, root's alone, and starts `bash scripts/safe/run_in_pod.sh` there, detached, with
ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL, both required, given on that call's stdin alone. A call that drops
reconnects; a campaign already started is never started again. Of the pod, only a fixed status line and the
uid POD_DIR/uid says the campaigns ran as are read into the job: the campaign's log stays in the pod, and
log_tail.txt is how it is read. It copies each of result.json, changes.patch and log_tail.txt that the pod
returned as a regular file under campaign/out (campaign/out/<n> for several) to RUNNER_TEMP/campaign/out
with scp, never running or following anything it fetched. Then,
however it ended, cancelled included, it deletes the key it registered, the exact public key and no other.
It exits with the campaign's failing code, else 1 when the uid is not 65534, an output could not be
fetched, a campaign that ended 0 returned no file, or the key could not be removed, else 0; 128 + the
signal when it was stopped.

ssh, scp and ssh-keygen run with PATH, LC_ALL and a HOME of their own alone: no key, token or agent of the
runner's reaches them, and they read no configuration but their arguments.

revoke is cleanup's fallback for an execute that was killed before it removed its key: it deletes the keys
of the attempt PROVISION_ATTEMPT of GITHUB_RUN_ID whose description is `aklr-shepherd:<pod name>` and whose
public key is `ssh-ed25519 <key> aklr-shepherd:<pod name>`, and no other. It prints {"revoked": [ids]}.

Each exits 2 when its configuration or environment is wrong, having done nothing.
"""

import argparse
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safe import launcher  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
KNOWN_HOSTS = Path(__file__).resolve().with_name("known_hosts")
POD_DIR = "/root/shepherd"
POLL_SECONDS = 30
MAX_FAILED_READS = 10
MAX_SSH_FAILURES = 20
SSH_TIMEOUT_SECONDS = 300
SCP_TIMEOUT_SECONDS = 600
KEY_MARKER_PREFIX = "aklr-shepherd:"
KEY_PAGE_SIZE = 100
CAMPAIGN_UID = "65534"
MAX_CAMPAIGNS = 4
RETURNED_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
SSH_COMMAND = re.compile(
    r"ssh -o ServerAliveInterval=[0-9]{1,5} (?P<user>[A-Za-z0-9_.-]+)@(?P<host>[a-z0-9.-]+) -p (?P<port>[0-9]{1,5})"
)
SSH_USER = re.compile(
    r"(?P<user>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<pod>[A-Za-z0-9][A-Za-z0-9_-]*)\."
    r"(?P<container>[A-Za-z0-9][A-Za-z0-9_.-]*)\.(?P<shell>[A-Za-z0-9][A-Za-z0-9_-]*)\."
    r"(?P<workspace>[A-Za-z0-9][A-Za-z0-9_-]*)"
)
PUBLIC_KEY_BODY = re.compile(r"[A-Za-z0-9+/]+={0,2}")
ENDED = re.compile(rb"ended ([0-9]{1,3})\n")


class Interrupted(BaseException):
    """A stop the runner sent: the job was cancelled or its step timed out."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class SafeReadFailed(launcher.SafeRequestError):
    """A call to SaFE that failed, as opposed to an answer that refuses the pod."""


class Disconnected(Exception):
    """An ssh or scp call that did not reach the pod, or did not come back."""


class FailedReadsMarked:
    """SaFE, with each failed call told apart from what its answer refuses."""

    def __init__(self, apis):
        self.apis = apis

    def safe(self, *args, **kwargs):
        try:
            return self.apis.safe(*args, **kwargs)
        except launcher.SafeRequestError as error:
            raise SafeReadFailed(str(error)) from None


def say(text, out=False):
    print(launcher.redact(f"driver.py: {text}"), file=sys.stdout if out else sys.stderr, flush=True)


def attempt_name(environ, attempt_variable):
    """The pod's name, shepherd-<GITHUB_RUN_ID>-<attempt>."""
    run_id, attempt = environ.get("GITHUB_RUN_ID", ""), environ.get(attempt_variable, "")
    if not launcher.RUN_ID_PATTERN.fullmatch(run_id) or not launcher.RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError(f"GITHUB_RUN_ID or {attempt_variable} is not a whole number of at least 1")
    return launcher.workload_name(run_id, attempt)


def pod_identity(environ):
    workload_id = environ.get("WORKLOAD_ID", "")
    if not launcher.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    return workload_id, attempt_name(environ, "GITHUB_RUN_ATTEMPT")


def pinned_gateways():
    """The host patterns known_hosts pins a key for."""
    if re.search(r"\s", str(KNOWN_HOSTS)):
        raise ValueError(f"{KNOWN_HOSTS} has a space in its path, which ssh's options cannot take")
    hosts = set()
    for line in KNOWN_HOSTS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            hosts.update(line.split()[0].split(","))
    return hosts


def parse_ssh_command(text, pod_id, workspace, safe_host, gateways):
    """The (user, host, port) of the pod's sshCommand, when it is SaFE's command for this pod."""
    found = SSH_COMMAND.fullmatch(text) if isinstance(text, str) else None
    user = SSH_USER.fullmatch(found["user"]) if found else None
    if not user:
        raise launcher.SafeRequestError(
            f"the pod's sshCommand {text!r} is not ssh -o ServerAliveInterval=<s> <user>@<host> -p <port>"
        )
    host, port = found["host"], found["port"]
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
        raise launcher.SafeRequestError(f"the pod's sshCommand is not this pod's: {'; '.join(wrong)}")
    return found["user"], host, port


def ready_target(workload, workload_id, config, gateways):
    """(pod id, (user, host, port)) once the workload and its one pod run with an sshCommand; None while it
    waits. SafeRequestError once it has ended, or for a pod that is not as SaFE starts this one."""
    phase = workload.get("phase")
    if phase in launcher.TERMINAL_WORKLOAD_PHASES:
        raise launcher.SafeRequestError(f"workload {workload_id} is {phase}: its pod will not run")
    pods = workload.get("pods") or []
    if not isinstance(pods, list) or not all(isinstance(pod, dict) for pod in pods) or len(pods) > 1:
        raise launcher.SafeRequestError(f"workload {workload_id} has not one pod")
    if phase != "Running" or not pods or pods[0].get("phase") != "Running" or not pods[0].get("sshCommand"):
        return None
    pod = pods[0]
    safe_host = urllib.parse.urlsplit(config["url"]).hostname
    target = parse_ssh_command(
        pod["sshCommand"], pod.get("podId"), workload["workspaceId"], safe_host, gateways
    )
    return pod["podId"], target


def wait(args, environ):
    config = launcher.read_config(args.config)
    workload_id, name = pod_identity(environ)
    gateways = pinned_gateways()
    apis = FailedReadsMarked(launcher.GitHubAndSafeClient(config, environ, enable_github=False))
    failures, last = 0, None
    try:
        while True:
            try:
                workload = launcher.fetch_verified_workload(apis, config, workload_id, name)
            except SafeReadFailed as error:
                failures += 1
                if failures >= MAX_FAILED_READS:
                    raise launcher.SafeRequestError(
                        f"SaFE failed {failures} reads in a row: {error}"
                    ) from None
                say(f"could not read workload {workload_id} ({error}); reading again")
                time.sleep(POLL_SECONDS)
                continue
            failures = 0
            ready = ready_target(workload, workload_id, config, gateways)
            if ready:
                say(f"pod {ready[0]} of {name} is ready: it runs and takes SSH", out=True)
                return 0
            state = (workload.get("phase"), *[pod.get("phase") for pod in workload.get("pods") or []])
            if state != last:
                say(f"{name} is {' / pod '.join(str(part) for part in state)}; waiting", out=True)
                last = state
            time.sleep(POLL_SECONDS)
    except launcher.SafeRequestError as error:
        say(f"refused: {error}")
        return 1


def campaign_files(campaign):
    """The files manager.py check wrote to the campaign's directory, as relative paths, and the folders of
    the campaigns' outputs; ValueError for a directory with anything else in it."""
    if campaign.is_symlink() or not campaign.is_dir():
        raise ValueError(f"{campaign} is not the checked campaign's directory")
    names = {entry.name for entry in campaign.iterdir()}
    if "container.env" not in names:
        raise ValueError(f"{campaign} has no container.env")
    if "spec.json" in names:
        folders = [""]
    else:
        count = len([name for name in names if name.isdigit()])
        if not 2 <= count <= MAX_CAMPAIGNS:
            raise ValueError(
                f"{campaign} has no spec.json, nor 2 to {MAX_CAMPAIGNS} campaigns' <n>/spec.json"
            )
        folders = [str(index) for index in range(count)]
    files = ["container.env", *(f"{folder}/spec.json" if folder else "spec.json" for folder in folders)]
    expected = {name.split("/")[0] for name in files}
    unexpected = sorted(names - expected) + sorted(
        f"{folder}/{name}"
        for folder in folders
        if folder and (campaign / folder).is_dir() and not (campaign / folder).is_symlink()
        for name in {entry.name for entry in (campaign / folder).iterdir()} - {"spec.json"}
    )
    if unexpected:
        raise ValueError(
            f"{campaign} has what manager.py check did not write this run: {', '.join(unexpected)}"
        )
    for name in files:
        path = campaign / name
        if path.is_symlink() or not path.is_file() or (path.parent != campaign and path.parent.is_symlink()):
            raise ValueError(f"{campaign}: {name} is not a regular file")
    return files, folders


def upload_archive(scripts_dir, campaign, files):
    """A tar of scripts/, without bytecode, and of the campaign's files under campaign/: root's alone."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:

        def add(name, path=None):
            info = tarfile.TarInfo(name)
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mtime = int(time.time())
            if path is None:
                info.type, info.mode = tarfile.DIRTYPE, 0o700
                archive.addfile(info)
                return
            data = path.read_bytes()
            info.size, info.mode = len(data), 0o600
            archive.addfile(info, io.BytesIO(data))

        add("scripts")
        for root, dirs, names in os.walk(scripts_dir):
            dirs[:] = sorted(name for name in dirs if name != "__pycache__")
            relative = Path(root).relative_to(scripts_dir)
            for name in dirs:
                if (Path(root) / name).is_symlink():
                    raise ValueError(f"{Path(root) / name} is a link")
                add(f"scripts/{(relative / name).as_posix()}")
            for name in sorted(names):
                path = Path(root) / name
                if name.endswith(".pyc"):
                    continue
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"{path} is not a regular file")
                add(f"scripts/{(relative / name).as_posix()}", path)
        add("campaign")
        for name in files:
            if "/" in name:
                add(f"campaign/{name.split('/')[0]}")
            add(f"campaign/{name}", campaign / name)
    return buffer.getvalue()


def tool_environment(environ, home):
    """All a tool's environment: no key, token, agent or configuration of the runner's."""
    return {"PATH": environ.get("PATH") or os.defpath, "HOME": str(home), "LC_ALL": "C.UTF-8"}


class Pod:
    """ssh and scp into the pod, signed in with the one key, trusting the one pinned gateway key."""

    def __init__(self, target, key_file, environment):
        self.user, self.host, self.port = target
        self.key_file, self.environment = str(key_file), environment

    def options(self):
        settings = (
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            f"UserKnownHostsFile={KNOWN_HOSTS}",
            "GlobalKnownHostsFile=/dev/null",
            "UpdateHostKeys=no",
            "CheckHostIP=no",
            "HostKeyAlgorithms=rsa-sha2-512,rsa-sha2-256",
            "ConnectTimeout=30",
            "ServerAliveInterval=60",
            "ServerAliveCountMax=3",
            "ForwardAgent=no",
            "ForwardX11=no",
            "ClearAllForwardings=yes",
            "PermitLocalCommand=no",
            "ControlMaster=no",
            "ControlPath=none",
            "LogLevel=ERROR",
        )
        return [
            "-F",
            "/dev/null",
            "-i",
            self.key_file,
            *(part for setting in settings for part in ("-o", setting)),
        ]

    def destination(self):
        return f"{self.user}@{self.host}"

    def tool(self, argv, data, timeout):
        try:
            return subprocess.run(
                argv, input=data, capture_output=True, env=self.environment, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired:
            raise Disconnected(f"{argv[0]} did not end within {timeout} seconds") from None

    def ssh(self, command, data=b""):
        """(exit code, stdout, stderr) of the command in the pod; Disconnected when it did not get there or
        back."""
        argv = ["ssh", "-T", *self.options(), "-p", self.port, self.destination(), command]
        done = self.tool(argv, data, SSH_TIMEOUT_SECONDS)
        if done.returncode == 255:
            raise Disconnected(done.stderr.decode(errors="replace").strip()[-300:] or "ssh exited 255")
        return done.returncode, done.stdout, done.stderr.decode(errors="replace").strip()[-300:]

    def scp(self, remote, local):
        argv = ["scp", "-q", *self.options(), "-P", self.port, f"{self.destination()}:{remote}", str(local)]
        done = self.tool(argv, b"", SCP_TIMEOUT_SECONDS)
        if done.returncode != 0:
            raise Disconnected(
                done.stderr.decode(errors="replace").strip()[-300:] or f"scp exited {done.returncode}"
            )


def again(what, call):
    """call(), again after each Disconnected, MAX_SSH_FAILURES times in a row at most."""
    failures = 0
    while True:
        try:
            return call()
        except Disconnected as error:
            failures += 1
            if failures >= MAX_SSH_FAILURES:
                raise launcher.SafeRequestError(
                    f"{what}: {failures} attempts failed, the last: {error}"
                ) from None
            say(f"{what}: {error}; connecting again")
            time.sleep(POLL_SECONDS)


def remote(pod, what, command, data=b""):
    code, out, _ = again(what, lambda: pod.ssh(command, data))
    if code != 0:
        raise launcher.SafeRequestError(f"{what}: the pod's command exited {code}")
    return out


def upload_command():
    pod_dir = shlex.quote(POD_DIR)
    return (
        "umask 077\n"
        f"if [ -e {pod_dir}/launch ]; then cat > /dev/null; echo launched-before; exit 0; fi\n"
        f"rm -rf {pod_dir} && mkdir -p {pod_dir} && chmod 700 {pod_dir} &&"
        f" tar -x --no-same-owner -f - -C {pod_dir} && echo uploaded\n"
    )


def launch_command():
    """Start run_in_pod.sh once, detached, with the two variables read from stdin; again, start nothing."""
    return (
        f"cd {shlex.quote(POD_DIR)} || exit 90\n"
        "IFS= read -r ANTHROPIC_API_KEY && IFS= read -r ANTHROPIC_BASE_URL || exit 91\n"
        "export ANTHROPIC_API_KEY ANTHROPIC_BASE_URL\n"
        "mkdir launch 2> /dev/null || { echo launched-before; exit 0; }\n"
        "setsid bash -c 'bash scripts/safe/run_in_pod.sh; echo $? > exit_code.tmp; mv -f exit_code.tmp exit_code'"
        " < /dev/null > run.log 2>&1 &\n"
        "echo launched\n"
    )


def poll_command():
    """One fixed line: `ended <code>`, `running` or `unlaunched`. Nothing else the pod has comes back."""
    return (
        f"cd {shlex.quote(POD_DIR)} || exit 90\n"
        "if [ -f exit_code ]; then printf 'ended %s\\n' \"$(cat exit_code)\";"
        " elif [ -d launch ]; then echo running; else echo unlaunched; fi\n"
    )


def uid_command():
    return f"cd {shlex.quote(POD_DIR)} || exit 90\nif [ -f uid ] && [ ! -L uid ]; then cat uid; fi\n"


def returned_command(candidates):
    return (
        f"cd {shlex.quote(POD_DIR)}/campaign/out 2> /dev/null || exit 0\n"
        f"for f in {' '.join(candidates)}; do\n"
        '  if [ -f "$f" ] && [ ! -L "$f" ] && [ ! -L "${f%/*}" ]; then echo "$f"; fi\n'
        "done\n"
    )


def follow_campaign(pod):
    """Wait until the campaign ended; its exit code. Only a status line the pod gives, matched exactly, is
    read: the campaign's log stays in the pod, and its log_tail.txt comes back as an output."""
    while True:
        status = remote(pod, "reading the campaign", poll_command())
        ended = ENDED.fullmatch(status)
        if ended:
            return int(ended.group(1))
        if status != b"running\n":
            raise launcher.SafeRequestError("the campaign's status in the pod is neither running nor ended")
        time.sleep(POLL_SECONDS)


def fetch_outputs(pod, folders, out_dir):
    """Copy each file the campaigns returned as a regular file; the relative paths fetched."""
    candidates = [f"{folder}/{name}" if folder else name for folder in folders for name in RETURNED_FILES]
    listed = remote(pod, "listing the outputs", returned_command(candidates)).decode(errors="replace").split()
    fetched = []
    for name in [candidate for candidate in candidates if candidate in listed]:
        local = out_dir / name
        local.parent.mkdir(parents=True, exist_ok=True)
        again(f"fetching {name}", lambda: pod.scp(f"{POD_DIR}/campaign/out/{name}", local))  # noqa: B023
        if local.is_symlink() or not local.is_file() or local.stat().st_size > OUTPUT_MAX_BYTES:
            local.unlink(missing_ok=True)
            raise launcher.SafeRequestError(f"{name} did not come back as a regular file of at most 16 MiB")
        fetched.append(name)
    return fetched


def list_keys(apis):
    keys, offset, total = [], 0, None
    while total is None or offset < total:
        query = urllib.parse.urlencode({"limit": KEY_PAGE_SIZE, "offset": offset})
        _, listed = apis.safe("GET", f"/publickeys?{query}")
        listed = listed if isinstance(listed, dict) else {}
        total, items = listed.get("totalCount"), listed.get("items") or []
        if not launcher.is_int_excluding_bool(total) or not isinstance(items, list):
            raise launcher.SafeRequestError("GET /api/v1/publickeys: not a list of keys")
        if offset < total and not items:
            raise launcher.SafeRequestError("GET /api/v1/publickeys: fewer keys than it counts")
        keys.extend(item for item in items if isinstance(item, dict))
        offset += len(items)
    return keys


def delete_keys(apis, owned):
    """Delete the listed keys owned(key) picks; their ids."""
    deleted = []
    for key in list_keys(apis):
        if owned(key) and launcher.is_int_excluding_bool(key.get("id")):
            apis.safe("DELETE", f"/publickeys/{key['id']}")
            deleted.append(key["id"])
    return deleted


def generate_key(work, marker, environment):
    key_file = work / "id_ed25519"
    argv = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", marker, "-f", str(key_file)]
    done = subprocess.run(argv, capture_output=True, env=environment, timeout=60, check=False)
    if done.returncode != 0:
        raise launcher.SafeRequestError(f"ssh-keygen exited {done.returncode}")
    return key_file, key_file.with_name("id_ed25519.pub").read_text(encoding="utf-8").strip()


def stop_on_signal(signum, frame):
    raise Interrupted(signum)


def run_campaign(
    apis, config, environ, workload_id, name, campaign, files, folders, secrets, work, registered
):
    """The campaign's exit code, and the problems after it. The public key it registers is put in registered
    first, for the caller to remove however this ends."""
    workload = launcher.fetch_verified_workload(apis, config, workload_id, name)
    ready = ready_target(workload, workload_id, config, pinned_gateways())
    if not ready:
        raise launcher.SafeRequestError(f"pod {name} does not run with an sshCommand")
    pod_id, target = ready
    archive = upload_archive(SCRIPTS_DIR, campaign, files)
    environment = tool_environment(environ, work)
    marker = f"{KEY_MARKER_PREFIX}{name}"
    key_file, public_key = generate_key(work, marker, environment)
    registered.append(public_key)
    apis.safe("POST", "/publickeys", {"name": marker, "description": marker, "publicKey": public_key})
    pod = Pod(target, key_file, environment)
    state = remote(pod, "uploading the campaign", upload_command(), archive).decode(errors="replace").strip()
    if state != "launched-before":
        state = (
            remote(pod, "starting the campaign", launch_command(), secrets).decode(errors="replace").strip()
        )
    say(f"campaign in {POD_DIR} of pod {pod_id}: {state}", out=True)
    code = follow_campaign(pod)
    say(f"the campaign ended, exit {code}", out=True)
    problems = []
    if remote(pod, "reading the uid", uid_command()) == f"{CAMPAIGN_UID}\n".encode():
        say(f"{POD_DIR}/uid: the campaigns ran as uid {CAMPAIGN_UID}", out=True)
    else:
        problems.append(
            f"{POD_DIR}/uid is not {CAMPAIGN_UID}: the campaigns did not run as uid {CAMPAIGN_UID}"
        )
    try:
        fetched = fetch_outputs(pod, folders, campaign / "out")
        say(f"fetched {', '.join(fetched) or 'nothing'} into {campaign / 'out'}", out=True)
        empty = [folder or "." for folder in folders if not any(name.startswith(folder) for name in fetched)]
        if code == 0 and empty:
            problems.append(f"the campaign ended 0 but returned no file in out/{', out/'.join(empty)}")
    except launcher.SafeRequestError as error:
        problems.append(str(error))
    return code, problems


def execute(args, environ):
    config = launcher.read_config(args.config)
    workload_id, name = pod_identity(environ)
    runner_temp = environ.get("RUNNER_TEMP", "")
    if not runner_temp or not Path(runner_temp).is_dir():
        raise ValueError("RUNNER_TEMP is not a directory")
    model_key, model_url = environ.get("ANTHROPIC_API_KEY", ""), environ.get("ANTHROPIC_BASE_URL", "")
    if (
        not model_key
        or not model_url
        or any(mark in value for value in (model_key, model_url) for mark in "\n\r\0")
    ):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_BASE_URL is empty or not one line")
    launcher.hide(model_key)
    campaign = Path(runner_temp) / "campaign"
    files, folders = campaign_files(campaign)
    pinned_gateways()
    apis = launcher.GitHubAndSafeClient(config, environ, enable_github=False)
    secrets = f"{model_key}\n{model_url}\n".encode()
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop_on_signal)
    code, problems = 1, []
    work, registered = Path(tempfile.mkdtemp(prefix="shepherd-ssh-", dir=runner_temp)), []
    try:
        try:
            code, problems = run_campaign(
                apis, config, environ, workload_id, name, campaign, files, folders, secrets, work, registered
            )
        except launcher.SafeRequestError as error:
            code, problems = 1, [f"refused: {error}"]
        except Interrupted as stop:
            code, problems = 128 + stop.signum, [f"stopped by {stop}"]
        finally:
            for signum in STOP_SIGNALS:
                signal.signal(signum, signal.SIG_IGN)
            for public_key in registered:
                try:
                    removed = delete_keys(apis, lambda key: key.get("publicKey") == public_key)  # noqa: B023
                    say(
                        f"removed SSH key {', '.join(map(str, removed)) or '(none was registered)'}", out=True
                    )
                except launcher.SafeRequestError as error:
                    problems.append(f"could not remove the SSH key {public_key.split()[-1]}: {error}")
                    code = code or 1
            shutil.rmtree(work, ignore_errors=True)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    for problem in problems:
        say(problem)
    if code == 0 and problems:
        code = 1
    return code


def owned_by(marker):
    """Whether a listed key is the one-time key of the attempt marker names: its description and the comment
    of its ed25519 public key are both exactly the marker."""

    def owned(key):
        public = key.get("publicKey")
        parts = public.split(" ") if isinstance(public, str) else []
        return (
            key.get("description") == marker
            and len(parts) == 3
            and parts[0] == "ssh-ed25519"
            and PUBLIC_KEY_BODY.fullmatch(parts[1]) is not None
            and parts[2] == marker
        )

    return owned


def revoke(args, environ):
    config = launcher.read_config(args.config)
    if not environ.get("PROVISION_ATTEMPT"):
        raise ValueError("needs PROVISION_ATTEMPT, the attempt whose pod the key signed in to")
    marker = f"{KEY_MARKER_PREFIX}{attempt_name(environ, 'PROVISION_ATTEMPT')}"
    apis = launcher.GitHubAndSafeClient(config, environ, enable_github=False)
    try:
        revoked = delete_keys(apis, owned_by(marker))
    except launcher.SafeRequestError as error:
        say(f"refused: {error}")
        return 1
    print(json.dumps({"revoked": revoked}))
    return 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("wait", "execute", "revoke"):
        commands.add_parser(name).add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return {"wait": wait, "execute": execute, "revoke": revoke}[args.command](args, environ)
    except (OSError, ValueError, KeyError) as error:
        say(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
