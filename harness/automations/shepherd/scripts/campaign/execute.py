"""Run one attempt's campaigns in its Primus-SaFE pod, from the shepherd's CPU runner for SaFE: the step
`Run campaigns as UID 65534` of run-on-safe.yml's job execute.

    execute.py --config safe-mcp.md

It takes the campaign manager.py check wrote to RUNNER_TEMP/campaign: container.env, and spec.json for one
campaign or 0/spec.json ... <n-1>/spec.json for 2 to manager.max_campaigns_per_gpu() of them; anything else
there, a stale output included, refuses the run before anything is done. Signed in to the pod
WORKLOAD_ID through safe/ssh.py's open_pod_session, it puts the pod's part of this checkout's scripts/ (POD_SCRIPT_PATHS,
no bytecode) and the campaign under POD_DIR, root's alone, and starts `bash scripts/campaign/run_in_pod.sh`
there once, detached, with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL, both required, given on that call's
stdin alone.

In the pod, the start takes an exclusive flock on POD_DIR/lock and marks POD_DIR/started before the worker
exists; the worker holds the lock as long as it lives, runs run_in_pod.sh without the lock's descriptor, and
renames the exit code into POD_DIR/exit_code before it lets go. A start that comes again, after a dropped
connection, starts nothing; a worker gone without an exit code is reported at once and never started again.
Each status call waits in the pod, on the lock, up to STATUS_WAIT_SECONDS.

Of the pod, only fixed status lines and the uid POD_DIR/uid says the campaigns ran as are read into the job:
the campaign's log stays in the pod, and log_tail.txt is how it is read. Each of manager's
CAMPAIGN_ARTIFACT_FILES the pod returned as a regular file under campaign/out (campaign/out/<n> for several)
is copied with scp outside RUNNER_TEMP/campaign/out, checked (a regular file of at most OUTPUT_MAX_BYTES, and
result.json a JSON object), and only then moved into it; a failed campaign's are kept too. It exits with the
campaigns' failing code, else 1 when the uid is not 65534, the worker was lost, an output could not be
fetched or is not valid, a campaign that ended 0 did not return all three files, or the key could not be
removed, else 0; 128 + the signal when it was stopped. It exits 2 when its configuration or environment is
wrong, having done nothing.
"""

import argparse
import io
import json
import os
import re
import shlex
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign import manager  # noqa: E402
from safe import ssh, workload  # noqa: E402

POD_DIR = "/root/shepherd"
POD_SCRIPT_PATHS = (
    "campaign/run_in_pod.sh",
    "campaign/runtime",
    "campaign/manager.py",
    "campaign/read_output.py",
    "run_on_safe_status.py",
    "github_api.py",
    "safe/__init__.py",
    "safe/config.py",
)
CAMPAIGN_UID = "65534"
STATUS_WAIT_SECONDS = 240
EXIT_STATUS_PATTERN = re.compile(rb"ended ([0-9]{1,3})\n")


def log_message(text, to_stdout=False):
    ssh.log_message(text, to_stdout, "execute.py")


def collect_campaign_inputs(campaign):
    """The files manager.py check wrote to the campaign's directory, as relative paths, and the campaigns'
    subdirectories of their outputs; ValueError for a directory with anything else in it."""
    if campaign.is_symlink() or not campaign.is_dir():
        raise ValueError(f"{campaign} is not the checked campaign's directory")
    names = {entry.name for entry in campaign.iterdir()}
    if "container.env" not in names:
        raise ValueError(f"{campaign} has no container.env")
    if "spec.json" in names:
        campaign_subdirs = [""]
    else:
        campaign_count = len([name for name in names if name.isdigit()])
        max_campaigns = manager.max_campaigns_per_gpu()
        if not 2 <= campaign_count <= max_campaigns:
            raise ValueError(
                f"{campaign} has no spec.json, nor 2 to {max_campaigns} campaigns' <n>/spec.json"
            )
        campaign_subdirs = [str(campaign_index) for campaign_index in range(campaign_count)]
    files = [
        "container.env",
        *(f"{subdir}/spec.json" if subdir else "spec.json" for subdir in campaign_subdirs),
    ]
    unexpected = sorted(names - {name.split("/")[0] for name in files}) + sorted(
        f"{subdir}/{name}"
        for subdir in campaign_subdirs
        if subdir and (campaign / subdir).is_dir() and not (campaign / subdir).is_symlink()
        for name in {entry.name for entry in (campaign / subdir).iterdir()} - {"spec.json"}
    )
    if unexpected:
        raise ValueError(
            f"{campaign} has what manager.py check did not write this run: {', '.join(unexpected)}"
        )
    for name in files:
        path = campaign / name
        if path.is_symlink() or not path.is_file() or (path.parent != campaign and path.parent.is_symlink()):
            raise ValueError(f"{campaign}: {name} is not a regular file")
    return files, campaign_subdirs


def filter_archive_member(info):
    """A member of the upload as root's alone: no bytecode, and nothing but regular files and folders."""
    if "__pycache__" in info.name.split("/") or info.name.endswith(".pyc"):
        return None
    if not (info.isfile() or info.isdir()):
        raise ValueError(f"{info.name} is not a regular file or folder")
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mode = 0o700 if info.isdir() or info.mode & 0o100 else 0o600
    return info


def build_upload_archive(campaign, files):
    """A tar of POD_SCRIPT_PATHS under scripts/ and of the campaign's files under campaign/."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in POD_SCRIPT_PATHS:
            archive.add(SCRIPTS_DIR / name, f"scripts/{name}", filter=filter_archive_member)
        for name in files:
            archive.add(campaign / name, f"campaign/{name}", filter=filter_archive_member)
    return buffer.getvalue()


def wrap_pod_command(script):
    return f"cd {shlex.quote(POD_DIR)} || exit 90\n{script}"


def build_upload_command():
    pod_dir = shlex.quote(POD_DIR)
    return (
        "umask 077\n"
        f"if [ -e {pod_dir}/started ]; then cat > /dev/null; echo launched-before; exit 0; fi\n"
        f"rm -rf {pod_dir} && mkdir -p {pod_dir} && tar -x --no-same-owner -f - -C {pod_dir} && echo uploaded\n"
    )


def build_start_command():
    """Start run_in_pod.sh once, detached, holding the lock; a start that comes again starts nothing."""
    return wrap_pod_command(
        "IFS= read -r ANTHROPIC_API_KEY && IFS= read -r ANTHROPIC_BASE_URL || exit 91\n"
        "export ANTHROPIC_API_KEY ANTHROPIC_BASE_URL\n"
        "exec 9>> lock || exit 92\n"
        "flock -n 9 && [ ! -e started ] || { echo launched-before; exit 0; }\n"
        ": > started || exit 93\n"
        "setsid bash -c 'bash scripts/campaign/run_in_pod.sh 9>&-; echo $? > exit_code.tmp;"
        " mv -f exit_code.tmp exit_code' < /dev/null > run.log 2>&1 &\n"
        "echo launched\n"
    )


def build_status_command():
    """One line: `ended <code>`, `running` while the worker holds the lock, `lost` once it is gone without an
    exit code, or `unlaunched`."""
    return wrap_pod_command(
        "[ -e started ] || { echo unlaunched; exit 0; }\n"
        "exec 9>> lock || exit 92\n"
        f"flock -w {STATUS_WAIT_SECONDS} -E 75 9; held=$?\n"
        "if [ $held = 75 ]; then echo running; elif [ $held != 0 ]; then exit 94;\n"
        "elif [ -f exit_code ]; then printf 'ended %s\\n' \"$(cat exit_code)\"; else echo lost; fi\n"
    )


def build_output_report_command(candidates):
    """The uid the campaigns ran as, then the outputs the pod has as regular files, one a line."""
    return wrap_pod_command(
        'uid=; if [ -f uid ] && [ ! -L uid ]; then uid=$(head -c 20 uid); fi; printf "%s\\n" "$uid"\n'
        "cd campaign/out 2> /dev/null || exit 0\n"
        f"for f in {' '.join(candidates)}; do\n"
        '  if [ -f "$f" ] && [ ! -L "$f" ] && [ ! -L "${f%/*}" ]; then echo "$f"; fi\n'
        "done\n"
    )


def wait_for_campaign(ssh_client):
    """The campaigns' exit code once they ended; None when their worker is gone without one."""
    while True:
        status = ssh_client.run_command("reading the campaign", build_status_command())
        if status == b"running\n":
            continue
        if status == b"lost\n":
            return None
        exit_status = EXIT_STATUS_PATTERN.fullmatch(status)
        if not exit_status:
            raise workload.SafeRequestError("the campaign's status in the pod is neither running nor ended")
        return int(exit_status.group(1))


def output_validation_error(path, name):
    if path.is_symlink() or not path.is_file():
        return "did not come back as a regular file"
    if path.stat().st_size > manager.OUTPUT_MAX_BYTES:
        return f"is larger than {manager.OUTPUT_MAX_BYTES} bytes"
    if name == "result.json":
        try:
            if not isinstance(json.loads(path.read_bytes()), dict):
                return "is not a JSON object"
        except ValueError:
            return "is not JSON"
    return None


def download_campaign_outputs(
    ssh_client, campaign_subdirs, available_outputs, output_dir, work_dir, campaign_succeeded
):
    """Fetch each output the pod listed into work_dir, then move each valid one into output_dir; the
    problems."""
    problems, staging = [], work_dir / "fetched"
    staging.mkdir()
    for subdir in campaign_subdirs:
        missing = []
        for name in manager.CAMPAIGN_ARTIFACT_FILES:
            relative = f"{subdir}/{name}" if subdir else name
            if relative not in available_outputs:
                missing.append(name)
                continue
            local_path = staging / relative.replace("/", "-")
            ssh_client.download_file(f"{POD_DIR}/campaign/out/{relative}", local_path)
            problem = output_validation_error(local_path, name)
            if problem:
                problems.append(f"out/{relative} {problem}")
                continue
            (output_dir / subdir).mkdir(parents=True, exist_ok=True)
            os.replace(local_path, output_dir / relative)
        if campaign_succeeded and missing:
            problems.append(f"the campaign ended 0 but out/{subdir or '.'} lacks {', '.join(missing)}")
    return problems


def run_remote_campaigns(ssh_client, pod_id, archive, secrets, campaign_subdirs, output_dir, work_dir):
    """The campaigns' exit code, and the problems after it."""
    state = ssh_client.run_command("uploading the campaign", build_upload_command(), archive)
    state = state.decode(errors="replace").strip()
    if state != "launched-before":
        state = ssh_client.run_command("starting the campaign", build_start_command(), secrets)
        state = state.decode(errors="replace").strip()
    log_message(f"campaign in {POD_DIR} of pod {pod_id}: {state}", to_stdout=True)
    exit_code, problems = wait_for_campaign(ssh_client), []
    if exit_code is None:
        exit_code = 1
        problems.append(
            "the campaign's worker in the pod ended without an exit code; it is not started again"
        )
    else:
        log_message(f"the campaign ended, exit {exit_code}", to_stdout=True)
    candidates = [
        f"{subdir}/{name}" if subdir else name
        for subdir in campaign_subdirs
        for name in manager.CAMPAIGN_ARTIFACT_FILES
    ]
    report = ssh_client.run_command("listing the outputs", build_output_report_command(candidates))
    uid, *available_outputs = report.decode(errors="replace").split("\n")
    if uid == CAMPAIGN_UID:
        log_message(f"{POD_DIR}/uid: the campaigns ran as uid {CAMPAIGN_UID}", to_stdout=True)
    else:
        problems.append(
            f"{POD_DIR}/uid is not {CAMPAIGN_UID}: the campaigns did not run as uid {CAMPAIGN_UID}"
        )
    try:
        problems += download_campaign_outputs(
            ssh_client, campaign_subdirs, set(available_outputs), output_dir, work_dir, exit_code == 0
        )
    except workload.SafeRequestError as error:
        problems.append(str(error))
    return exit_code, problems


def execute_campaigns(args, environ):
    config = workload.read_config(args.config)
    workload_id, workload_name = ssh.workload_identity_from_env(environ)
    runner_temp = environ.get("RUNNER_TEMP", "")
    if not runner_temp or not Path(runner_temp).is_dir():
        raise ValueError("RUNNER_TEMP is not a directory")
    model_key, model_url = environ.get("ANTHROPIC_API_KEY", ""), environ.get("ANTHROPIC_BASE_URL", "")
    if not model_key or not model_url or any(mark in model_key + model_url for mark in "\n\r\0"):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_BASE_URL is empty or not one line")
    workload.register_sensitive_values(model_key)
    campaign = Path(runner_temp) / "campaign"
    files, campaign_subdirs = collect_campaign_inputs(campaign)
    archive = build_upload_archive(campaign, files)
    ssh.load_pinned_gateways()
    api_client = workload.WorkflowApiClient(config, environ, enable_github=False)
    secrets = f"{model_key}\n{model_url}\n".encode()
    work_dir = Path(tempfile.mkdtemp(prefix="shepherd-ssh-", dir=runner_temp))
    exit_code, problems = 1, []
    try:
        with ssh.open_pod_session(api_client, config, environ, workload_id, workload_name, work_dir) as (
            ssh_client,
            pod_id,
        ):
            exit_code, problems = run_remote_campaigns(
                ssh_client, pod_id, archive, secrets, campaign_subdirs, campaign / "out", work_dir
            )
    except workload.SafeRequestError as error:
        problems.append(f"refused: {error}")
        exit_code = exit_code or 1
    except ssh.RunnerInterrupted as stop:
        exit_code, problems = 128 + stop.signum, [*problems, f"stopped by {stop}"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    for problem in problems:
        log_message(problem)
    return exit_code or (1 if problems else 0)


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return execute_campaigns(args, environ)
    except (OSError, ValueError, KeyError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
