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
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign import checkpoint, progress
from campaign.notify import notify
from campaign.pod.result import (
    CAMPAIGN_ARTIFACT_FILES,
    CHECKPOINT_FILE,
    OUTPUT_MAX_BYTES,
    STEP_NAMES,
    find_failure,
    find_loop_ending,
)
from campaign.runtime.campaign_io import MIN_LOOP_MINUTES, read_deadline
from github.api import GitHubApiError
from safe import client, ssh, workload
from safe import config as safe_config

POD_DIR = "/root/shepherd"
POD_SCRIPT_PATHS = ("campaign/pod", "campaign/runtime")
CAMPAIGN_UID = "65534"
STATUS_WAIT_SECONDS = 60
UPLOAD_REPLY = re.compile(rb"(?P<state>uploaded|launched-before)\n")
START_REPLY = re.compile(rb"(?P<state>launched|launched-before)\n")
STATUS_REPLY = re.compile(
    rb"(?:(?P<state>running|lost|unlaunched)\n(?P<snapshots>(?:[0-9]{1,3}\n)*)|ended (?P<exit_code>[0-9]{1,3})\n)"
    rb"(?P<phases>(?:[0-9]{1,3} (?:running|validating|finished)\n)*)"
)
REPORT_REPLY = re.compile(rb"(?P<uid>[^\n]*)\n(?P<outputs>(?:[^\n]+\n)*)listed\n")
FAILURE_EVIDENCE = {
    "prepare": "prepare_tail",
    "baseline-stress": "baseline_stress_tail",
    "agent": "agent_log_tail",
    "loop": "forge_loop_tail",
    "export-check": "export_check_tail",
    "validate": "validate_tail",
    "stress": "stress_tail",
}


def log_message(text, to_stdout=False):
    ssh.log_message(text, to_stdout, "execute.py")


def collect_campaign_inputs(campaign):
    if campaign.is_symlink() or not campaign.is_dir():
        raise ValueError(f"{campaign} is not the checked campaign's directory")
    names = {entry.name for entry in campaign.iterdir()}
    if "container.env" not in names:
        raise ValueError(f"{campaign} has no container.env")
    if "spec.json" in names:
        campaign_subdirs = [""]
    else:
        campaign_count = len([name for name in names if name.isdigit()])
        if campaign_count < 2:
            raise ValueError(f"{campaign} has no spec.json, nor 2 or more campaigns' <n>/spec.json")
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
    if "__pycache__" in info.name.split("/") or info.name.endswith(".pyc"):
        return None
    if not (info.isfile() or info.isdir()):
        raise ValueError(f"{info.name} is not a regular file or folder")
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mode = 0o700 if info.isdir() or info.mode & 0o100 else 0o600
    return info


def build_upload_archive(campaign, files, restored):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in POD_SCRIPT_PATHS:
            archive.add(SCRIPTS_DIR / name, f"scripts/{name}", filter=filter_archive_member)
        for name in files:
            archive.add(campaign / name, f"campaign/{name}", filter=filter_archive_member)
        for name, path in restored.items():
            archive.add(path, f"campaign/{name}", filter=filter_archive_member)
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
    return wrap_pod_command(
        "IFS= read -r ANTHROPIC_API_KEY && IFS= read -r ANTHROPIC_BASE_URL || exit 91\n"
        "export ANTHROPIC_API_KEY ANTHROPIC_BASE_URL\n"
        "exec 9>> lock || exit 92\n"
        "flock -n 9 && [ ! -e started ] || { echo launched-before; exit 0; }\n"
        ": > started || exit 93\n"
        "setsid bash -c 'bash scripts/campaign/pod/run.sh 9>&-; echo $? > exit_code.tmp;"
        " mv -f exit_code.tmp exit_code' < /dev/null > run.log 2>&1 &\n"
        "echo launched\n"
    )


def build_status_command():
    list_phases = (
        "[ ! -f campaign_dirs ] || python3 -I -B scripts/campaign/pod/collect_outputs.py phases"
        f" --uid {CAMPAIGN_UID} --dirs campaign_dirs --finished finished 2> /dev/null || :\n"
    )
    return wrap_pod_command(
        "[ -e started ] || { echo unlaunched; exit 0; }\n"
        "exec 9>> lock || exit 92\n"
        "flock -n -E 75 9; held=$?\n"
        "if [ $held = 75 ]; then\n"
        "  echo running\n"
        "  [ -f campaign_dirs ] || exit 0\n"
        f"  python3 -I -B scripts/campaign/pod/collect_outputs.py snapshot --uid {CAMPAIGN_UID}"
        " --dirs campaign_dirs --to campaign/checkpoint 2> /dev/null\n"
        f"  {list_phases}"
        "  exit 0\n"
        "fi\n"
        "[ $held = 0 ] || exit 94\n"
        f"[ -e exit_code ] || {{ echo lost; {list_phases.rstrip()}; exit 0; }}\n"
        "code=$(cat exit_code) || exit 95\n"
        "case $code in ''|*[!0-9]*) exit 96;; esac\n"
        "printf 'ended %s\\n' \"$code\"\n"
        f"{list_phases}"
    )


def build_output_report_command(candidates):
    return wrap_pod_command(
        'uid=; if [ -f uid ] && [ ! -L uid ]; then uid=$(head -c 20 uid); fi; printf "%s\\n" "$uid"\n'
        "if cd campaign 2> /dev/null; then\n"
        f"  for f in {' '.join(candidates)}; do\n"
        '    d=$f; while [ "$d" != "${d%/*}" ]; do d=${d%/*}; [ -L "$d" ] && continue 2; done\n'
        '    if [ -f "$f" ] && [ ! -L "$f" ]; then echo "$f"; fi\n'
        "  done\n"
        "fi\n"
        "echo listed\n"
    )


def publish_phases(published, reply, count):
    for line in reply.decode().splitlines():
        index, phase = line.split()
        if int(index) < count and (int(index), phase) not in published:
            published.append((int(index), phase))
            notify(phase, int(index))


def wait_for_campaign(ssh_client, keep_snapshots, count):
    published = []
    while True:
        status = ssh_client.run_command(
            "reading the campaign", build_status_command(), STATUS_REPLY, read_only=True
        )
        publish_phases(published, status["phases"], count)
        if status["state"] == b"running":
            keep_snapshots({int(index) for index in status["snapshots"].split()})
            time.sleep(STATUS_WAIT_SECONDS)
            continue
        if status["state"] == b"lost":
            started = dict.fromkeys(index for index, _ in published)
            publish_phases(published, "".join(f"{index} finished\n" for index in started).encode(), count)
            return None
        if status["state"] == b"unlaunched":
            raise client.SafeRequestError("the pod has no started campaign to read")
        return int(status["exit_code"])


def read_output(path, name, spec):
    if path.is_symlink() or not path.is_file():
        return None, "did not come back as a regular file"
    if path.stat().st_size > OUTPUT_MAX_BYTES:
        return None, f"is larger than {OUTPUT_MAX_BYTES} bytes"
    if name != "result.json":
        return None, None
    try:
        result = json.loads(path.read_bytes())
    except (ValueError, RecursionError):
        return None, "is not JSON"
    if not isinstance(result, dict):
        return None, "is not a JSON object"
    if any(result.get(key) != spec.get(key) for key in ("id", "issue", "target", "start_from")):
        return None, "does not match the checked campaign"
    return result, None


def is_step(step):
    return (
        isinstance(step, dict)
        and step.get("stage") in STEP_NAMES
        and ("exit_code" not in step or (type(step["exit_code"]) is int and 0 <= step["exit_code"] <= 255))
    )


def campaign_result_problem(result, label, folder):
    steps, ended = result.get("steps"), result.get("ended")
    if not isinstance(steps, list) or not all(map(is_step, steps)):
        return f"{label}'s result.json has no well-formed steps"
    if ended != find_loop_ending(result.get("loop")):
        return f"{label}'s result.json has an ended its loop state does not give"
    failure = find_failure(steps, ended)
    if "failure" not in result or result["failure"] != failure:
        return f"{label}'s result.json has a failure that does not match its steps"
    if failure is None:
        return None
    exit_text = "" if failure["code"] is None else f" (exit {failure['code']})"
    evidence = FAILURE_EVIDENCE.get(failure["stage"])
    where = f"{evidence} in result.json" if evidence else "log_tail.txt"
    return f"{label} failed at {failure['stage']}{exit_text}: see {where} of out/{folder} in the artifact"


def download_campaign_outputs(ssh_client, campaign_subdirs, specs, available_outputs, output_dir, work_dir):
    problems, staging = [], work_dir / "fetched"
    staging.mkdir()
    for subdir, spec in zip(campaign_subdirs, specs):
        missing, result = [], None
        for name in CAMPAIGN_ARTIFACT_FILES:
            relative = f"{subdir}/{name}" if subdir else name
            if f"out/{relative}" not in available_outputs:
                missing.append(name)
                continue
            local_path = staging / relative.replace("/", "-")
            try:
                ssh_client.download_file(f"{POD_DIR}/campaign/out/{relative}", local_path)
            except client.SafeRequestError as error:
                problems.append(f"out/{relative} could not be fetched: {error}")
                continue
            content, problem = read_output(local_path, name, spec)
            if problem:
                problems.append(f"out/{relative} {problem}")
                continue
            (output_dir / subdir).mkdir(parents=True, exist_ok=True)
            os.replace(local_path, output_dir / relative)
            if name == "result.json":
                result = content
        if missing:
            problems.append(f"out/{subdir or '.'} lacks {', '.join(missing)}")
        if result is not None:
            problem = campaign_result_problem(result, f"campaign {subdir}".strip(), subdir or ".")
            if problem:
                problems.append(problem)
    return problems


def download_checkpoints(ssh_client, specs, main_sha, environ, available_outputs, checkpoint_dir, work_dir):
    if not environ.get(checkpoint.KEY_VARIABLE):
        log_message(f"{checkpoint.KEY_VARIABLE} is not set: no checkpoint is kept", to_stdout=True)
        return []
    problems = []
    for index, spec in enumerate(specs):
        relative = f"checkpoint/{index}/{CHECKPOINT_FILE}"
        if (
            relative not in available_outputs
            or (checkpoint_dir / str(index) / checkpoint.SEALED_FILE).exists()
        ):
            continue
        local_path = work_dir / f"checkpoint-{index}.tar.gz"
        try:
            ssh_client.download_file(f"{POD_DIR}/campaign/{relative}", local_path)
            checkpoint.seal(local_path, spec, main_sha, environ, index, checkpoint_dir)
        except (client.SafeRequestError, ValueError, OSError) as error:
            problems.append(f"{relative} could not be kept: {error}")
    checkpoint.write_listing(checkpoint_dir, checkpoint_dir.parent / checkpoint.LISTING_FILE)
    return problems


def run_remote_campaigns(
    ssh_client, pod_id, archive, secrets, campaign_subdirs, specs, main_sha, environ, campaign, work_dir
):
    state = ssh_client.run_command("uploading the campaign", build_upload_command(), UPLOAD_REPLY, archive)
    state = state["state"].decode()
    if state != "launched-before":
        state = ssh_client.run_command("starting the campaign", build_start_command(), START_REPLY, secrets)
        state = state["state"].decode()
    log_message(f"campaign in {POD_DIR} of pod {pod_id}: {state}", to_stdout=True)
    checkpoint_dir, snapshots_tried = campaign.parent / "checkpoint", set()

    def keep_snapshots(indices):
        fresh = {f"checkpoint/{index}/{CHECKPOINT_FILE}" for index in indices - snapshots_tried}
        snapshots_tried.update(indices)
        for problem in download_checkpoints(
            ssh_client, specs, main_sha, environ, fresh, checkpoint_dir, work_dir
        ):
            log_message(f"{problem}; it is tried again when the campaigns end")

    exit_code, problems = wait_for_campaign(ssh_client, keep_snapshots, len(specs)), []
    if exit_code is None:
        exit_code = 1
        problems.append(
            "the campaign's worker in the pod ended without an exit code; it is not started again"
        )
    else:
        log_message(f"the campaign ended, exit {exit_code}", to_stdout=True)
    candidates = [
        f"out/{subdir}/{name}" if subdir else f"out/{name}"
        for subdir in campaign_subdirs
        for name in CAMPAIGN_ARTIFACT_FILES
    ] + [f"checkpoint/{index}/{CHECKPOINT_FILE}" for index in range(len(specs))]
    report = ssh_client.run_command(
        "listing the outputs", build_output_report_command(candidates), REPORT_REPLY, read_only=True
    )
    uid = report["uid"].decode(errors="replace")
    available_outputs = report["outputs"].decode(errors="replace").splitlines()
    if uid == CAMPAIGN_UID:
        log_message(f"{POD_DIR}/uid: the campaigns ran as uid {CAMPAIGN_UID}", to_stdout=True)
    else:
        problems.append(
            f"{POD_DIR}/uid is not {CAMPAIGN_UID}: the campaigns did not run as uid {CAMPAIGN_UID}"
        )
    problems += download_campaign_outputs(
        ssh_client,
        campaign_subdirs,
        specs,
        set(available_outputs),
        campaign / "out",
        work_dir,
    )
    problems += download_checkpoints(
        ssh_client,
        specs,
        main_sha,
        environ,
        set(available_outputs),
        checkpoint_dir,
        work_dir,
    )
    return exit_code, problems


def read_main_sha(campaign):
    for line in (campaign / "container.env").read_text().splitlines():
        if line.startswith("MAIN_SHA="):
            return line.removeprefix("MAIN_SHA=")
    raise ValueError(f"{campaign}/container.env has no MAIN_SHA")


def read_pod_end(api_client, config, workload_id, workload_name, workspace):
    user_id = ssh.fetch_safe_user_id(api_client)
    details = ssh.retry_transient_errors(
        f"reading workload {workload_id}",
        lambda: workload.fetch_verified_workload(
            api_client, config, workload_id, workload_name, workspace, user_id
        ),
    )
    timeout_seconds = details.get("timeout")
    if not isinstance(details.get("startTime"), str) or not safe_config.is_strict_integer(timeout_seconds):
        raise client.SafeRequestError(f"workload {workload_id} gives no startTime and timeout")
    started = datetime.fromisoformat(details["startTime"].removesuffix("Z"))
    return started.replace(tzinfo=started.tzinfo or timezone.utc).timestamp() + timeout_seconds


def fit_campaigns_to_pod(campaign, specs, pod_end, now):
    """Shorten TIMEOUT_MINUTES to what the queues left of the pod and the request's deadline."""
    env_path = campaign / "container.env"
    lines = env_path.read_text().splitlines()
    (planned,) = [
        int(line.removeprefix("TIMEOUT_MINUTES=")) for line in lines if line.startswith("TIMEOUT_MINUTES=")
    ]
    end = min([pod_end, *(read_deadline(spec.get("deadline")) for spec in specs if spec.get("deadline"))])
    available = int(end - now) // 60
    if available < progress.min_pod_minutes(len(specs)):
        raise client.SafeRequestError(
            f"{available} minutes left for {len(specs)} campaigns gives each loop"
            f" under the {MIN_LOOP_MINUTES} minutes it needs"
        )
    minutes = min(planned, available - progress.POD_AFTER_CAMPAIGN_MINUTES)
    lines = [f"TIMEOUT_MINUTES={minutes}" if line.startswith("TIMEOUT_MINUTES=") else line for line in lines]
    env_path.write_text("".join(f"{line}\n" for line in lines))
    log_message(f"the campaigns have {minutes} of the {planned} minutes check planned", to_stdout=True)


def restore_checkpoints(campaign_subdirs, specs, main_sha, environ, prior_dir, work_dir):
    restored = {}
    for subdir, spec in zip(campaign_subdirs, specs):
        if spec.get("resume") is not None:
            name = f"{subdir}/{CHECKPOINT_FILE}" if subdir else CHECKPOINT_FILE
            path = work_dir / f"restored-{subdir or 0}.tar.gz"
            checkpoint.restore(spec, main_sha, environ, prior_dir, path)
            restored[name] = path
    return restored


def execute_campaigns(args, environ):
    config = safe_config.read_config(args.config)
    workload_id, workload_name, workspace = ssh.workload_identity_from_env(environ, config)
    runner_temp = environ.get("RUNNER_TEMP", "")
    if not runner_temp or not Path(runner_temp).is_dir():
        raise ValueError("RUNNER_TEMP is not a directory")
    model_key, model_url = environ.get("ANTHROPIC_API_KEY", ""), environ.get("ANTHROPIC_BASE_URL", "")
    if not model_key or not model_url or any(mark in model_key + model_url for mark in "\n\r\0"):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_BASE_URL is empty or not one line")
    client.register_sensitive_values(model_key)
    campaign = Path(runner_temp) / "campaign"
    files, campaign_subdirs = collect_campaign_inputs(campaign)
    specs = [json.loads((campaign / subdir / "spec.json").read_text()) for subdir in campaign_subdirs]
    main_sha = read_main_sha(campaign)
    checkpoint_dir = Path(runner_temp) / "checkpoint"
    checkpoint.write_listing(checkpoint_dir, checkpoint_dir.parent / checkpoint.LISTING_FILE)
    work_dir = Path(tempfile.mkdtemp(prefix="shepherd-ssh-", dir=runner_temp))
    exit_code, problems = 1, []
    try:
        api_client = client.SafeClient(config, environ)
        pod_end = read_pod_end(api_client, config, workload_id, workload_name, workspace)
        fit_campaigns_to_pod(campaign, specs, pod_end, time.time())
        restored = restore_checkpoints(
            campaign_subdirs, specs, main_sha, environ, Path(runner_temp) / "prior", work_dir
        )
        archive = build_upload_archive(campaign, files, restored)
        secrets = f"{model_key}\n{model_url}\n".encode()
        with ssh.open_pod_session(
            api_client, config, environ, workload_id, workload_name, workspace, work_dir
        ) as (ssh_client, pod_id):
            exit_code, problems = run_remote_campaigns(
                ssh_client,
                pod_id,
                archive,
                secrets,
                campaign_subdirs,
                specs,
                main_sha,
                environ,
                campaign,
                work_dir,
            )
    except client.SafeRequestError as error:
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
    parser = argparse.ArgumentParser(description="Run one attempt's campaigns in its Primus-SaFE pod.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return execute_campaigns(args, environ)
    except (OSError, ValueError, KeyError, GitHubApiError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
