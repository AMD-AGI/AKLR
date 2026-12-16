import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github import run_on_safe
from github.run_on_safe import RUN_ATTEMPT_PATTERN, RUN_ID_PATTERN, WORKFLOW

from safe import client
from safe import config as safe_config
from safe.client import SafeRequestError, SafeTransientError, redact

WORKLOAD_NAME_PATTERN = re.compile(r"shepherd-[1-9][0-9]{0,19}-[1-9][0-9]{0,9}")
TERMINAL_WORKLOAD_PHASES = ("Succeeded", "Failed", "Stopped", "Evicted")
WORKLOAD_PAGE_SIZE = 1000
LISTING_PAGE_SIZE = 100
WORKLOAD_KIND = "PyTorchJob"
PENDING_TIMEOUT_SECONDS = 6 * 60 * 60
IDLE_ENTRYPOINT = "exec sleep {seconds}\n"
LISTING_SECONDS = 120
LISTING_INTERVAL_SECONDS = 2


def require_env_vars(environ, *names):
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"needs {', '.join(missing)}")


def read_aiter_image(path):
    image = json.loads(Path(path).read_text(encoding="utf-8")).get("aiter_image")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("stack.json's aiter_image is not an image pinned by digest")
    return image


def build_provision_plan(given_inputs, config, gpus=1):
    workspace = given_inputs.get("workspace")
    if not isinstance(workspace, str) or workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workspace {workspace!r} is not one of allowed_workspaces")
    gpus = safe_config.parse_positive_gpu_count(gpus, "POD_GPUS")
    sizes = safe_config.resolve_resource_sizes(given_inputs, config, gpus=gpus)
    plan = {"workspace": workspace, "gpus": gpus, "sizes": sizes}
    deadline = json.loads(given_inputs.get("payload") or "{}").get("deadline")
    if deadline:
        cutoff = datetime.strptime(deadline, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        plan["deadline"] = int(cutoff.timestamp())
    return plan


def list_shepherd_workloads(api_client, config):
    workloads = []
    for workspace in config["allowed_workspaces"]:
        offset, total = 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode(
                {"limit": WORKLOAD_PAGE_SIZE, "offset": offset, "workspaceId": workspace}
            )
            _, workload_page = api_client.request("GET", f"/workloads?{query}")
            workload_page = workload_page if isinstance(workload_page, dict) else {}
            total, items = workload_page.get("totalCount"), workload_page.get("items")
            items = [] if items is None and total == 0 else items
            whole_page = isinstance(items, list) and all(isinstance(item, dict) for item in items)
            if (
                not whole_page
                or not safe_config.is_strict_integer(total)
                or len(items) != min(WORKLOAD_PAGE_SIZE, max(total - offset, 0))
            ):
                raise SafeRequestError("GET /api/v1/workloads: not a whole list of workloads")
            workloads.extend(
                {"workspaceId": workspace, **item}
                for item in items
                if isinstance(item.get("displayName"), str)
                and WORKLOAD_NAME_PATTERN.fullmatch(item["displayName"])
            )
            offset += len(items)
    return workloads


def list_active_workloads(api_client, config):
    try:
        workloads = list_shepherd_workloads(api_client, config)
    except SafeRequestError as error:
        raise SafeRequestError(f"could not count the running pods: {error}") from None
    return [workload for workload in workloads if workload.get("phase") not in TERMINAL_WORKLOAD_PHASES]


def fetch_current_user_id(api_client):
    _, user = api_client.request("GET", "/users/self")
    user_id = user.get("id") if isinstance(user, dict) else None
    if not (isinstance(user_id, str) and user_id.strip()):
        raise SafeRequestError("GET /api/v1/users/self: no user id")
    return user_id


def verify_workload_ownership(
    workload_details, expected_id, expected_name, expected_workspace, expected_user_id, config
):
    if not isinstance(workload_details, dict):
        raise SafeRequestError(f"workload {expected_id} is not an object")
    wrong = []
    for field, expected in (("workloadId", expected_id), ("displayName", expected_name)):
        if workload_details.get(field) != expected:
            wrong.append(f"its {field} is {workload_details.get(field)!r}, not {expected!r}")
    workspace = workload_details.get("workspaceId")
    if workspace != expected_workspace:
        wrong.append(f"its workspaceId is {workspace!r}, not {expected_workspace!r}")
    elif workspace not in config["allowed_workspaces"]:
        wrong.append(f"its workspaceId {workspace!r} is not one of allowed_workspaces")
    if workload_details.get("userId") != expected_user_id:
        wrong.append(f"its userId is {workload_details.get('userId')!r}, not {expected_user_id!r}")
    gvk = workload_details.get("groupVersionKind")
    kind = gvk.get("kind") if isinstance(gvk, dict) else None
    if kind != WORKLOAD_KIND:
        wrong.append(f"its kind is {kind!r}, not {WORKLOAD_KIND!r}")
    if wrong:
        raise SafeRequestError(f"workload {expected_id} is not this attempt's: {'; '.join(wrong)}")
    return workload_details


def is_owned_listing(item, workload_id, workload_name, workspace, user_id, config):
    try:
        verify_workload_ownership(item, workload_id, workload_name, workspace, user_id, config)
    except SafeRequestError:
        return False
    return True


def wait_until_listed(api_client, config, workload_id, workload_name, workspace, user_id):
    query = urllib.parse.urlencode(
        {"limit": LISTING_PAGE_SIZE, "offset": 0, "workspaceId": workspace, "workloadId": workload_id}
    )
    deadline = time.monotonic() + LISTING_SECONDS
    while True:
        _, listed = api_client.request("GET", f"/workloads?{query}")
        listed = listed if isinstance(listed, dict) else {}
        total, items = listed.get("totalCount"), listed.get("items")
        items = [] if items is None and total == 0 else items
        if (
            not safe_config.is_strict_integer(total)
            or not isinstance(items, list)
            or not all(isinstance(item, dict) for item in items)
        ):
            raise SafeRequestError("GET /api/v1/workloads: not a list of workloads")
        if any(
            is_owned_listing(item, workload_id, workload_name, workspace, user_id, config) for item in items
        ):
            return
        if time.monotonic() >= deadline:
            raise SafeRequestError(
                f"SaFE did not list workload {workload_id} within {LISTING_SECONDS} seconds"
            )
        time.sleep(LISTING_INTERVAL_SECONDS)


def adopt_existing_workload(api_client, config, expected_id, workload_name, workspace, user_id, missing_ok):
    existing = fetch_verified_workload(
        api_client, config, expected_id, workload_name, workspace, user_id, missing_ok=missing_ok
    )
    if existing is None:
        return None
    phase = existing.get("phase")
    if phase in TERMINAL_WORKLOAD_PHASES:
        raise SafeRequestError(f"workload {expected_id} already exists and is {phase}")
    return expected_id


def submit_workload(api_client, image, plan, run, expected_id, expected_user_id, config):
    workload_name, sizes = safe_config.workload_name(*run), plan["sizes"]
    entry = IDLE_ENTRYPOINT.format(seconds=sizes["timeout_minutes"] * 60)
    pending = PENDING_TIMEOUT_SECONDS
    if deadline := plan.get("deadline"):
        # SaFE starts its runtime clock only after queueing. Bound both clocks.
        pending = min(pending, deadline - int(time.time()))
        if pending <= 0:
            raise SafeRequestError("campaign deadline passed before provisioning")
        seconds = sizes["timeout_minutes"] * 60
        entry = (
            f"left=$(({deadline} - $(date +%s)))\n"
            '[ "$left" -gt 0 ] || exit 0\n'
            f'[ "$left" -le {seconds} ] || left={seconds}\n'
            'exec sleep "$left"\n'
        )
    body = {
        "workloadId": expected_id,
        "displayName": workload_name,
        "description": f"run {run[0]} attempt {run[1]} of {WORKFLOW}",
        "workspaceId": plan["workspace"],
        "groupVersionKind": {"kind": WORKLOAD_KIND, "version": "v1"},
        "images": [image],
        "useWorkspaceStorage": False,
        "entryPoints": [base64.b64encode(entry.encode()).decode("ascii")],
        "resources": [
            {
                "replica": 1,
                "gpu": str(plan["gpus"]),
                "cpu": str(sizes["cpu"]),
                "memory": f"{sizes['memory_gi']}Gi",
                "sharedMemory": f"{sizes['shared_memory_gi']}Gi",
                "ephemeralStorage": f"{sizes['ephemeral_storage_gi']}Gi",
            }
        ],
        "timeout": sizes["timeout_minutes"] * 60,
        "pendingTimeout": pending,
    }
    owner = (api_client, config, expected_id, workload_name, plan["workspace"], expected_user_id)
    try:
        status, workload = api_client.request("POST", "/workloads", body, tolerated=(409,))
    except SafeTransientError:
        if adopt_existing_workload(*owner, missing_ok=True) is None:
            raise
        return expected_id
    if status == 409:
        return adopt_existing_workload(*owner, missing_ok=False)
    answered = workload.get("workloadId") if isinstance(workload, dict) else None
    if answered != expected_id:
        raise SafeRequestError(f"SaFE answered the create of {expected_id} with {answered!r}")
    return expected_id


def write_outputs(output, workload_id, attempt):
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"workload_id={workload_id}\nattempt={attempt}\n")
    except OSError as error:
        raise SafeRequestError(f"could not write the outputs: {error.strerror}") from None


def read_repository_id(environ):
    repo_id = environ["GITHUB_REPOSITORY_ID"]
    if not safe_config.REPO_ID_PATTERN.fullmatch(repo_id):
        raise ValueError("GITHUB_REPOSITORY_ID is not a whole number of at least 1")
    return repo_id


def provision(args, environ):
    config, image = safe_config.read_config(args.config), read_aiter_image(args.stack)
    legacy = environ.get("SHEPHERD_INPUTS") and not environ.get("SHEPHERD_INPUTS_JSON")
    inputs_var = "SHEPHERD_INPUTS" if legacy else "SHEPHERD_INPUTS_JSON"
    require_env_vars(
        environ,
        inputs_var,
        "POD_GPUS",
        "GITHUB_REPOSITORY_ID",
        "GITHUB_RUN_ID",
        "GITHUB_RUN_ATTEMPT",
        "GITHUB_OUTPUT",
    )
    repo_id = read_repository_id(environ)
    run = (environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if not RUN_ID_PATTERN.fullmatch(run[0]) or not RUN_ATTEMPT_PATTERN.fullmatch(run[1]):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    given_inputs = json.loads(environ[inputs_var])
    if not isinstance(given_inputs, dict):
        raise ValueError(f"{inputs_var} is not a JSON object")
    if "POD_MINUTES" in environ:
        given_inputs["timeout_minutes"] = int(environ["POD_MINUTES"])
    expected_id = safe_config.workload_id(repo_id, *run)
    workload_name = safe_config.workload_name(*run)
    api_client = client.SafeClient(config, environ)
    try:
        plan = build_provision_plan(given_inputs, config, gpus=environ["POD_GPUS"])
        user_id = fetch_current_user_id(api_client)
        running = len(list_active_workloads(api_client, config))
        if running >= config["max_concurrent"]:
            raise SafeRequestError(f"{running} pods run, and max_concurrent is {config['max_concurrent']}")
        workload_id = submit_workload(api_client, image, plan, run, expected_id, user_id, config)
        try:
            wait_until_listed(api_client, config, workload_id, workload_name, plan["workspace"], user_id)
            write_outputs(environ["GITHUB_OUTPUT"], workload_id, run[1])
        except SafeRequestError as error:
            try:
                removed = delete_verified_workload(
                    api_client, config, workload_id, workload_name, plan["workspace"], user_id
                )
            except SafeRequestError as rollback_error:
                raise SafeRequestError(
                    f"{error}; could not remove workload {workload_id}: {rollback_error}"
                ) from None
            raise SafeRequestError(f"{error}; workload {workload_id} is {removed['workload']}") from None
        provision_result = {
            "workload_id": workload_id,
            "workload_name": workload_name,
            "attempt": int(run[1]),
            "workspace": plan["workspace"],
            "gpus": plan["gpus"],
            **plan["sizes"],
        }
    except (SafeRequestError, safe_config.ResourceRequestError) as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    if environ.get("GITHUB_STEP_SUMMARY"):
        run_url = run_on_safe.build_run_url(environ, run[0])
        pod_url = safe_config.build_pod_url(config["url"], provision_result["workload_id"])
        line = run_on_safe.format_track_line(run[0], run_url, pod_url)
        try:
            with open(environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write(f"{line}\n")
        except OSError as error:
            print(
                f"workload.py: warning: could not write the step summary: {error.strerror}",
                file=sys.stderr,
            )
    print(json.dumps(provision_result))
    return 0


def fetch_verified_workload(
    api_client, config, workload_id, expected_name, expected_workspace, expected_user_id, missing_ok=False
):
    if not isinstance(workload_id, str) or not safe_config.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"{workload_id!r} is not a workload's id")
    if expected_workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workspace {expected_workspace!r} is not one of allowed_workspaces")
    status, workload_details = api_client.request(
        "GET", f"/workloads/{workload_id}", tolerated=(404,) if missing_ok else ()
    )
    if status == 404:
        return None
    verify_workload_ownership(
        workload_details, workload_id, expected_name, expected_workspace, expected_user_id, config
    )
    return workload_details


def delete_verified_workload(api_client, config, workload_id, workload_name, workspace, user_id):
    identity = (api_client, config, workload_id, workload_name, workspace, user_id)
    result = {"workload_id": workload_id, "workload": "absent"}
    workload_details = fetch_verified_workload(*identity, missing_ok=True)
    if workload_details is None:
        return result
    status, _ = api_client.request("DELETE", f"/workloads/{workload_id}", tolerated=(404,))
    if status != 404:
        return {**result, "workspace": workload_details["workspaceId"], "workload": "deleted"}
    if fetch_verified_workload(*identity, missing_ok=True) is not None:
        raise SafeRequestError(f"SaFE found no workload {workload_id} to delete, and still has it")
    return result


def cleanup(args, environ):
    config = safe_config.read_config(args.config)
    require_env_vars(environ, "GITHUB_REPOSITORY_ID", "GITHUB_RUN_ID", "PROVISION_ATTEMPT", "WORKSPACE")
    repo_id = read_repository_id(environ)
    run_id, attempt = environ["GITHUB_RUN_ID"], environ["PROVISION_ATTEMPT"]
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("GITHUB_RUN_ID or PROVISION_ATTEMPT is not a whole number of at least 1")
    expected_id = safe_config.workload_id(repo_id, run_id, attempt)
    workload_name = safe_config.workload_name(run_id, attempt)
    workspace, given_id = environ["WORKSPACE"], environ.get("WORKLOAD_ID", "")
    api_client = client.SafeClient(config, environ)
    try:
        if workspace not in config["allowed_workspaces"]:
            raise SafeRequestError(f"WORKSPACE {workspace!r} is not one of allowed_workspaces")
        if given_id and given_id != expected_id:
            raise SafeRequestError(f"WORKLOAD_ID {given_id!r} is not this attempt's workload {expected_id}")
        user_id = fetch_current_user_id(api_client)
        removed = delete_verified_workload(api_client, config, expected_id, workload_name, workspace, user_id)
    except SafeRequestError as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps({"name": workload_name, "workloads": [removed]}))
    return 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(
        description="Provision and clean up the Primus-SaFE GPU pod of a run-on-safe run."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command_name in ("provision", "cleanup"):
        command = commands.add_parser(command_name)
        command.add_argument("--config", required=True)
        if command_name == "provision":
            command.add_argument("--stack", required=True)
    args = parser.parse_args(argv)
    try:
        return {"provision": provision, "cleanup": cleanup}[args.command](args, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(redact(f"workload.py: {type(error).__name__}: {error}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
