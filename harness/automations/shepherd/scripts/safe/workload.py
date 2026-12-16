import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github import run_on_safe
from github.run_on_safe import RUN_ATTEMPT_PATTERN, RUN_ID_PATTERN, WORKFLOW

from safe import client
from safe import config as safe_config
from safe.client import SafeRequestError, redact

WORKLOAD_NAME_PATTERN = re.compile(r"shepherd-[1-9][0-9]{0,19}-[1-9][0-9]{0,9}")
TERMINAL_WORKLOAD_PHASES = ("Succeeded", "Failed", "Stopped", "Evicted")
WORKLOAD_PAGE_SIZE = 1000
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


def build_provision_plan(given_inputs, config):
    workspace = given_inputs.get("workspace")
    if not isinstance(workspace, str) or workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workspace {workspace!r} is not one of allowed_workspaces")
    return {"workspace": workspace, "sizes": safe_config.resolve_resource_sizes(given_inputs, config)}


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


def wait_until_listed(api_client, config, workload_id, workload_name):
    deadline = time.monotonic() + LISTING_SECONDS
    while True:
        workloads = list_shepherd_workloads(api_client, config)
        if any(
            workload.get("workloadId") == workload_id and workload["displayName"] == workload_name
            for workload in workloads
        ):
            return
        if time.monotonic() >= deadline:
            raise SafeRequestError(
                f"SaFE did not list workload {workload_id} within {LISTING_SECONDS} seconds"
            )
        time.sleep(LISTING_INTERVAL_SECONDS)


def submit_workload(api_client, image, plan, run):
    workload_name, sizes = safe_config.workload_name(*run), plan["sizes"]
    entry = IDLE_ENTRYPOINT.format(seconds=sizes["timeout_minutes"] * 60)
    body = {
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
                "gpu": str(safe_config.POD_GPUS),
                "cpu": str(sizes["cpu"]),
                "memory": f"{sizes['memory_gi']}Gi",
                "sharedMemory": f"{sizes['shared_memory_gi']}Gi",
                "ephemeralStorage": f"{sizes['ephemeral_storage_gi']}Gi",
            }
        ],
        "timeout": sizes["timeout_minutes"] * 60,
        "pendingTimeout": PENDING_TIMEOUT_SECONDS,
    }
    _, workload = api_client.request("POST", "/workloads", body)
    workload_id = workload.get("workloadId") if isinstance(workload, dict) else None
    if not isinstance(workload_id, str) or not safe_config.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"SaFE named no workload id for {workload_name}")
    return workload_id


def write_outputs(output, workload_id, attempt):
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"workload_id={workload_id}\nattempt={attempt}\n")
    except OSError as error:
        raise SafeRequestError(f"could not write the outputs: {error.strerror}") from None


def provision(args, environ):
    config, image = safe_config.read_config(args.config), read_aiter_image(args.stack)
    legacy = environ.get("SHEPHERD_INPUTS") and not environ.get("SHEPHERD_INPUTS_JSON")
    inputs_var = "SHEPHERD_INPUTS" if legacy else "SHEPHERD_INPUTS_JSON"
    require_env_vars(environ, inputs_var, "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT")
    run = (environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if not RUN_ID_PATTERN.fullmatch(run[0]) or not RUN_ATTEMPT_PATTERN.fullmatch(run[1]):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    given_inputs = json.loads(environ[inputs_var])
    if not isinstance(given_inputs, dict):
        raise ValueError(f"{inputs_var} is not a JSON object")
    api_client = client.SafeClient(config, environ)
    try:
        plan = build_provision_plan(given_inputs, config)
        running = len(list_active_workloads(api_client, config))
        if running >= config["max_concurrent"]:
            raise SafeRequestError(f"{running} pods run, and max_concurrent is {config['max_concurrent']}")
        workload_name = safe_config.workload_name(*run)
        workload_id = submit_workload(api_client, image, plan, run)
        try:
            wait_until_listed(api_client, config, workload_id, workload_name)
            write_outputs(environ["GITHUB_OUTPUT"], workload_id, run[1])
        except SafeRequestError as error:
            try:
                delete_verified_workload(api_client, config, workload_id, workload_name)
            except SafeRequestError as rollback_error:
                raise SafeRequestError(
                    f"{error}; could not remove workload {workload_id}: {rollback_error}"
                ) from None
            raise SafeRequestError(f"{error}; removed workload {workload_id}") from None
        provision_result = {
            "workload_id": workload_id,
            "workload_name": workload_name,
            "attempt": int(run[1]),
            "workspace": plan["workspace"],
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


def fetch_verified_workload(api_client, config, workload_id, expected, missing_ok=False):
    if not isinstance(workload_id, str) or not safe_config.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"{workload_id!r} is not a workload's id")
    status, workload = api_client.request(
        "GET", f"/workloads/{workload_id}", tolerated=(404,) if missing_ok else ()
    )
    if status == 404:
        return None
    workload = workload if isinstance(workload, dict) else {}
    workload_name, workspace = workload.get("displayName"), workload.get("workspaceId")
    if workload_name != expected:
        raise SafeRequestError(f"workload {workload_id} is {workload_name!r}, not {expected}")
    if workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workload {workload_id} is in {workspace!r}, not one of allowed_workspaces")
    return workload


def delete_verified_workload(api_client, config, workload_id, workload_name):
    result = {"workload_id": workload_id, "workload": "absent"}
    workload = fetch_verified_workload(api_client, config, workload_id, workload_name, missing_ok=True)
    if workload is None:
        return result
    status, _ = api_client.request("DELETE", f"/workloads/{workload_id}", tolerated=(404,))
    if status != 404:
        return {**result, "workspace": workload["workspaceId"], "workload": "deleted"}
    if fetch_verified_workload(api_client, config, workload_id, workload_name, missing_ok=True) is not None:
        raise SafeRequestError(f"SaFE found no workload {workload_id} to delete, and still has it")
    return result


def cleanup(args, environ):
    config = safe_config.read_config(args.config)
    require_env_vars(environ, "GITHUB_RUN_ID", "PROVISION_ATTEMPT")
    workload_id, run_id, attempt = (
        environ.get("WORKLOAD_ID", ""),
        environ["GITHUB_RUN_ID"],
        environ["PROVISION_ATTEMPT"],
    )
    if workload_id and not safe_config.WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("GITHUB_RUN_ID or PROVISION_ATTEMPT is not a whole number of at least 1")
    api_client = client.SafeClient(config, environ)
    workload_name = safe_config.workload_name(run_id, attempt)
    try:
        workload_ids = (
            [workload_id]
            if workload_id
            else [
                workload.get("workloadId")
                for workload in list_shepherd_workloads(api_client, config)
                if workload["displayName"] == workload_name
            ]
        )
        removed = [
            delete_verified_workload(api_client, config, found_id, workload_name) for found_id in workload_ids
        ]
    except SafeRequestError as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps({"name": workload_name, "workloads": removed}))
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
