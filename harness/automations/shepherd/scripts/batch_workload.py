"""The arguments a batch's workload is created with, computed from RESOURCES.md: the foreman's agent chooses only the
workspace and, in another workspace than the default, the node's resources; everything else is the manual's.

    batch_workload.py --config <RESOURCES.md> --batch <issue>-b<n> --specs <specs.json> --stack <stack.json>
        --main-sha <sha> --commit <sha> --repository <owner/name> [--workspace-id <id>] [--resources <JSON>]

Prints `{"workload_create": <the tool's arguments>, "timeout_minutes": <the worker's limit>, "safe_deadline": <epoch>}`.
`stack.json` is main's at `--main-sha`: the batch runs in the image AKLR's GPU CI tests that commit in. A value the manual
refuses ends with exit code 2 and the reason on stderr. The workflow runs this as the `batch_workload` MCP script, on the
runner and outside the agent's sandbox, from a copy of the shepherd's files the agent cannot write.
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import yaml

ENTRY = (
    'd=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 https://github.com/{repository}.git {commit}'
    ' && git -C "$d" checkout -q FETCH_HEAD && exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"'
)


def refuse(reason):
    raise ValueError(reason)


def workload(config, batch, specs, stack, main_sha, commit, repository, workspace_id=None, resources=None):
    manual, limits, runtime = config["workload"], config["limits"], config["runtime"]
    if not isinstance(specs, list) or not specs:
        refuse("specs is not a list of campaigns")
    if len(specs) > limits["campaigns_per_batch"]:
        refuse(f"{len(specs)} campaigns: a batch holds at most {limits['campaigns_per_batch']}")
    hours = [float(spec["loop_hours"]) for spec in specs]
    if not manual.get("model_secret"):
        refuse("workload.model_secret is empty: no batch has model access")
    image = stack.get(manual["image_key"])
    if not isinstance(image, str) or "@sha256:" not in image:
        refuse(f"stack.json's {manual['image_key']} is not an image pinned by digest")
    resources = resources if resources is not None else manual["resources"]
    if not isinstance(resources, dict) or resources.get("replica") != 1:
        refuse("resources: one node, replica 1")
    if int(str(resources.get("gpu", 0))) < len(specs):
        refuse(f"resources: {len(specs)} campaigns need as many gpu, not {resources.get('gpu')}")
    workspace_id = workspace_id or manual["workspace_id"]
    if not isinstance(workspace_id, str) or not workspace_id:
        refuse("workspace_id is empty")
    timeout_minutes = min(int(max(hours) * 60) + manual["overhead_minutes"], limits["batch_hours"] * 60)
    timeout = (timeout_minutes + manual["queue_minutes"]) * 60
    deadline = int(time.time()) + timeout
    entry = ENTRY.format(repository=repository, commit=commit)
    create = {
        "display_name": f"shp-{batch}",
        "kind": manual["kind"],
        "priority": manual["priority"],
        "workspace_id": workspace_id,
        "images": [image],
        "resources": [resources],
        "timeout": timeout,
        "secrets": [{"id": manual["model_secret"], "type": "general"}],
        "entry_points": [base64.b64encode(entry.encode()).decode()],
        "env": {
            "MAIN_SHA": main_sha,
            "SHEPHERD_BATCH": batch,
            "SHEPHERD_SPECS": base64.b64encode(json.dumps(specs).encode()).decode(),
            "SHEPHERD_MODEL_SECRET": manual["model_secret"],
            "TIMEOUT_MINUTES": str(timeout_minutes),
            "SAFE_DEADLINE": str(deadline),
            "HYPERLOOM_SHA": runtime["hyperloom_sha"],
            "CLAUDE_VERSION": str(runtime["claude_version"]),
            "EFFORT": runtime["effort"],
        },
    }
    return {"workload_create": create, "timeout_minutes": timeout_minutes, "safe_deadline": deadline}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("config", "batch", "specs", "stack", "main-sha", "commit", "repository"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workspace-id")
    parser.add_argument("--resources", help="JSON object, one node of another workspace's flavor")
    args = parser.parse_args(argv)
    manual = Path(args.config).read_text()
    if not manual.startswith("---\n") or "\n---\n" not in manual:
        refuse(f"{args.config} has no front matter")
    config = yaml.safe_load(manual.split("\n---\n")[0])
    for value in (args.main_sha, args.commit):
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            refuse(f"{value} is not a commit SHA")
    if (
        not all(part and all(c.isalnum() or c in "-._" for c in part) for part in args.repository.split("/"))
        or args.repository.count("/") != 1
    ):
        refuse(f"{args.repository} is not owner/name")
    if not all(c.isalnum() or c == "-" for c in args.batch):
        refuse(f"{args.batch} is not a batch name")
    out = workload(
        config,
        args.batch,
        json.loads(Path(args.specs).read_text()),
        json.loads(Path(args.stack).read_text()),
        args.main_sha,
        args.commit,
        args.repository,
        args.workspace_id,
        json.loads(args.resources) if args.resources else None,
    )
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"batch_workload.py: {exc}", file=sys.stderr)
        sys.exit(2)
