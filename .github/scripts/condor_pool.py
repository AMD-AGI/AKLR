# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One pass that keeps the HTCondor pool's SaFE GPU machines at the wanted count.

Each machine is a Deployment of one 8-GPU node in a stack.json image, running condor_worker.sh, which
joins the pool's collector and leaves it before the lease ends. A pass never extends, deletes or
changes a workload: it creates at most one missing machine, and holds while another GPU request
waits, while the workspace would have less than one node free after it, or while a quota would not
take it. Run from the repository root:

    python3 .github/scripts/condor_pool.py [--apply]
"""

import argparse
import base64
import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import HTTPSHandler, build_opener

from safe_gpu_job import Deployment

STACK = Path("stack.json")
WORKER = Path(__file__).with_name("condor_worker.sh")
WORKSPACE = Deployment.WORKSPACE
GPUS = int(Deployment.RESOURCES["gpu"])
# A machine no node takes in this long is stopped, and a later pass asks again.
PENDING_TIMEOUT = 1800
# Two passes in one window name a slot's new machine alike, so SaFE turns the second away. Shorter
# than PENDING_TIMEOUT: a machine that ends never leaves its name to the next one.
GENERATION_SECONDS = 600
# How far SaFE's clock may run behind this one: the lease end a worker reads is never late.
CLOCK_MARGIN = 300
ENDED = {"Succeeded", "Failed", "Stopped"}
WAITING = {"", "Pending", "NotReady"}
PAGE = 500
IMAGE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")


class SaFE(Deployment):
    URL = Deployment.URL.removesuffix("/workloads")

    def __init__(self):
        fetch = ["curl", "-fsSL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https"]
        certs = subprocess.check_output([*fetch, *self.CA_URLS], text=True)
        self.http = build_opener(HTTPSHandler(context=ssl.create_default_context(cadata=certs)))

    def workloads(self, **query):
        """Every workload of the workspace that matches the query, or exit when SaFE has more."""
        found = self.api("GET", "/workloads?" + urlencode(dict(query, workspaceId=WORKSPACE, limit=PAGE)))
        if found["totalCount"] > len(found["items"]):
            sys.exit(f"SaFE lists {found['totalCount']} workloads for {query}, more than one page of {PAGE}")
        return found["items"]


def setting(name, pattern, default=None):
    value = os.environ.get(name) or default
    if not value or not re.fullmatch(pattern, value):
        sys.exit(f"{name} must match {pattern}")
    return value


def settings():
    setting("USER_APIKEY", r".+")
    pool = setting("AKLR_CONDOR_POOL", r"[a-z0-9]([a-z0-9-]{0,22}[a-z0-9])?")
    collector = setting("AKLR_CONDOR_COLLECTOR", r"[A-Za-z0-9.-]+:[1-9][0-9]{0,4}")
    secret = setting("AKLR_CONDOR_SECRET_ID", r"[a-z0-9]([a-z0-9.-]{0,61}[a-z0-9])?")
    hours = int(setting("AKLR_CONDOR_HOURS", r"[1-9][0-9]{0,3}", "72"))
    stack = json.loads(STACK.read_text())
    capacity = json.loads(setting("AKLR_CONDOR_CAPACITY", r"\{.*\}"))
    machines = {}
    for key, count in capacity.items():
        if not IMAGE.fullmatch(str(stack.get(key))) or type(count) is not int or count < 0:
            sys.exit(f"AKLR_CONDOR_CAPACITY: {key} must name a stack.json image, and its count be 0 or more")
        # Aliases, e.g. aiter_image in sglang_image's image, add up.
        machines[stack[key]] = machines.get(stack[key], 0) + count
    worker = base64.b64encode(WORKER.read_bytes()).decode()
    command = f'f=$(mktemp) && echo {worker} | base64 -d > "$f" && exec bash "$f"'
    specs = {
        image: dict(
            workspaceId=WORKSPACE,
            groupVersionKind={"kind": "Deployment", "version": "v1"},
            resources=[Deployment.RESOURCES],
            images=[image],
            useWorkspaceStorage=False,
            entryPoints=[base64.b64encode(command.encode()).decode()],
            priority=0,
            timeout=hours * 3600,
            pendingTimeout=PENDING_TIMEOUT,
            secrets=[{"id": secret, "type": "general"}],
            env=dict(
                AKLR_CONDOR_POOL=pool,
                AKLR_CONDOR_COLLECTOR=collector,
                AKLR_CONDOR_IMAGE=image,
                AKLR_CONDOR_SECRET_ID=secret,
            ),
        )
        for image in machines
    }
    return pool, machines, specs


def gpus(workload):
    """The GPUs a workload asks for; CPU work names none."""
    return sum(
        int(resource.get("gpu") or 0) * int(resource.get("replica") or 1)
        for resource in workload["resources"]
    )


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply", action="store_true", help="create the next missing machine; default: print it"
    )
    apply = parser.parse_args(argv).apply
    pool, machines, specs = settings()
    # A workload's name: its pool, the version of its spec, its slot and the window it was made in.
    name = re.compile(rf"aklr-condor-{re.escape(pool)}-([0-9a-f]{{8}})-([0-9]+)-([0-9]+)")
    versions = {
        image: hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
        for image, spec in specs.items()
    }
    safe = SaFE()
    policy = safe.api("GET", f"/workspaces/{WORKSPACE}/effective-policy?workloadKind=Deployment")
    user = policy["user"]
    live = {w["workloadId"]: w for w in safe.workloads(phase="Pending,Running,Updating,NotReady")}
    # The pool's recent workloads too, whatever their phase: SaFE may not have given a new one any.
    since = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() - 2 * PENDING_TIMEOUT))
    for workload in safe.workloads(workloadId=f"aklr-condor-{pool}-", since=since):
        if workload["phase"] not in ENDED:
            live[workload["workloadId"]] = workload
    ours = {workload_id: w for workload_id, w in live.items() if name.fullmatch(workload_id)}
    for workload_id, workload in ours.items():
        if workload["userId"] != user:
            sys.exit(f"{workload_id} of pool {pool} belongs to another user")
    slots = [name.fullmatch(workload_id).group(1, 2) for workload_id in ours]
    older = sum(version not in versions.values() for version, _ in slots)
    print(f"Pool {pool}: {len(ours)} of {sum(machines.values())} machines live, {older} of an older version")

    generation = int(time.time()) // GENERATION_SECONDS
    missing = []
    for image, count in machines.items():
        taken = [int(slot) for version, slot in slots if version == versions[image]]
        free = [slot for slot in range(count) if slot not in taken]
        for slot in free[: max(0, count - len(taken))]:
            missing.append((image, f"aklr-condor-{pool}-{versions[image]}-{slot}-{generation}"))
    # Machines of an older version keep their GPUs until they expire.
    if len(ours) >= sum(machines.values()) or not missing:
        print("Nothing to create")
        return 0
    # One machine a pass, on what this pass has just read: the next pass sees it.
    image, workload_id = missing[0]

    # SaFE decides; these checks only keep this pass from taking what another request could use.
    timeout = specs[image]["timeout"]
    waiting = [w for w in live.values() if w["phase"] in WAITING and gpus(w)]
    ours_waiting = sum(w["workloadId"] in ours for w in waiting)
    available = int(safe.api("GET", f"/workspaces/{WORKSPACE}")["availQuota"]["amd.com/gpu"])
    mine = sum(gpus(w) for w in live.values() if w["userId"] == user)
    holds = []
    if ours_waiting:
        holds.append("a machine of this pool still waits for a node")
    if len(waiting) > ours_waiting:
        holds.append(f"{len(waiting) - ours_waiting} other GPU requests wait")
    if available < 2 * GPUS:
        holds.append(f"the workspace has {available} GPUs free, fewer than this machine and one more node")
    ceiling = policy.get("maxResources", {}).get("gpu")
    if ceiling and mine + GPUS > int(ceiling):
        holds.append(f"the user's ceiling is {ceiling} GPUs and {mine} are taken")
    for team in policy.get("teamTotals") or []:
        if not team.get("gpu"):
            continue
        # Without the members, every user's GPUs count against the total.
        found = safe.api("GET", f"/teams/{quote(team['team'], safe='')}/members", allow=(403, 404))
        if found is None:
            used = sum(gpus(w) for w in live.values())
        else:
            members = {user} | {member["userId"] for member in found["items"]}
            used = sum(gpus(w) for w in live.values() if w["userId"] in members)
        if used + GPUS > int(team["gpu"]):
            holds.append(f"a team total is {team['gpu']} GPUs and {used} are taken")
    runtime = policy.get("maxRuntime", {}).get("seconds") or 0
    if runtime and runtime < timeout:
        holds.append(f"the runtime ceiling is {runtime} s, less than the lease's {timeout} s")
    if holds:
        print("::notice::Holding, no machine created: " + "; ".join(holds))
        return 0
    if not apply:
        print(f"Would create {workload_id} in {image}")
        return 0

    # Before the request: the lease starts no earlier than SaFE creates the workload.
    lease_end = int(time.time()) - CLOCK_MARGIN + timeout
    spec = specs[image]
    payload = dict(
        spec,
        workloadId=workload_id,
        displayName=workload_id,
        env=dict(spec["env"], AKLR_CONDOR_LEASE_END=str(lease_end)),
    )
    # 409: a pass that ran alongside created it.
    created = safe.api("POST", "/workloads", payload, allow=(409,)) is not None
    # SaFE answers 404 for the first moments after it accepts a workload.
    state = None
    for _ in range(30):
        state = safe.api("GET", f"/workloads/{workload_id}", allow=(404,))
        if state:
            break
        time.sleep(2)
    if not state or state["userId"] != user:
        sys.exit(f"SaFE does not show {workload_id} as this user's workload")
    if created:
        print(f"Created {workload_id} in {image}, leased until {lease_end}")
    else:
        print(f"{workload_id} was created by another pass")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
