"""Primus-SaFE's workloads over its REST API, the way AKLR's GPU CI reaches them (.github/scripts/safe_gpu_job.py).

Only `shepherd.py batch` and `shepherd.py release` use it, in the one job that holds the SaFE key: no agent
reaches SaFE. A workload's ID is its batch's name, `shp-<issue>-b<n>-<run>-<attempt>`: `create` refuses a name
SaFE has, so a batch is never two workloads. SaFE answers 200 to an ID it has had, a deleted workload's too,
and creates nothing: `create` fails then, and the caller's names never repeat. SaFE also accepts a workload
that mounts a secret its workspace has not, and never starts its pod: `create` refuses it. `state` is None
once SaFE has none. `log` is the end of the first pod's log. `delete` returns only once SaFE has none. The
key is never part of an error.
"""

import json
import os
import ssl
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPSHandler, Request, build_opener


class Safe:
    def __init__(self, url, ca_urls=(), key=None):
        self.url = url.rstrip("/") + "/api/v1"
        # From the job's environment, never from a file: nothing an agent's sandbox mounts holds it.
        self.key = (os.environ.get("SHEPHERD_SAFE_API_KEY", "") if key is None else key).strip()
        if not self.key:
            raise ValueError("SHEPHERD_SAFE_API_KEY is not set")
        context = ssl.create_default_context()
        # SaFE's certificate is signed by AMD's own CA.
        for ca_url in ca_urls or ():
            if not ca_url.startswith("https://"):
                raise ValueError("ca_urls are https URLs")
            with build_opener().open(ca_url, timeout=60) as response:
                context.load_verify_locations(cadata=response.read().decode())
        self.http = build_opener(HTTPSHandler(context=context))

    def api(self, method, path, payload=None):
        """The answer, or None when SaFE itself says it has no such workload or secret."""
        request = Request(self.url + path, method=method, data=payload and json.dumps(payload).encode())
        request.add_header("Content-Type", "application/json")
        # Unredirected: a redirect never receives the key.
        request.add_unredirected_header("Authorization", "Bearer " + self.key)
        for retry in range(6):
            try:
                with self.http.open(request, timeout=60) as response:
                    return json.loads(response.read() or "{}")
            except HTTPError as error:
                reason = error.read().decode(errors="replace")[:500]
                # A 404 without SaFE's errorCode is a gateway's: the workload may still be there.
                gateway = error.code == 404 and "errorCode" not in reason
                if error.code == 404 and not gateway:
                    return None
                if retry == 5 or not (gateway or error.code in {408, 429} or error.code >= 500):
                    raise RuntimeError(f"SaFE answered {error.code} to {method} {path}: {reason}") from None
            except (OSError, HTTPException):
                if retry == 5:
                    raise
            time.sleep(2**retry)

    def state(self, name):
        return self.api("GET", "/workloads/" + name)

    def create(self, payload):
        name = payload["workloadId"]
        if self.state(name) is not None:
            raise ValueError(f"workload {name} exists")
        for secret in payload.get("secrets") or []:
            found = self.api("GET", "/secrets/" + quote(secret["id"], safe=""))
            if found is None:
                raise ValueError(f"SaFE has no secret {secret['id']}")
            # Bound to no workspace, a secret is the cluster's.
            bound = found.get("workspaceIds") or []
            if bound and payload["workspaceId"] not in bound:
                raise ValueError(
                    f"the secret {secret['id']} is not bound to the workspace {payload['workspaceId']}"
                )
        self.api("POST", "/workloads", payload)
        # SaFE answers 404 for the first moments after it accepts a workload, and for good when it has had the ID.
        for _ in range(30):
            if self.state(name) is not None:
                return
            time.sleep(2)
        raise RuntimeError(f"SaFE accepted {name} and does not show it")

    def log(self, name, state, lines):
        pods = state.get("pods") or []
        if not pods:
            return []
        path = f"/workloads/{name}/pods/{quote(pods[0]['podId'], safe='')}/logs?tailLines={int(lines)}"
        try:
            return (self.api("GET", path) or {}).get("logs") or []
        except RuntimeError:  # HTTP 500 until the container has started
            return []

    def delete(self, name):
        # SaFE answers a DELETE the same with or without the workload: only a later GET observes it gone.
        for wait in (0, 2, 5, 10, 20):
            time.sleep(wait)
            if self.state(name) is None:
                return
            self.api("DELETE", "/workloads/" + name)
        state = self.state(name)
        if state is not None:
            raise RuntimeError(f"{name} is still {state.get('phase')} after its delete")
