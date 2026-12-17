import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("safe_ssh", ROOT / "scripts/safe/ssh.py")
ssh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ssh)

NOW = 1_800_000_000
FULL_WAIT = ssh.POD_WAIT_SECONDS - ssh.POD_POLL_INTERVAL_SECONDS


@pytest.mark.parametrize(
    ("deadline_minutes", "last_read"),
    [(None, FULL_WAIT), (10, 570), (0, None), (10_000, FULL_WAIT)],
)
def test_the_wait_stops_when_the_deadline_no_longer_leaves_the_shortest_pod(
    monkeypatch, deadline_minutes, last_read
):
    clock, reads = [0], []
    payload = {"targets": [{}, {}]}
    if deadline_minutes is not None:
        deadline = NOW + (ssh.min_pod_minutes(2) + deadline_minutes) * 60
        payload["deadline"] = ssh.time.strftime("%Y-%m-%dT%H:%M:%SZ", ssh.time.gmtime(deadline))
    monkeypatch.setattr(ssh, "fetch_safe_user_id", lambda api_client: "user-1")
    monkeypatch.setattr(ssh.client, "SafeClient", lambda config, environ: None)
    monkeypatch.setattr(
        ssh.workload, "fetch_verified_workload", lambda *args: reads.append(clock[0]) or {"phase": "Pending"}
    )
    monkeypatch.setattr(ssh.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(ssh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ssh.time, "time", lambda: NOW + clock[0])
    environ = {
        "GITHUB_REPOSITORY_ID": "1",
        "GITHUB_RUN_ID": "77",
        "GITHUB_RUN_ATTEMPT": "2",
        "WORKLOAD_ID": "shepherd-1-77-2",
        "WORKSPACE": "crusoe-hyperloom-dev",
        "SHEPHERD_SAFE_KNOWN_HOSTS": "global.primus-safe.amd.com ssh-rsa AAAA",
        "SHEPHERD_INPUTS_JSON": json.dumps({"payload": json.dumps(payload)}),
    }

    assert ssh.main(["wait", "--config", str(ROOT / "workflows/shared/safe-mcp.md")], environ) == 1
    assert (reads[-1] if reads else None) == last_read
