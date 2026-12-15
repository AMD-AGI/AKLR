import base64
import importlib.util
import json
import os
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from github_job_fixtures import running_execute, waiting_execute

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SCRIPT = SHEPHERD / "scripts/safe/workload.py"
SAFE_CONFIG = SHEPHERD / "scripts/safe/config.py"
CONFIG = SHEPHERD / "workflows/shared/safe-mcp.md"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
TOKEN, KEY, USER_KEY = "ghs_github-token-value", "safe-api-key-value", "injected-user-api-key-value"
GITHUB = "https://api.github.example"
SERVER = "https://github.example"
SAFE = "https://global.primus-safe.amd.com/api/v1"
WORKSPACES = ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"]
RUN_ID = "123456789"
WORKFLOW = ".github/workflows/run-on-safe.yml"
POD = f"shepherd-{RUN_ID}-2"
# How SaFE itself says it has no such workload; a 404 without an errorCode is a gateway's, not SaFE's.
MISSING = {"errorCode": "Primus.01001", "errorMessage": "Workload w-1 not found."}
FRONTMATTER = """---
mcp-servers:
  primus-safe:
    type: http
    url: https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp
    headers:
      Authorization: "Bearer ${{ secrets.SHEPHERD_SAFE_API_KEY }}"
    allowed:
      - workspace_list
---
"""
RESOURCES = {
    "max_concurrent": 32,
    "allowed_workspaces": WORKSPACES,
    "defaults": {
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    },
    "limits": {
        "cpu": {"min": 4, "max": 32},
        "memory_gi": {"min": 32, "max": 256},
        "shared_memory_gi": {"min": 8, "max": 64},
        "ephemeral_storage_gi": {"min": 20, "max": 128},
        "timeout_minutes": {"min": 30, "max": 360},
    },
}


def make_page(frontmatter=FRONTMATTER, resources=None, before=""):
    resources = RESOURCES if resources is None else resources
    block = json.dumps(resources, indent=2)
    return f"{frontmatter}\nPrimus-SaFE.\n{before}\n## Resource configuration\n\n```json\n{block}\n```\n"


def make_safe_config(tmp_path, frontmatter=FRONTMATTER, **more):
    path = tmp_path / "safe-mcp.md"
    path.write_text(make_page(frontmatter, {**RESOURCES, **more}))
    return path


@pytest.fixture
def safe_config():
    spec = importlib.util.spec_from_file_location("safe_config_under_test", SAFE_CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def safe_workload():
    spec = importlib.util.spec_from_file_location("safe_workload", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeWorkflowApi:
    """GitHub's and Primus-SaFE's APIs, as far as workload.py calls them."""

    def __init__(self):
        self.calls = []
        self.listed = {workspace: [] for workspace in WORKSPACES}
        self.workload = {
            "displayName": POD,
            "workspaceId": WORKSPACES[0],
            "phase": "Running",
        }
        self.run = {
            "id": int(RUN_ID),
            "path": WORKFLOW,
            "run_attempt": 2,
            "status": "in_progress",
            "event": "workflow_dispatch",
            "head_branch": "main",
            "head_repository": {"full_name": "r/r"},
            "display_title": "campaign #5 gemm x1",
        }
        self.jobs = [
            {
                "name": "provision",
                "status": "completed",
                "conclusion": "success",
                "runner_name": "r",
                "run_attempt": 2,
            },
            {
                "name": "execute",
                "status": "queued",
                "conclusion": None,
                "runner_name": None,
                "run_attempt": 2,
            },
        ]
        self.answers = {}
        self.workloads_created = 0
        self.comments = []

    def __call__(self, method, url, headers, body, opener=None):
        parts = urlsplit(url)
        sent = json.loads(body) if body else None
        self.calls.append(
            {"method": method, "url": url, "path": parts.path, "headers": headers, "body": sent}
        )
        for (verb, end), answer in self.answers.items():
            if verb == method and parts.path.endswith(end):
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, Exception):
                    raise answer
                status, response_body = answer
                return status, response_body if isinstance(response_body, bytes) else json.dumps(
                    response_body
                ).encode()
        return self.answer(method, parts.path, parse_qs(parts.query))

    def answer(self, method, path, query):
        if method == "GET" and path.endswith("/issues/5/comments"):
            page, per_page = int(query["page"][0]), int(query["per_page"][0])
            return 200, json.dumps(self.comments[(page - 1) * per_page : page * per_page]).encode()
        if method == "PATCH" and "/issues/comments/" in path:
            (comment,) = [each for each in self.comments if str(each["id"]) == path.rsplit("/", 1)[-1]]
            comment["body"] = self.calls[-1]["body"]["body"]
            return 200, json.dumps(comment).encode()
        if method == "GET" and path == "/api/v1/workloads":
            items = self.listed[query["workspaceId"][0]]
            offset, limit = int(query["offset"][0]), int(query["limit"][0])
            page = items[offset : offset + limit]
            return 200, json.dumps({"totalCount": len(items), "items": page}).encode()
        if method == "POST" and path == "/api/v1/workloads":
            self.workloads_created += 1
            return 200, json.dumps({"workloadId": f"w-{self.workloads_created}"}).encode()
        if method == "DELETE":
            return 204, b""
        if method == "GET" and path.startswith("/api/v1/workloads/"):
            return 200, json.dumps(self.workload).encode()
        if method == "GET" and path.endswith("/jobs"):
            return 200, json.dumps({"total_count": len(self.jobs), "jobs": self.jobs}).encode()
        if method == "GET" and "/actions/runs/" in path:
            return 200, json.dumps(self.run).encode()
        raise AssertionError(f"unexpected {method} {path}")

    def sent(self, method, end=""):
        return [call for call in self.calls if call["method"] == method and call["path"].endswith(end)]

    def steps(self):
        return [f"{call['method']} {call['path'].split('/r/r', 1)[-1]}" for call in self.calls]


@pytest.fixture
def fake(safe_workload, monkeypatch):
    fake = FakeWorkflowApi()
    monkeypatch.setattr(safe_workload, "send_http_request", fake)
    return fake


@pytest.fixture
def stack(tmp_path):
    path = tmp_path / "stack.json"
    path.write_text(json.dumps({"aiter_image": IMAGE}))
    return path


def make_runner_environment(**more):
    return {
        "GITHUB_API_URL": GITHUB,
        "GITHUB_SERVER_URL": SERVER,
        "GITHUB_REPOSITORY": "r/r",
        "GITHUB_RUN_ID": RUN_ID,
        "GITHUB_RUN_ATTEMPT": "2",
        "GH_TOKEN": TOKEN,
        "SAFE_API_KEY": KEY,
        **more,
    }


def inputs(**more):
    """run-on-safe.yml's inputs as toJSON(inputs) gives them: what workload.py does not read included."""
    targets = [{"schema": "aklr/x/impls/flydsl/abc.json", "points": None, "mode": "new"}]
    return {
        "task": "optimize-and-deliver-kernels",
        "issue": "5",
        "workspace": WORKSPACES[0],
        "payload": json.dumps({"model": "claude-opus-5-5", "targets": targets}),
        **more,
    }


def provision(safe_workload, capsys, tmp_path, stack, given=None, config=None, **env):
    config = config or make_safe_config(tmp_path)
    output = tmp_path / "github_output"
    output.write_text("")
    environ = make_runner_environment(**{"GITHUB_OUTPUT": str(output), **env})
    if "SHEPHERD_INPUTS" not in environ:
        environ.setdefault("SHEPHERD_INPUTS_JSON", json.dumps(inputs() if given is None else given))
    argv = ["provision", "--config", str(config), "--stack", str(stack)]
    exit_code = safe_workload.main(argv, environ)
    printed = capsys.readouterr()
    for secret in (TOKEN, KEY, USER_KEY):
        assert secret not in printed.out + printed.err + output.read_text()
    response_json = json.loads(printed.out) if printed.out.strip() else None
    return exit_code, response_json, printed.err, output.read_text()


def run_entry_point(tmp_path, entry):
    """Run the pod's entry point under sh with a sleep that records what it was given and returns at once."""
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    (tools / "sleep").write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/slept\n')
    (tools / "sleep").chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    finished = subprocess.run(["sh", "-c", entry], env=env, capture_output=True, text=True, timeout=10)
    slept = tmp_path / "slept"
    return finished, slept.read_text() if slept.exists() else None


def test_provision_starts_idle_pod_with_safe_only(safe_workload, fake, capsys, tmp_path, stack):
    exit_code, response_json, err, output = provision(safe_workload, capsys, tmp_path, stack)
    assert exit_code == 0, err
    assert fake.steps() == ["GET /api/v1/workloads", "GET /api/v1/workloads", "POST /api/v1/workloads"]
    (started,) = fake.sent("POST", "/api/v1/workloads")
    pod = started["body"]
    (entry,) = pod.pop("entryPoints")
    assert pod == {
        "displayName": POD,
        "description": f"run {RUN_ID} attempt 2 of run-on-safe.yml",
        "workspaceId": WORKSPACES[0],
        "groupVersionKind": {"kind": "PyTorchJob", "version": "v1"},
        "images": [IMAGE],
        "useWorkspaceStorage": False,
        "resources": [
            {
                "replica": 1,
                "gpu": "1",
                "cpu": "12",
                "memory": "64Gi",
                "sharedMemory": "16Gi",
                "ephemeralStorage": "36Gi",
            }
        ],
        "timeout": 360 * 60,
    }
    for call in fake.calls:
        assert call["url"].startswith(SAFE) and call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert output == "workload_id=w-1\nattempt=2\n"
    assert response_json == {
        "workload_id": "w-1",
        "workload_name": POD,
        "attempt": 2,
        "workspace": WORKSPACES[0],
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    }
    # The pod only idles, for no longer than its SaFE timeout: execute runs the campaign in it over SSH.
    finished, slept = run_entry_point(tmp_path, base64.b64decode(entry).decode())
    assert finished.returncode == 0, finished.stderr
    assert slept == f"{360 * 60}\n"


def test_provision_needs_no_github_token(safe_workload, fake, capsys, tmp_path, stack):
    exit_code, response_json, err, _ = provision(safe_workload, capsys, tmp_path, stack, GH_TOKEN="")
    assert exit_code == 0 and response_json["workload_id"] == "w-1", err
    assert all(call["url"].startswith(SAFE) for call in fake.calls)


@pytest.mark.parametrize(
    ("keys", "sent"),
    [({"USER_APIKEY": USER_KEY}, USER_KEY), ({"USER_APIKEY": ""}, KEY)],
    ids=["injected-key-first", "secret-fallback"],
)
def test_provision_prefers_injected_safe_key(safe_workload, fake, capsys, tmp_path, stack, keys, sent):
    exit_code, _, err, _ = provision(safe_workload, capsys, tmp_path, stack, **keys)
    assert exit_code == 0, err
    assert {call["headers"]["Authorization"] for call in fake.calls} == {f"Bearer {sent}"}


def test_provision_without_safe_key_starts_nothing(safe_workload, fake, capsys, tmp_path, stack):
    exit_code, response_json, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, SAFE_API_KEY="", USER_APIKEY=""
    )
    assert exit_code == 2 and response_json is None and "needs USER_APIKEY or SAFE_API_KEY" in err
    assert fake.calls == []


def test_cancel_command_is_removed(safe_workload, capsys, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        safe_workload.main(["cancel", "--config", str(make_safe_config(tmp_path))], make_runner_environment())
    assert "invalid choice: 'cancel'" in capsys.readouterr().err


CALLER_MARKER = "<!-- gh-aw-workflow-call-id: r/r/shepherd -->"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n256_k6144/3c141b55f849fbfe.json"
SIBLING = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n512_k7168/0123456789abcdef.json"
RUN_URL = f"{SERVER}/r/r/actions/runs/{RUN_ID}"
POD_URL = "https://global.primus-safe.amd.com/training/detail?id=w-1"
LINKS = f"[{RUN_ID}]({RUN_URL}) · [pod]({POD_URL})"
TRACK_BLOCK = f"<!-- aklr-shepherd-track: {RUN_ID}-2 -->\nTrack: {LINKS}"
OTHER_LINKS = (
    f"[987654321]({SERVER}/r/r/actions/runs/987654321) · "
    "[pod](https://global.primus-safe.amd.com/training/detail?id=w-9)"
)
METADATA = (
    f'{CALLER_MARKER}\n\n<!-- gh-aw-execution: {{"version":1,"run_id":"49232157658","run_attempt":"1"}} -->'
)


def make_row(target=f"`{SCHEMA}` (m=6)", status="planned", track="—"):
    return f"| {target} | 1.10x over aiter | 1 campaign, 1.5 h | {status} | {track} |"


def make_body(*rows, after=""):
    rows = rows or (make_row(),)
    table = "\n".join(
        ["| Target | Gate | Budget | Status | Track |", "| --- | --- | --- | --- | --- |", *rows]
    )
    return f"`optimize-and-deliver-kernels` started 1 campaign on 1 GPU.\n\n{table}\n\n{METADATA}{after}"


def make_comment(comment_id, body=None, login="aklr-shepherd[bot]", kind="Bot"):
    return {
        "id": comment_id,
        "body": make_body() if body is None else body,
        "user": {"login": login, "type": kind},
    }


def make_payload(*schemas, slug="gemm"):
    return json.dumps({"slug": slug, "targets": [{"schema": schema} for schema in schemas or (SCHEMA,)]})


def publish_track(safe_workload, capsys, tmp_path, **env):
    track = {
        "ISSUE": "5",
        "WORKLOAD_ID": "w-1",
        "PROVISION_ATTEMPT": "2",
        "APP_SLUG": "aklr-shepherd",
        "CAMPAIGN_PAYLOAD": make_payload(),
    }
    environ = make_runner_environment(**{**track, **env})
    exit_code = safe_workload.main(["publish-track", "--config", str(make_safe_config(tmp_path))], environ)
    printed = capsys.readouterr()
    assert TOKEN not in printed.out + printed.err
    return exit_code, json.loads(printed.out) if printed.out.strip() else None, printed.err


def test_track_links_fill_target_cell(safe_workload, fake, capsys, tmp_path):
    fake.comments = [
        make_comment(1),
        make_comment(2, login="someone", kind="User"),
        make_comment(3, body=f"{CALLER_MARKER}\n<!-- gh-aw-comment-type: reaction -->"),
        make_comment(4, body="<!-- gh-aw-workflow-call-id: r/r/diagnose-stops -->"),
        make_comment(5),
        make_comment(6, login="github-actions[bot]"),
        make_comment(7, body="<!-- gh-aw-workflow-call-id: r/r/shepherd-other -->"),
    ]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert response_json == {"issue": 5, "comment_id": 5, "track": "added", "execute": "queued"}
    (edited,) = fake.sent("PATCH")
    assert edited["url"] == f"{GITHUB}/repos/r/r/issues/comments/5"
    assert edited["body"] == {"body": make_body(make_row(status="queued", track=LINKS))}
    assert edited["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert not fake.sent("GET", "/api/v1") and not fake.sent("POST")


def test_legacy_track_line_moves_into_cell(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(1, body=make_body(after=f"\n\n{TRACK_BLOCK}"))]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0 and response_json["track"] == "added", err
    assert fake.comments[0]["body"] == make_body(make_row(status="queued", track=LINKS))


def test_other_attempt_track_line_is_kept(safe_workload, fake, capsys, tmp_path):
    other = TRACK_BLOCK.replace(f"{RUN_ID}-2", f"{RUN_ID}-1")
    fake.comments = [make_comment(1, body=make_body(after=f"\n\n{other}"))]
    exit_code, _, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert fake.comments[0]["body"] == make_body(make_row(status="queued", track=LINKS), after=f"\n\n{other}")


@pytest.mark.parametrize(
    ("payload", "rows", "expected"),
    [
        (
            make_payload(SCHEMA),
            [make_row(), make_row(f"`{SIBLING}`")],
            [make_row(status="queued", track=LINKS), make_row(f"`{SIBLING}`")],
        ),
        (
            make_payload(SCHEMA, SIBLING),
            [make_row(), make_row(f"`{SIBLING}`", status="reworking", track=OTHER_LINKS)],
            [
                make_row(status="queued", track=LINKS),
                make_row(f"`{SIBLING}`", status="reworking", track=LINKS),
            ],
        ),
        (
            make_payload(SCHEMA),
            [
                make_row("`gemm_n256_k6144/3c141b55f849fbfe.json` (m=6)"),
                make_row("`gemm_n512_k7168/0123456789abcdef.json`"),
            ],
            [
                make_row("`gemm_n256_k6144/3c141b55f849fbfe.json` (m=6)", status="queued", track=LINKS),
                make_row("`gemm_n512_k7168/0123456789abcdef.json`"),
            ],
        ),
        (
            make_payload(SCHEMA),
            [make_row(status="planned", track=OTHER_LINKS)],
            [make_row(status="queued", track=LINKS)],
        ),
        (
            make_payload(SCHEMA),
            [make_row(status="running", track=LINKS.replace("id=w-1", "id=w-0"))],
            [make_row(status="running", track=LINKS)],
        ),
        (
            make_payload(SCHEMA, SCHEMA),
            [make_row(f"`{SCHEMA}` `run:gemm` (m=6)"), make_row(f"`{SCHEMA}` `run:gemm` (m=4096)")],
            [
                make_row(f"`{SCHEMA}` `run:gemm` (m=6)", status="queued", track=LINKS),
                make_row(f"`{SCHEMA}` `run:gemm` (m=4096)", status="queued", track=LINKS),
            ],
        ),
        (
            make_payload(SCHEMA, slug="gemm-large"),
            [make_row(f"`{SCHEMA}` `run:gemm` (m=6)"), make_row(f"`{SCHEMA}` `run:gemm-large` (m=4096)")],
            [
                make_row(f"`{SCHEMA}` `run:gemm` (m=6)"),
                make_row(f"`{SCHEMA}` `run:gemm-large` (m=4096)", "queued", LINKS),
            ],
        ),
    ],
    ids=[
        "sibling-untouched",
        "grouped-rows",
        "suffix",
        "previous-run",
        "same-run-retry",
        "regimes-in-one-pod",
        "regimes-in-two-pods",
    ],
)
def test_track_links_fill_only_campaign_rows(safe_workload, fake, capsys, tmp_path, payload, rows, expected):
    fake.comments = [make_comment(1, body=make_body(*rows))]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path, CAMPAIGN_PAYLOAD=payload)
    assert exit_code == 0 and response_json["track"] == "added", err
    assert fake.comments[0]["body"] == make_body(*expected)


def test_existing_track_links_are_not_rewritten(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(1, body=make_body(make_row(status="running", track=LINKS)))]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0 and response_json == {
        "issue": 5,
        "comment_id": 1,
        "track": "present",
        "execute": "queued",
    }, err
    assert not fake.sent("PATCH")


@pytest.mark.parametrize(
    ("rows", "payload", "reason"),
    [
        ([make_row(f"`{SIBLING}`")], make_payload(), "no row"),
        ([make_row(), make_row()], make_payload(), "untagged"),
        ([make_row(status="running", track=OTHER_LINKS)], make_payload(), "another run"),
        (
            [make_row(), make_row(f"`{SIBLING}`", status="passed", track=OTHER_LINKS)],
            make_payload(SCHEMA, SIBLING),
            "another run",
        ),
        (
            [make_row("`gemm_n256_k6144/3c141b55f849fbfe.json`")],
            make_payload(SCHEMA, SCHEMA.replace("/aiter/", "/vllm/")),
            "2 targets",
        ),
        ([make_row(), make_row("`gemm_n256_k6144/3c141b55f849fbfe.json`")], make_payload(), "untagged"),
        ([make_row("`n256_k6144/3c141b55f849fbfe.json`")], make_payload(), "no row"),
        ([make_row(f"`{SCHEMA}` `run:gemm`"), make_row()], make_payload(), "untagged"),
        ([make_row(f"`{SCHEMA}` `run:gemm`")], make_payload(SCHEMA, SCHEMA), "1 rows for"),
        (
            [make_row(f"`{SCHEMA}` `run:other`"), make_row(f"`{SCHEMA}` `run:gemm-2`")],
            make_payload(),
            "no row",
        ),
    ],
    ids=[
        "missing",
        "duplicate",
        "live-run",
        "one-of-two",
        "ambiguous-suffix",
        "exact-and-suffix",
        "partial-name",
        "tagged-and-untagged",
        "fewer-rows-than-targets",
        "other-runs-tags",
    ],
)
def test_ambiguous_track_cell_writes_nothing(safe_workload, fake, capsys, tmp_path, rows, payload, reason):
    fake.comments = [make_comment(1, body=make_body(*rows, after=f"\n\n{TRACK_BLOCK}"))]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path, CAMPAIGN_PAYLOAD=payload)
    assert exit_code == 1 and response_json is None
    assert err.startswith("workload.py: refused: ") and reason in err
    assert not fake.sent("PATCH")


def test_progress_comment_is_found_on_any_page(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(n, body="other") for n in range(1, 101)] + [make_comment(101)]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0 and response_json["comment_id"] == 101, err
    pages = [parse_qs(urlsplit(call["url"]).query) for call in fake.sent("GET", "/comments")]
    assert pages == [{"per_page": ["100"], "page": ["1"]}, {"per_page": ["100"], "page": ["2"]}]


def test_missing_progress_comment_fails(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(1, login="someone", kind="User"), make_comment(2, login="other[bot]")]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert err.strip() == "workload.py: refused: issue 5 has no progress comment of aklr-shepherd[bot]"
    assert not fake.sent("PATCH") and not fake.sent("POST")


def test_rejected_track_edit_is_reported(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(1)]
    fake.answers[("PATCH", "/issues/comments/1")] = (403, {"message": "forbidden"})
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None and "PATCH /repos/r/r/issues/comments/1: 403" in err


def make_execute_job(status="queued", runner=None, steps=(), conclusion=None, **more):
    return {
        "name": "execute",
        "status": status,
        "conclusion": conclusion,
        "runner_name": runner,
        "steps": [{"name": name, "status": state} for name, state in steps],
        "run_attempt": 2,
        **more,
    }


RUNNER = "aklr-shepherd-safe-1"
WAITING_FOR_POD = make_execute_job(
    "in_progress", RUNNER, [("Set up job", "completed"), ("Wait for SaFE pod", "in_progress")]
)
STARTED = make_execute_job(
    "in_progress",
    RUNNER,
    [
        ("Set up job", "completed"),
        ("Wait for SaFE pod", "completed"),
        ("Run campaigns as UID 65534", "in_progress"),
    ],
)


@pytest.mark.parametrize(
    ("execute", "status", "expected", "live"),
    [
        (make_execute_job(), "planned", "queued", "queued"),
        (STARTED, "planned", "running", "running"),
        (make_execute_job("queued", RUNNER), "planned", "queued", "queued"),
        (WAITING_FOR_POD, "planned", "queued", "queued"),
        (STARTED, "queued", "running", "running"),
        (make_execute_job(), "running", "running", "queued"),
        (STARTED, "reworking", "reworking", "running"),
        (make_execute_job(), "passed", "passed", "queued"),
    ],
    ids=[
        "waiting",
        "started",
        "runner-took-it-before-its-pod",
        "waiting-for-its-pod",
        "queued-to-running",
        "no-rollback",
        "reworking-kept",
        "ended-kept",
    ],
)
def test_status_follows_execute_job_forward_only(
    safe_workload, fake, capsys, tmp_path, execute, status, expected, live
):
    fake.jobs = [
        {"name": "provision", "status": "completed", "conclusion": "success", "run_attempt": 2},
        execute,
    ]
    fake.comments = [
        make_comment(1, body=make_body(make_row(status=status, track=LINKS if status == "passed" else "—")))
    ]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert fake.comments[0]["body"] == make_body(make_row(status=expected, track=LINKS))
    assert response_json["execute"] == live
    (jobs,) = fake.sent("GET", "/jobs")
    assert jobs["path"] == f"/repos/r/r/actions/runs/{RUN_ID}/attempts/2/jobs"


@pytest.mark.parametrize(
    ("run", "execute", "reason"),
    [
        ({"run_attempt": 3}, make_execute_job(), f"run {RUN_ID} is at attempt 3, not 2"),
        (
            {},
            make_execute_job("completed", "r", [("Set up job", "completed")], "success"),
            "execute has ended",
        ),
        ({}, make_execute_job("completed", conclusion="cancelled"), "execute has ended"),
        ({"status": "completed", "conclusion": "failure"}, make_execute_job(), f"run {RUN_ID} has completed"),
    ],
    ids=["later-attempt", "ended", "cancelled", "run-completed"],
)
def test_stale_attempt_or_ended_campaign_is_skipped(
    safe_workload, fake, capsys, tmp_path, run, execute, reason
):
    fake.run = {**fake.run, **run}
    fake.jobs = [execute]
    fake.comments = [make_comment(1)]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert response_json == {"issue": 5, "comment_id": 1, "track": "skipped", "reason": reason}
    assert not fake.sent("PATCH") and fake.comments[0]["body"] == make_body()


@pytest.mark.parametrize(
    ("run", "jobs", "reason"),
    [
        ({"path": ".github/workflows/other.yml"}, [make_execute_job()], "is not a run of run-on-safe.yml"),
        ({"event": "push"}, [make_execute_job()], "is not a dispatched run of main in r/r"),
        ({"head_branch": "feature"}, [make_execute_job()], "is not a dispatched run of main in r/r"),
        (
            {"head_repository": {"full_name": "fork/r"}},
            [make_execute_job()],
            "is not a dispatched run of main in r/r",
        ),
        ({"head_repository": None}, [make_execute_job()], "is not a dispatched run of main in r/r"),
        ({"display_title": "campaign #6 gemm x1"}, [make_execute_job()], "is not a campaign of issue 5"),
        ({"display_title": None}, [make_execute_job()], "is not a campaign of issue 5"),
        ({"status": None}, [make_execute_job()], "is None"),
        ({}, [], "has 0 jobs execute, not one"),
        ({}, [make_execute_job(), make_execute_job()], "has 2 jobs execute, not one"),
        ({}, [make_execute_job(run_attempt=1)], "execute of attempt 1, not 2"),
        ({}, [make_execute_job(run_attempt=None)], "execute of attempt None, not 2"),
        ({}, [make_execute_job("unknown")], "execute is 'unknown'"),
        ({}, [make_execute_job(None)], "execute is None"),
        ({}, [make_execute_job(steps=[("Set up job", None)])], "execute is 'queued'"),
        ({}, [{**make_execute_job(), "steps": "x"}], "execute is 'queued'"),
    ],
    ids=[
        "other-workflow",
        "pushed",
        "other-branch",
        "fork",
        "no-head-repository",
        "other-issue",
        "untitled",
        "run-status-missing",
        "no-execute",
        "two-executes",
        "other-attempts-job",
        "job-attempt-missing",
        "unknown-status",
        "missing-status",
        "unknown-step",
        "steps-not-a-list",
    ],
)
def test_uncertain_execute_job_writes_nothing(safe_workload, fake, capsys, tmp_path, run, jobs, reason):
    fake.run = {**fake.run, **run}
    fake.jobs = jobs
    fake.comments = [make_comment(1)]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert err.startswith("workload.py: refused: ") and reason in err
    assert not fake.sent("PATCH")


@pytest.mark.parametrize(
    ("execute", "expected"),
    [(running_execute(2), "running"), (waiting_execute(2), "queued")],
    ids=["replayed-running", "pending-steps-waiting"],
)
def test_status_of_job_with_pending_steps(safe_workload, fake, capsys, tmp_path, execute, expected):
    fake.jobs = [execute]
    fake.comments = [make_comment(1)]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0 and response_json["execute"] == expected, err
    assert fake.comments[0]["body"] == make_body(make_row(status=expected, track=LINKS))


def test_publish_track_needs_no_safe_key(safe_workload, fake, capsys, tmp_path):
    fake.comments = [make_comment(1)]
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path, SAFE_API_KEY="")
    assert exit_code == 0 and response_json["track"] == "added", err
    assert not [call for call in fake.calls if "/api/v1" in call["path"]]
    assert all(KEY not in json.dumps(call["headers"]) for call in fake.calls)


def test_live_state_is_read_just_before_write(safe_workload, fake, capsys, tmp_path, monkeypatch):
    fake.comments = [make_comment(1)]
    answer = fake.answer

    def start_execute_while_reading_comment(method, path, query):
        if path.endswith("/comments"):
            fake.jobs = [STARTED]
        return answer(method, path, query)

    monkeypatch.setattr(fake, "answer", start_execute_while_reading_comment)
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path)
    assert exit_code == 0 and response_json["execute"] == "running", err
    assert fake.steps() == [
        "GET /issues/5/comments",
        f"GET /actions/runs/{RUN_ID}",
        f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
        "PATCH /issues/comments/1",
    ]
    assert fake.comments[0]["body"] == make_body(make_row(status="running", track=LINKS))


def test_two_runs_keep_each_others_rows(safe_workload, fake, capsys, tmp_path):
    tagged = (f"`{SCHEMA}` `run:gemm` (m=6)", f"`{SCHEMA}` `run:gemm-large` (m=4096)")
    fake.comments = [make_comment(1, body=make_body(make_row(tagged[0]), make_row(tagged[1])))]
    fake.jobs = [STARTED]
    exit_code, _, err = publish_track(
        safe_workload, capsys, tmp_path, CAMPAIGN_PAYLOAD=make_payload(slug="gemm-large")
    )
    assert exit_code == 0, err
    other_links = LINKS.replace(RUN_ID, "987654321").replace("id=w-1", "id=w-2")
    fake.run, fake.jobs = {**fake.run, "id": 987654321}, [make_execute_job()]
    exit_code, _, err = publish_track(
        safe_workload,
        capsys,
        tmp_path,
        GITHUB_RUN_ID="987654321",
        WORKLOAD_ID="w-2",
        CAMPAIGN_PAYLOAD=make_payload(),
    )
    assert exit_code == 0, err
    assert fake.comments[0]["body"] == make_body(
        make_row(tagged[0], status="queued", track=other_links),
        make_row(tagged[1], status="running", track=LINKS),
    )


@pytest.mark.parametrize(
    "env",
    [
        {"ISSUE": "0"},
        {"ISSUE": "5\n"},
        {"WORKLOAD_ID": "../w"},
        {"PROVISION_ATTEMPT": ""},
        {"APP_SLUG": "aklr shepherd"},
        {"APP_SLUG": ""},
        {"GH_TOKEN": ""},
        {"CAMPAIGN_PAYLOAD": ""},
        {"CAMPAIGN_PAYLOAD": "{"},
        {"CAMPAIGN_PAYLOAD": json.dumps({"targets": []})},
        {"CAMPAIGN_PAYLOAD": json.dumps({"slug": "s", "targets": [{"schema": "a`b.json"}]})},
        {"CAMPAIGN_PAYLOAD": json.dumps({"slug": "S`", "targets": [{"schema": f"{SCHEMA}"}]})},
    ],
    ids=[
        "issue",
        "issue-newline",
        "workload",
        "attempt",
        "slug",
        "no-slug",
        "no-token",
        "no-payload",
        "payload-json",
        "no-targets",
        "schema",
        "payload-slug",
    ],
)
def test_publish_track_with_bad_environment_writes_nothing(safe_workload, fake, capsys, tmp_path, env):
    exit_code, response_json, err = publish_track(safe_workload, capsys, tmp_path, **env)
    assert exit_code == 2 and response_json is None and err and fake.calls == []


@pytest.mark.parametrize(
    "sizes",
    [
        {"cpu": 16, "memory_gi": "128", "shared_memory_gi": 32.0},
        {"cpu": "16", "memory_gi": 128, "shared_memory_gi": "32", "ephemeral_storage_gi": None},
        {"cpu": "16", "memory_gi": "128.0", "shared_memory_gi": "32", "ephemeral_storage_gi": ""},
    ],
    ids=["numbers", "strings-null", "strings-empty"],
)
def test_pod_sizes_use_inputs_or_defaults(safe_workload, fake, capsys, tmp_path, stack, sizes):
    given = inputs(workspace=WORKSPACES[1], timeout_minutes="300", **sizes)
    exit_code, response_json, err, _ = provision(safe_workload, capsys, tmp_path, stack, given)
    assert exit_code == 0, err
    (started,) = fake.sent("POST", "/api/v1/workloads")
    assert started["body"]["workspaceId"] == WORKSPACES[1]
    assert started["body"]["resources"] == [
        {
            "replica": 1,
            "gpu": "1",
            "cpu": "16",
            "memory": "128Gi",
            "sharedMemory": "32Gi",
            "ephemeralStorage": "36Gi",
        }
    ]
    assert started["body"]["timeout"] == 300 * 60


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"workspace": "elsewhere"}, "workspace 'elsewhere' is not one of allowed_workspaces"),
        ({"workspace": None}, "workspace None is not one of allowed_workspaces"),
        ({"cpu": 0}, "cpu 0 is outside limits.cpu, 4 to 32"),
        ({"cpu": "0"}, "cpu 0 is outside limits.cpu, 4 to 32"),
        ({"cpu": 3}, "cpu 3 is outside limits.cpu, 4 to 32"),
        ({"cpu": 33}, "cpu 33 is outside limits.cpu, 4 to 32"),
        ({"memory_gi": -64}, "memory_gi -64 is outside limits.memory_gi, 32 to 256"),
        ({"timeout_minutes": 361}, "timeout_minutes 361 is outside limits.timeout_minutes, 30 to 360"),
        ({"cpu": True}, "cpu True is not a whole number"),
        ({"cpu": 12.5}, "cpu 12.5 is not a whole number"),
        ({"cpu": "twelve"}, "cpu 'twelve' is not a whole number"),
        ({"cpu": "inf"}, "cpu 'inf' is not a whole number"),
        ({"cpu": [12]}, "cpu [12] is not a whole number"),
    ],
    ids=lambda value: None,
)
def test_out_of_bounds_inputs_start_nothing(safe_workload, fake, capsys, tmp_path, stack, given, reason):
    exit_code, response_json, err, output = provision(safe_workload, capsys, tmp_path, stack, inputs(**given))
    assert exit_code == 1 and response_json is None and output == ""
    assert err.strip() == f"workload.py: refused: {reason}"
    assert {call["method"] for call in fake.calls} <= {"GET"}


@pytest.mark.parametrize("variable", ["SHEPHERD_INPUTS_JSON", "SHEPHERD_INPUTS"])
def test_non_object_inputs_start_nothing(safe_workload, fake, capsys, tmp_path, stack, variable):
    exit_code, _, err, _ = provision(safe_workload, capsys, tmp_path, stack, **{variable: "[1]"})
    assert exit_code == 2 and f"{variable} is not a JSON object" in err and fake.calls == []


def test_legacy_inputs_variable_is_supported(safe_workload, fake, capsys, tmp_path, stack):
    given = json.dumps(inputs(workspace=WORKSPACES[1]))
    exit_code, response_json, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, SHEPHERD_INPUTS=given
    )
    assert exit_code == 0, err
    assert response_json["workspace"] == WORKSPACES[1]


@pytest.mark.parametrize("missing", ["GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT"])
def test_provision_reports_missing_environment(safe_workload, fake, capsys, tmp_path, stack, missing):
    exit_code, response_json, err, _ = provision(safe_workload, capsys, tmp_path, stack, **{missing: ""})
    assert exit_code == 2 and response_json is None and f"needs {missing}" in err and fake.calls == []


@pytest.mark.parametrize(("run_id", "attempt"), [("0", "1"), ("12a", "1"), (RUN_ID, "0"), (RUN_ID, "x")])
def test_provision_with_invalid_run_starts_nothing(
    safe_workload, fake, capsys, tmp_path, stack, run_id, attempt
):
    exit_code, _, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, GITHUB_RUN_ID=run_id, GITHUB_RUN_ATTEMPT=attempt
    )
    assert exit_code == 2 and "GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT" in err and fake.calls == []


def test_active_workloads_are_counted_across_workspaces(safe_workload, fake, capsys, tmp_path, stack):
    fake.listed = {
        WORKSPACES[0]: [
            {"displayName": "shepherd-11-1", "phase": "Running"},
            {"displayName": "shepherd-12-1", "phase": "Succeeded"},
            {"displayName": "shepherd-13-2", "phase": "Failed"},
            {"displayName": "someone-else", "phase": "Running"},
        ],
        WORKSPACES[1]: [
            {"displayName": "shepherd-14-1", "phase": "Pending"},
            {"displayName": "shepherd-15-1", "phase": "Stopped"},
            {"displayName": "shepherd-18-1", "phase": "Evicted"},
            {"displayName": "shepherd-x-1", "phase": "Pending"},
            {"displayName": "my-shepherd-16-1", "phase": "Pending"},
        ],
    }
    exit_code, response_json, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, config=make_safe_config(tmp_path, max_concurrent=3)
    )
    assert exit_code == 0, err
    fake.calls.clear()
    fake.listed[WORKSPACES[1]].append({"displayName": "shepherd-17-3", "phase": "Running"})
    exit_code, response_json, err, output = provision(
        safe_workload, capsys, tmp_path, stack, config=make_safe_config(tmp_path, max_concurrent=3)
    )
    assert exit_code == 1 and output == ""
    assert err.strip() == "workload.py: refused: 3 pods run, and max_concurrent is 3"
    listed = [parse_qs(urlsplit(call["url"]).query) for call in fake.sent("GET", "/api/v1/workloads")]
    assert listed == [
        {"limit": ["1000"], "offset": ["0"], "workspaceId": [workspace]} for workspace in WORKSPACES
    ]
    assert [call["method"] for call in fake.calls] == ["GET", "GET"]


def test_active_workloads_are_counted_on_every_page(safe_workload, fake, capsys, tmp_path, stack):
    ended = [{"displayName": f"shepherd-{run}-1", "phase": "Succeeded"} for run in range(1, 1001)]
    fake.listed[WORKSPACES[0]] = ended + [{"displayName": "shepherd-2000-1", "phase": "Running"}]
    exit_code, _, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, config=make_safe_config(tmp_path, max_concurrent=1)
    )
    assert exit_code == 1 and err.strip() == "workload.py: refused: 1 pods run, and max_concurrent is 1"
    offsets = [
        parse_qs(urlsplit(call["url"]).query)["offset"] for call in fake.sent("GET", "/api/v1/workloads")
    ]
    assert offsets == [["0"], ["1000"], ["0"]]


def test_uncountable_workloads_start_nothing(safe_workload, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (503, {"message": f"down, {KEY}"})
    exit_code, _, err, _ = provision(safe_workload, capsys, tmp_path, stack)
    assert exit_code == 1 and "could not count the running pods: GET /api/v1/workloads: 503" in err
    assert [call["method"] for call in fake.calls] == ["GET"]


@pytest.mark.parametrize(
    "listed",
    [
        {"totalCount": 1001, "items": [{"displayName": "shepherd-11-1", "phase": "Running"}]},
        {"totalCount": 1, "items": []},
        {"items": []},
        {"totalCount": True, "items": []},
        {"totalCount": 1, "items": None},
        {"totalCount": 0, "items": {}},
        {"totalCount": 1, "items": ["shepherd-11-1"]},
        [],
    ],
    ids=[
        "short-page",
        "no-progress",
        "no-total",
        "bool-total",
        "null-items",
        "map-items",
        "string-item",
        "not-an-object",
    ],
)
def test_incomplete_workload_list_starts_nothing(safe_workload, fake, capsys, tmp_path, stack, listed):
    fake.answers[("GET", "/api/v1/workloads")] = (200, listed)
    exit_code, _, err, output = provision(safe_workload, capsys, tmp_path, stack)
    assert exit_code == 1 and output == ""
    assert "could not count the running pods: GET /api/v1/workloads: not a whole list of workloads" in err
    assert [call["method"] for call in fake.calls] == ["GET"]


def test_empty_workload_list_may_omit_items(safe_workload, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (200, {"totalCount": 0, "items": None})
    exit_code, _, err, _ = provision(safe_workload, capsys, tmp_path, stack)
    assert exit_code == 0, err


def test_image_must_be_pinned_by_digest(safe_workload, fake, capsys, tmp_path):
    unpinned = tmp_path / "unpinned.json"
    unpinned.write_text(json.dumps({"aiter_image": "registry.example/aiter:latest"}))
    exit_code, response_json, err, _ = provision(safe_workload, capsys, tmp_path, unpinned)
    assert exit_code == 2 and response_json is None and "pinned by digest" in err and fake.calls == []


def test_failed_create_needs_no_rollback(safe_workload, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "/api/v1/workloads")] = (500, {"message": f"refused with {KEY} and {USER_KEY}"})
    exit_code, _, err, output = provision(safe_workload, capsys, tmp_path, stack, USER_APIKEY=USER_KEY)
    assert exit_code == 1 and output == ""
    assert err.startswith("workload.py: refused: POST /api/v1/workloads: 500 ") and "***" in err
    assert not fake.sent("DELETE")


@pytest.mark.parametrize(
    "workload_id",
    ["", None, 7, "w-1\nworkload_id=w-9", "../workloads", "-w"],
    ids=["empty", "null", "number", "newline", "path", "dash"],
)
def test_create_without_workload_id_writes_no_outputs(
    safe_workload, fake, capsys, tmp_path, stack, workload_id
):
    fake.answers[("POST", "/api/v1/workloads")] = (200, {"workloadId": workload_id})
    exit_code, _, err, output = provision(safe_workload, capsys, tmp_path, stack)
    assert (
        exit_code == 1 and output == "" and "SaFE named no workload id" in err and "\nworkload_id" not in err
    )
    assert not fake.sent("DELETE")


def test_unwritable_outputs_delete_workload(safe_workload, fake, capsys, tmp_path, stack):
    exit_code, _, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, GITHUB_OUTPUT=str(tmp_path / "no/such")
    )
    assert exit_code == 1 and "could not write the outputs" in err
    assert err.strip().endswith("; removed workload w-1")
    assert fake.steps()[-2:] == ["POST /api/v1/workloads", "DELETE /api/v1/workloads/w-1"]


def test_failed_rollback_is_reported(safe_workload, fake, capsys, tmp_path, stack):
    fake.answers[("DELETE", "/api/v1/workloads/w-1")] = (500, b"gone wrong")
    exit_code, _, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, GITHUB_OUTPUT=str(tmp_path / "no/such")
    )
    assert exit_code == 1 and err.strip().endswith(
        "; could not remove workload w-1: DELETE /api/v1/workloads/w-1: 500 gone wrong"
    )


def test_keys_are_never_printed(safe_workload, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "/api/v1/workloads")] = OSError(f"connection reset for {USER_KEY}")
    exit_code, _, err, _ = provision(safe_workload, capsys, tmp_path, stack, USER_APIKEY=USER_KEY)
    assert (
        exit_code == 1
        and err.strip() == "workload.py: refused: POST /api/v1/workloads: connection reset for ***"
    )


def test_step_summary_has_track_links(safe_workload, fake, capsys, tmp_path, stack):
    summary = tmp_path / "summary.md"
    exit_code, response_json, err, _ = provision(
        safe_workload, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(summary)
    )
    assert exit_code == 0, err
    assert summary.read_text() == (
        f"Track: [{RUN_ID}]({SERVER}/r/r/actions/runs/{RUN_ID}) · "
        "[pod](https://global.primus-safe.amd.com/training/detail?id=w-1)\n"
    )


def test_unwritable_summary_does_not_undo_provision(safe_workload, fake, capsys, tmp_path, stack):
    exit_code, response_json, err, output = provision(
        safe_workload, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(tmp_path / "no/such")
    )
    assert exit_code == 0 and response_json["workload_id"] in output
    assert "could not write the step summary" in err
    assert not fake.sent("DELETE")


def cleanup(safe_workload, capsys, tmp_path, config=None, **env):
    config = config or make_safe_config(tmp_path)
    run = {"WORKLOAD_ID": "w-1", "GITHUB_RUN_ID": RUN_ID, "PROVISION_ATTEMPT": "2", "SAFE_API_KEY": KEY}
    exit_code = safe_workload.main(["cleanup", "--config", str(config)], {**run, **env})
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err and USER_KEY not in printed.out + printed.err
    return exit_code, json.loads(printed.out) if printed.out.strip() else None, printed.err


@pytest.mark.parametrize("phase", ["Pending", "Running", "Succeeded", "Failed", "Evicted", "Stopped"])
def test_cleanup_deletes_attempt_workload_in_any_phase(safe_workload, fake, capsys, tmp_path, phase):
    fake.workload = {**fake.workload, "phase": phase}
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert response_json == {
        "workload_id": "w-1",
        "name": POD,
        "workspace": WORKSPACES[0],
        "workload": "deleted",
    }
    assert fake.steps() == ["GET /api/v1/workloads/w-1", "DELETE /api/v1/workloads/w-1"]
    assert {call["headers"]["Authorization"] for call in fake.calls} == {f"Bearer {KEY}"}


def test_cleanup_confirms_missing_workload_after_delete(safe_workload, fake, capsys, tmp_path):
    fake.answers[("DELETE", "/api/v1/workloads/w-1")] = (404, MISSING)
    fake.answers[("GET", "/api/v1/workloads/w-1")] = [(200, fake.workload), (404, MISSING)]
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert response_json == {"workload_id": "w-1", "name": POD, "workload": "absent"}
    assert fake.steps() == [
        "GET /api/v1/workloads/w-1",
        "DELETE /api/v1/workloads/w-1",
        "GET /api/v1/workloads/w-1",
    ]


def test_cleanup_rejects_workload_still_present_after_404(safe_workload, fake, capsys, tmp_path):
    fake.answers[("DELETE", "/api/v1/workloads/w-1")] = (404, MISSING)
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert err.strip() == "workload.py: refused: SaFE found no workload w-1 to delete, and still has it"
    assert fake.steps()[-2:] == ["DELETE /api/v1/workloads/w-1", "GET /api/v1/workloads/w-1"]


def test_rejected_delete_is_reported(safe_workload, fake, capsys, tmp_path):
    fake.answers[("DELETE", "/api/v1/workloads/w-1")] = (500, {"message": f"down, {KEY}"})
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert "DELETE /api/v1/workloads/w-1: 500" in err and "***" in err


def test_cleanup_prefers_injected_safe_key(safe_workload, fake, capsys, tmp_path):
    exit_code, _, err = cleanup(safe_workload, capsys, tmp_path, USER_APIKEY=USER_KEY)
    assert exit_code == 0, err
    assert {call["headers"]["Authorization"] for call in fake.calls} == {f"Bearer {USER_KEY}"}


def test_cleanup_accepts_missing_workload(safe_workload, fake, capsys, tmp_path):
    fake.answers[("GET", "/api/v1/workloads/w-1")] = (404, MISSING)
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 0, err
    assert response_json == {"workload_id": "w-1", "name": POD, "workload": "absent"}
    assert fake.steps() == ["GET /api/v1/workloads/w-1"]


@pytest.mark.parametrize(
    "answers",
    [
        {("GET", "/api/v1/workloads/w-1"): (404, {"message": "not found"})},
        {("GET", "/api/v1/workloads/w-1"): (404, b"<html>404 Not Found</html>")},
        {
            ("DELETE", "/api/v1/workloads/w-1"): (404, {"message": "not found"}),
            ("GET", "/api/v1/workloads/w-1"): [(200, None), (404, MISSING)],
        },
        {
            ("DELETE", "/api/v1/workloads/w-1"): (404, MISSING),
            ("GET", "/api/v1/workloads/w-1"): [(200, None), (404, {"errorCode": None})],
        },
    ],
    ids=["read-json", "read-html", "delete", "read-after-delete"],
)
def test_gateway_404_does_not_prove_workload_missing(safe_workload, fake, capsys, tmp_path, answers):
    for key, value in answers.items():
        if isinstance(value, list):
            value = [(status, fake.workload if body is None else body) for status, body in value]
        fake.answers[key] = value
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert "404, and the answer is not SaFE's own" in err


@pytest.mark.parametrize(
    ("answer", "transient"),
    [
        ((500, {"message": "down"}), True),
        ((503, b""), True),
        ((429, {"message": "slow down"}), True),
        (ConnectionResetError("reset"), True),
        (TimeoutError("timed out"), True),
        ((401, {"message": "bad key"}), False),
        ((404, {"message": "not found"}), False),
        ((404, MISSING), False),
        ((200, b"not json"), False),
    ],
    ids=["500", "503", "429", "reset", "timeout", "401", "gateway-404", "missing", "not-json"],
)
def test_transient_errors_are_connection_429_or_5xx(safe_workload, fake, tmp_path, answer, transient):
    config = safe_workload.read_config(make_safe_config(tmp_path))
    api_client = safe_workload.WorkflowApiClient(config, {"SAFE_API_KEY": KEY}, enable_github=False)
    fake.answers[("GET", "/api/v1/workloads/w-1")] = answer
    with pytest.raises(safe_workload.SafeRequestError) as raised:
        safe_workload.fetch_verified_workload(api_client, config, "w-1", POD)
    assert isinstance(raised.value, safe_workload.SafeTransientError) is transient


@pytest.mark.parametrize(
    ("workload", "reason"),
    [
        ({"displayName": f"shepherd-{RUN_ID}-1"}, f"is 'shepherd-{RUN_ID}-1', not {POD}"),
        ({"displayName": "shepherd-987654321-2"}, f"is 'shepherd-987654321-2', not {POD}"),
        ({"displayName": "someone-else"}, f"is 'someone-else', not {POD}"),
        ({"displayName": None}, f"is None, not {POD}"),
        ({"workspaceId": "elsewhere"}, "is in 'elsewhere', not one of allowed_workspaces"),
    ],
    ids=["earlier-attempt", "other-run", "not-the-shepherds", "unnamed", "other-workspace"],
)
def test_cleanup_only_deletes_attempt_workload_in_allowed_workspace(
    safe_workload, fake, capsys, tmp_path, workload, reason
):
    fake.workload = {**fake.workload, **workload}
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path)
    assert exit_code == 1 and response_json is None
    assert err.strip() == f"workload.py: refused: workload w-1 {reason}"
    assert fake.steps() == ["GET /api/v1/workloads/w-1"]


@pytest.mark.parametrize(
    "env",
    [
        {"WORKLOAD_ID": ""},
        {"WORKLOAD_ID": "../w"},
        {"WORKLOAD_ID": "w-1/stop"},
        {"GITHUB_RUN_ID": "0"},
        {"GITHUB_RUN_ID": ""},
        {"PROVISION_ATTEMPT": "x"},
        {"PROVISION_ATTEMPT": ""},
        {"SAFE_API_KEY": "", "USER_APIKEY": ""},
    ],
    ids=["no-workload", "path", "subpath", "run", "no-run", "attempt", "no-attempt", "no-key"],
)
def test_cleanup_with_bad_environment_does_nothing(safe_workload, fake, capsys, tmp_path, env):
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path, **env)
    assert exit_code == 2 and response_json is None and err and fake.calls == []


def test_verified_workload_matches_name_and_workspace(safe_workload, fake, tmp_path):
    config = safe_workload.read_config(make_safe_config(tmp_path))
    api_client = safe_workload.WorkflowApiClient(config, {"SAFE_API_KEY": KEY}, enable_github=False)
    assert safe_workload.fetch_verified_workload(api_client, config, "w-1", POD) == fake.workload
    with pytest.raises(safe_workload.SafeRequestError, match=f"is '{POD}', not shepherd-{RUN_ID}-3"):
        safe_workload.fetch_verified_workload(api_client, config, "w-1", f"shepherd-{RUN_ID}-3")


def test_workload_script_runs_isolated(tmp_path):
    process_result = subprocess.run(
        [sys.executable, "-I", SCRIPT, "cleanup", "--config", make_safe_config(tmp_path)],
        env={"PATH": os.environ["PATH"], "SAFE_API_KEY": KEY},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert process_result.returncode == 2 and "WORKLOAD_ID" in process_result.stderr
    assert "ModuleNotFoundError" not in process_result.stderr


def test_bad_config_does_nothing(safe_workload, fake, capsys, tmp_path, stack):
    config = make_safe_config(
        tmp_path, "---\nmcp-servers:\n  primus-safe:\n    url: http://safe.example/\n---\n"
    )
    exit_code, response_json, err, _ = provision(safe_workload, capsys, tmp_path, stack, config=config)
    assert exit_code == 2 and response_json is None and "primus-safe" in err and fake.calls == []
    exit_code, response_json, err = cleanup(safe_workload, capsys, tmp_path, config)
    assert exit_code == 2 and response_json is None and "primus-safe" in err and fake.calls == []


def test_safe_mcp_page_has_resources_and_origin(safe_config):
    config = safe_config.read_resources(CONFIG)
    assert config == {**RESOURCES, "url": "https://global.primus-safe.amd.com"}


def test_read_json_block_reads_first_block_of_page_or_section(safe_config, tmp_path):
    path = tmp_path / "page.md"
    path.write_text(
        '# Page\n\n```json\n{"first": 1}\n```\n\n## Other\n\n```json\n{"other": 2}\n```\n'
        '\n## Wanted\n\ntext\n\n```json\n{"wanted": 3}\n```\n\n```json\n{"later": 4}\n```\n'
        "\n## Empty\n\nno block\n\n## Last\n\n```json\n{}\n```\n"
    )
    assert safe_config.read_json_block(path) == {"first": 1}
    assert safe_config.read_json_block(path, "Wanted") == {"wanted": 3}
    with pytest.raises(ValueError, match="has no json block in 'Empty'"):
        safe_config.read_json_block(path, "Empty")
    with pytest.raises(ValueError, match="has no json block in 'Missing'"):
        safe_config.read_json_block(path, "Missing")


def test_resources_include_safe_origin(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(
        make_page(FRONTMATTER.replace("global.primus-safe", "Global.Primus-SaFE"), {"defaults": {}})
    )
    assert safe_config.read_resources(path) == {"defaults": {}, "url": "https://global.primus-safe.amd.com"}
    path.write_text(make_page(resources={"url": "https://evil.example"}))
    with pytest.raises(ValueError, match="not an object without a url"):
        safe_config.read_resources(path)


@pytest.mark.parametrize(
    ("change", "wrong"),
    [
        ({"max_concurrent": 0}, "max_concurrent is not a whole number of at least 1"),
        ({"max_concurrent": True}, "max_concurrent is not a whole number of at least 1"),
        ({"allowed_workspaces": []}, "allowed_workspaces is not a list of workspaces"),
        ({"allowed_workspaces": ["a", ""]}, "allowed_workspaces is not a list of workspaces"),
        ({"kind": "Deployment"}, "has keys it should not: kind"),
        ({"limits": {"gpu": {"min": 1, "max": 1}}}, "limits has keys it should not: gpu"),
        ({"limits": {"cpu": {"min": 8, "max": 4}}}, "limits.cpu is not {min, max} of whole numbers"),
        ({"limits": {"cpu": None}}, "limits.cpu is not {min, max} of whole numbers"),
        ({"defaults": {"cpu": 64}}, "defaults.cpu is not a whole number within limits.cpu"),
        ({"defaults": {"cpu": 12.0}}, "defaults.cpu is not a whole number within limits.cpu"),
        ({"defaults": {"gpu": 1}}, "defaults has keys it should not: gpu"),
        ({"defaults": []}, "defaults or limits is not an object"),
    ],
    ids=lambda value: None,
)
def test_incomplete_resource_configuration_is_rejected(safe_workload, tmp_path, change, wrong):
    for name in ("limits", "defaults"):
        if isinstance(change.get(name), dict):
            change = {name: {**RESOURCES[name], **change[name]}}
    with pytest.raises(ValueError, match=wrong):
        safe_workload.read_config(make_safe_config(tmp_path, **change))


def test_page_without_resource_configuration_is_rejected(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(FRONTMATTER + '\n```json\n{"max_concurrent": 1}\n```\n')
    with pytest.raises(ValueError, match="has no json block in 'Resource configuration'"):
        safe_config.read_resources(path)


class TlsTestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/api/v1/hello")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *args):
        pass


@pytest.fixture
def private_tls(tmp_path):
    certificate_result = subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1"]
        + ["-addext", "subjectAltName=IP:127.0.0.1", "-keyout", "key.pem", "-out", "ca.pem"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert certificate_result.returncode == 0, certificate_result.stderr
    server = ThreadingHTTPServer(("127.0.0.1", 0), TlsTestHandler)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "ca.pem", tmp_path / "key.pem")
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{server.server_address[1]}", (tmp_path / "ca.pem").read_text()
    server.shutdown()


def test_private_ca_is_trusted_for_safe_only(safe_workload, private_tls):
    origin, ca = private_tls
    environ = {"GITHUB_REPOSITORY": "r/r", "GH_TOKEN": TOKEN, "SAFE_API_KEY": KEY, "GITHUB_API_URL": origin}
    api_client = safe_workload.WorkflowApiClient({"url": origin}, environ)
    with pytest.raises(safe_workload.SafeRequestError, match="CERTIFICATE_VERIFY_FAILED"):
        api_client.request_safe("GET", "/hello")
    api_client = safe_workload.WorkflowApiClient({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": ca})
    assert api_client.request_safe("GET", "/hello") == (200, {"ok": True})
    # The CA is SaFE's alone: GitHub keeps the system's trust, and neither follows a redirect.
    with pytest.raises(safe_workload.SafeRequestError, match="CERTIFICATE_VERIFY_FAILED"):
        api_client.request_github("GET", "/hello")
    with pytest.raises(safe_workload.SafeRequestError, match=": 302"):
        api_client.request_safe("GET", "/moved")
    with pytest.raises(ValueError, match="SHEPHERD_SAFE_CA"):
        safe_workload.WorkflowApiClient({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": "not a certificate"})
