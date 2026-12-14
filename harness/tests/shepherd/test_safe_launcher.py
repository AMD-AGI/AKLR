import base64
import datetime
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
import yaml
from replayed_jobs import running_execute, waiting_execute

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SCRIPT = SHEPHERD / "scripts/safe/launcher.py"
SAFE_CONFIG = SHEPHERD / "scripts/safe/config.py"
RUNNER_SCRIPT = SHEPHERD / "scripts/safe/start_jit_runner.sh"
CONFIG = SHEPHERD / "workflows/shared/safe-mcp.md"
RUN_ON_SAFE = SHEPHERD / "workflows/shared/run-on-safe.md"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
TOKEN, KEY = "ghs_github-token-value", "safe-api-key-value"
REGISTRATION = "ZW5jb2RlZC1qaXQtY29uZmln+/=="
STORED = base64.b64encode(REGISTRATION.encode()).decode()
GITHUB = "https://api.github.example"
SERVER = "https://github.example"
SAFE = "https://global.primus-safe.amd.com/api/v1"
WORKSPACES = ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"]
RUN_ID = "123456789"
WAKE_DISPATCH = "/actions/workflows/shepherd-wake.yml/dispatches"
WORKFLOW = ".github/workflows/run-on-safe.yml"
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


def a_page(frontmatter=FRONTMATTER, resources=None, before=""):
    resources = RESOURCES if resources is None else resources
    block = json.dumps(resources, indent=2)
    return f"{frontmatter}\nPrimus-SaFE.\n{before}\n## Resource configuration\n\n```json\n{block}\n```\n"


def a_config(tmp_path, frontmatter=FRONTMATTER, **more):
    path = tmp_path / "safe-mcp.md"
    path.write_text(a_page(frontmatter, {**RESOURCES, **more}))
    return path


@pytest.fixture
def safe_config():
    spec = importlib.util.spec_from_file_location("safe_config_under_test", SAFE_CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("safe_launcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeLauncherApi:
    """GitHub's and Primus-SaFE's APIs, as far as the launcher calls them."""

    def __init__(self):
        self.calls = []
        self.listed = {workspace: [] for workspace in WORKSPACES}
        self.workload = {
            "displayName": f"shepherd-{RUN_ID}-2",
            "workspaceId": WORKSPACES[0],
            "phase": "Pending",
            "creationTime": "2020-01-01T00:00:00",
            "startTime": "",
            "pods": [],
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
        self.cancel_ends_run = True
        self.answers = {}
        self.workloads_created = 0
        self.secret = None
        self.comments = []

    def __call__(self, method, url, headers, body, opener=None):
        parts = urlsplit(url)
        sent = json.loads(body) if body else None
        self.calls.append(
            {"method": method, "url": url, "path": parts.path, "headers": headers, "body": sent}
        )
        for (verb, end), answer in self.answers.items():
            if verb == method and parts.path.endswith(end):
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
        if method == "POST" and path.endswith("/actions/runners/generate-jitconfig"):
            return 201, json.dumps({"runner": {"id": 7}, "encoded_jit_config": REGISTRATION}).encode()
        if method == "POST" and path == "/api/v1/secrets":
            named = "{name}" if self.secret is None else self.secret
            return 200, json.dumps({"secretId": named.format(name=self.calls[-1]["body"]["name"])}).encode()
        if method == "POST" and path == "/api/v1/workloads":
            self.workloads_created += 1
            return 200, json.dumps({"workloadId": f"w-{self.workloads_created}"}).encode()
        if method == "DELETE":
            return 204, b""
        if method == "POST" and path.endswith(WAKE_DISPATCH):
            return 204, b""
        if method == "GET" and path.startswith("/api/v1/workloads/"):
            return 200, json.dumps(self.workload).encode()
        if method == "GET" and path.endswith("/jobs"):
            return 200, json.dumps({"total_count": len(self.jobs), "jobs": self.jobs}).encode()
        if method == "GET" and "/actions/runs/" in path:
            return 200, json.dumps(self.run).encode()
        if method == "POST" and path.endswith("/cancel"):
            if self.cancel_ends_run:
                self.run = {**self.run, "status": "completed", "conclusion": "cancelled"}
            return 202, b"{}"
        raise AssertionError(f"unexpected {method} {path}")

    def sent(self, method, end=""):
        return [call for call in self.calls if call["method"] == method and call["path"].endswith(end)]

    def steps(self):
        return [f"{call['method']} {call['path'].split('/r/r', 1)[-1]}" for call in self.calls]


@pytest.fixture
def fake(launcher, monkeypatch):
    fake = FakeLauncherApi()
    monkeypatch.setattr(launcher, "send", fake)
    return fake


@pytest.fixture
def stack(tmp_path):
    path = tmp_path / "stack.json"
    path.write_text(json.dumps({"aiter_image": IMAGE}))
    return path


def environment(**more):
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
    """run-on-safe.yml's inputs as toJSON(inputs) gives them: what the launcher does not read included."""
    targets = [{"schema": "aklr/x/impls/flydsl/abc.json", "points": None, "mode": "new"}]
    return {
        "task": "optimize-and-deliver-kernels",
        "issue": "5",
        "workspace": WORKSPACES[0],
        "payload": json.dumps({"model": "claude-opus-5-5", "targets": targets}),
        **more,
    }


def provision(launcher, capsys, tmp_path, stack, given=None, config=None, **env):
    config = config or a_config(tmp_path)
    output = tmp_path / "github_output"
    output.write_text("")
    environ = environment(**{"GITHUB_OUTPUT": str(output), **env})
    if "SHEPHERD_INPUTS" not in environ:
        environ.setdefault("SHEPHERD_INPUTS_JSON", json.dumps(inputs() if given is None else given))
    argv = [
        "provision",
        "--config",
        str(config),
        "--stack",
        str(stack),
        "--runner-script",
        str(RUNNER_SCRIPT),
    ]
    code = launcher.main(argv, environ)
    printed = capsys.readouterr()
    for secret in (TOKEN, KEY, REGISTRATION, STORED):
        assert secret not in printed.out + printed.err + output.read_text()
    response_json = json.loads(printed.out) if printed.out.strip() else None
    return code, response_json, printed.err, output.read_text()


def cancel(launcher, capsys, tmp_path, items, config=None, **env):
    config = config or a_config(tmp_path)
    output = tmp_path / "agent_output.json"
    output.write_text(json.dumps({"items": items}))
    argv = ["cancel", "--config", str(config), "--agent-output", str(output)]
    code = launcher.main(argv, environment(**{"ISSUE": "5", **env}))
    printed = capsys.readouterr()
    for secret in (TOKEN, KEY):
        assert secret not in printed.out + printed.err
    response_json = json.loads(printed.out) if printed.out.strip() else None
    return code, response_json, printed.err


def test_provision_registers_runner_and_starts_pod(launcher, fake, capsys, tmp_path, stack):
    code, response_json, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err
    assert fake.steps() == [
        "GET /api/v1/workloads",
        "GET /api/v1/workloads",
        "POST /actions/runners/generate-jitconfig",
        "POST /api/v1/secrets",
        "POST /api/v1/workloads",
        f"POST {WAKE_DISPATCH}",
    ]
    (registered,) = fake.sent("POST", "generate-jitconfig")
    label = registered["body"]["name"]
    nonce = label.removeprefix("shepherd-jit-")
    assert len(nonce) == 12 and int(nonce, 16) >= 0
    assert registered["body"] == {"name": label, "runner_group_id": 1, "labels": [label]}
    assert registered["url"] == f"{GITHUB}/repos/r/r/actions/runners/generate-jitconfig"
    (stored,) = fake.sent("POST", "/api/v1/secrets")
    assert stored["body"] == {
        "name": label,
        "type": "general",
        "workspaceIds": [WORKSPACES[0]],
        "params": [{"jitconfig": STORED}],
    }
    (started,) = fake.sent("POST", "/api/v1/workloads")
    pod = started["body"]
    entry = base64.b64decode(pod.pop("entryPoints")[0]).decode()
    assert entry == f"JIT_FILE='/etc/secrets/{label}/jitconfig'\n" + RUNNER_SCRIPT.read_text()
    assert pod == {
        "displayName": f"shepherd-{RUN_ID}-2",
        "description": f"run {RUN_ID} attempt 2 of run-on-safe.yml, on runner {label}",
        "workspaceId": WORKSPACES[0],
        "groupVersionKind": {"kind": "PyTorchJob", "version": "v1"},
        "images": [IMAGE],
        "secrets": [{"id": label, "type": "general"}],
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
        to_safe = call["url"].startswith(SAFE)
        assert call["headers"]["Authorization"] == f"Bearer {KEY if to_safe else TOKEN}"
    # shepherd-wake's environment holds the dispatched wake 6 hours: the attempt's queue timeout.
    (wake,) = fake.sent("POST", WAKE_DISPATCH)
    assert wake["url"] == f"{GITHUB}/repos/r/r{WAKE_DISPATCH}"
    assert wake["body"] == {"ref": "main", "inputs": {"run_id": RUN_ID, "run_attempt": "2"}}
    assert output == f"runner_label={label}\nworkload_id=w-1\nsecret_id={label}\n"
    assert response_json == {
        "runner_label": label,
        "workload_id": "w-1",
        "secret_id": label,
        "workload_name": f"shepherd-{RUN_ID}-2",
        "workspace": WORKSPACES[0],
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    }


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


def a_row(target=f"`{SCHEMA}` (m=6)", status="planned", track="—"):
    return f"| {target} | 1.10x over aiter | 1 campaign, 1.5 h | {status} | {track} |"


def a_body(*rows, after=""):
    rows = rows or (a_row(),)
    table = "\n".join(
        ["| Target | Gate | Budget | Status | Track |", "| --- | --- | --- | --- | --- |", *rows]
    )
    return f"`optimize-and-deliver-kernels` started 1 campaign on 1 GPU.\n\n{table}\n\n{METADATA}{after}"


def a_comment(comment_id, body=None, login="aklr-shepherd[bot]", kind="Bot"):
    return {
        "id": comment_id,
        "body": a_body() if body is None else body,
        "user": {"login": login, "type": kind},
    }


def a_payload(*schemas, slug="gemm"):
    return json.dumps({"slug": slug, "targets": [{"schema": schema} for schema in schemas or (SCHEMA,)]})


def publish_track(launcher, capsys, tmp_path, **env):
    track = {
        "ISSUE": "5",
        "WORKLOAD_ID": "w-1",
        "PROVISION_ATTEMPT": "2",
        "APP_SLUG": "aklr-shepherd",
        "CAMPAIGN_PAYLOAD": a_payload(),
    }
    environ = environment(**{**track, **env})
    code = launcher.main(["publish-track", "--config", str(a_config(tmp_path))], environ)
    printed = capsys.readouterr()
    assert TOKEN not in printed.out + printed.err
    return code, json.loads(printed.out) if printed.out.strip() else None, printed.err


def test_the_track_links_go_into_the_targets_cell_of_the_shepherds_own_progress_comment(
    launcher, fake, capsys, tmp_path
):
    fake.comments = [
        a_comment(1),
        a_comment(2, login="someone", kind="User"),
        a_comment(3, body=f"{CALLER_MARKER}\n<!-- gh-aw-comment-type: reaction -->"),
        a_comment(4, body="<!-- gh-aw-workflow-call-id: r/r/diagnose-stops -->"),
        a_comment(5),
        a_comment(6, login="github-actions[bot]"),
        a_comment(7, body="<!-- gh-aw-workflow-call-id: r/r/shepherd-other -->"),
    ]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0, err
    assert response_json == {"issue": 5, "comment_id": 5, "track": "added", "execute": "queued"}
    (edited,) = fake.sent("PATCH")
    assert edited["url"] == f"{GITHUB}/repos/r/r/issues/comments/5"
    assert edited["body"] == {"body": a_body(a_row(status="queued", track=LINKS))}
    assert edited["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert not fake.sent("GET", "/api/v1") and not fake.sent("POST")


def test_the_links_appended_after_the_table_for_this_attempt_move_into_its_cell(
    launcher, fake, capsys, tmp_path
):
    fake.comments = [a_comment(1, body=a_body(after=f"\n\n{TRACK_BLOCK}"))]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0 and response_json["track"] == "added", err
    assert fake.comments[0]["body"] == a_body(a_row(status="queued", track=LINKS))


def test_links_appended_for_another_attempt_are_kept(launcher, fake, capsys, tmp_path):
    other = TRACK_BLOCK.replace(f"{RUN_ID}-2", f"{RUN_ID}-1")
    fake.comments = [a_comment(1, body=a_body(after=f"\n\n{other}"))]
    code, _, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0, err
    assert fake.comments[0]["body"] == a_body(a_row(status="queued", track=LINKS), after=f"\n\n{other}")


@pytest.mark.parametrize(
    ("payload", "rows", "expected"),
    [
        (
            a_payload(SCHEMA),
            [a_row(), a_row(f"`{SIBLING}`")],
            [a_row(status="queued", track=LINKS), a_row(f"`{SIBLING}`")],
        ),
        (
            a_payload(SCHEMA, SIBLING),
            [a_row(), a_row(f"`{SIBLING}`", status="reworking", track=OTHER_LINKS)],
            [a_row(status="queued", track=LINKS), a_row(f"`{SIBLING}`", status="reworking", track=LINKS)],
        ),
        (
            a_payload(SCHEMA),
            [
                a_row("`gemm_n256_k6144/3c141b55f849fbfe.json` (m=6)"),
                a_row("`gemm_n512_k7168/0123456789abcdef.json`"),
            ],
            [
                a_row("`gemm_n256_k6144/3c141b55f849fbfe.json` (m=6)", status="queued", track=LINKS),
                a_row("`gemm_n512_k7168/0123456789abcdef.json`"),
            ],
        ),
        (
            a_payload(SCHEMA),
            [a_row(status="planned", track=OTHER_LINKS)],
            [a_row(status="queued", track=LINKS)],
        ),
        (
            a_payload(SCHEMA),
            [a_row(status="running", track=LINKS.replace("id=w-1", "id=w-0"))],
            [a_row(status="running", track=LINKS)],
        ),
        (
            a_payload(SCHEMA, SCHEMA),
            [a_row(f"`{SCHEMA}` `run:gemm` (m=6)"), a_row(f"`{SCHEMA}` `run:gemm` (m=4096)")],
            [
                a_row(f"`{SCHEMA}` `run:gemm` (m=6)", status="queued", track=LINKS),
                a_row(f"`{SCHEMA}` `run:gemm` (m=4096)", status="queued", track=LINKS),
            ],
        ),
        (
            a_payload(SCHEMA, slug="gemm-large"),
            [a_row(f"`{SCHEMA}` `run:gemm` (m=6)"), a_row(f"`{SCHEMA}` `run:gemm-large` (m=4096)")],
            [
                a_row(f"`{SCHEMA}` `run:gemm` (m=6)"),
                a_row(f"`{SCHEMA}` `run:gemm-large` (m=4096)", "queued", LINKS),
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
def test_the_links_go_into_each_row_of_the_campaigns_targets_alone(
    launcher, fake, capsys, tmp_path, payload, rows, expected
):
    fake.comments = [a_comment(1, body=a_body(*rows))]
    code, response_json, err = publish_track(launcher, capsys, tmp_path, CAMPAIGN_PAYLOAD=payload)
    assert code == 0 and response_json["track"] == "added", err
    assert fake.comments[0]["body"] == a_body(*expected)


def test_track_links_already_in_their_cell_are_not_written_again(launcher, fake, capsys, tmp_path):
    fake.comments = [a_comment(1, body=a_body(a_row(status="running", track=LINKS)))]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0 and response_json == {
        "issue": 5,
        "comment_id": 1,
        "track": "present",
        "execute": "queued",
    }, err
    assert not fake.sent("PATCH")


@pytest.mark.parametrize(
    ("rows", "payload", "reason"),
    [
        ([a_row(f"`{SIBLING}`")], a_payload(), "no row"),
        ([a_row(), a_row()], a_payload(), "untagged"),
        ([a_row(status="running", track=OTHER_LINKS)], a_payload(), "another run"),
        (
            [a_row(), a_row(f"`{SIBLING}`", status="passed", track=OTHER_LINKS)],
            a_payload(SCHEMA, SIBLING),
            "another run",
        ),
        (
            [a_row("`gemm_n256_k6144/3c141b55f849fbfe.json`")],
            a_payload(SCHEMA, SCHEMA.replace("/aiter/", "/vllm/")),
            "2 targets",
        ),
        ([a_row(), a_row("`gemm_n256_k6144/3c141b55f849fbfe.json`")], a_payload(), "untagged"),
        ([a_row("`n256_k6144/3c141b55f849fbfe.json`")], a_payload(), "no row"),
        ([a_row(f"`{SCHEMA}` `run:gemm`"), a_row()], a_payload(), "untagged"),
        ([a_row(f"`{SCHEMA}` `run:gemm`")], a_payload(SCHEMA, SCHEMA), "1 rows for"),
        ([a_row(f"`{SCHEMA}` `run:other`"), a_row(f"`{SCHEMA}` `run:gemm-2`")], a_payload(), "no row"),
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
def test_a_target_whose_cell_is_not_certain_writes_nothing(
    launcher, fake, capsys, tmp_path, rows, payload, reason
):
    fake.comments = [a_comment(1, body=a_body(*rows, after=f"\n\n{TRACK_BLOCK}"))]
    code, response_json, err = publish_track(launcher, capsys, tmp_path, CAMPAIGN_PAYLOAD=payload)
    assert code == 1 and response_json is None
    assert err.startswith("launcher.py: refused: ") and reason in err
    assert not fake.sent("PATCH")


def test_the_progress_comment_is_found_on_any_page(launcher, fake, capsys, tmp_path):
    fake.comments = [a_comment(n, body="other") for n in range(1, 101)] + [a_comment(101)]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0 and response_json["comment_id"] == 101, err
    pages = [parse_qs(urlsplit(call["url"]).query) for call in fake.sent("GET", "/comments")]
    assert pages == [{"per_page": ["100"], "page": ["1"]}, {"per_page": ["100"], "page": ["2"]}]


def test_without_a_progress_comment_nothing_is_written_and_the_job_fails(launcher, fake, capsys, tmp_path):
    fake.comments = [a_comment(1, login="someone", kind="User"), a_comment(2, login="other[bot]")]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 1 and response_json is None
    assert err.strip() == "launcher.py: refused: issue 5 has no progress comment of aklr-shepherd[bot]"
    assert not fake.sent("PATCH") and not fake.sent("POST")


def test_a_track_edit_github_refuses_is_said(launcher, fake, capsys, tmp_path):
    fake.comments = [a_comment(1)]
    fake.answers[("PATCH", "/issues/comments/1")] = (403, {"message": "forbidden"})
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 1 and response_json is None and "PATCH /repos/r/r/issues/comments/1: 403" in err


def an_execute(status="queued", runner=None, steps=(), conclusion=None, **more):
    return {
        "name": "execute",
        "status": status,
        "conclusion": conclusion,
        "runner_name": runner,
        "steps": [{"name": name, "status": state} for name, state in steps],
        "run_attempt": 2,
        **more,
    }


STARTED = an_execute("in_progress", "shepherd-jit-0123456789ab", [("Set up job", "completed")])


@pytest.mark.parametrize(
    ("execute", "status", "expected"),
    [
        (an_execute(), "planned", "queued"),
        (STARTED, "planned", "running"),
        (an_execute("queued", "shepherd-jit-0123456789ab"), "planned", "running"),
        (an_execute("in_progress"), "planned", "running"),
        (STARTED, "queued", "running"),
        (an_execute(), "running", "running"),
        (STARTED, "reworking", "reworking"),
        (an_execute(), "passed", "passed"),
    ],
    ids=[
        "waiting",
        "started",
        "runner-took-it",
        "in-progress",
        "queued-to-running",
        "no-rollback",
        "reworking-kept",
        "ended-kept",
    ],
)
def test_the_status_is_the_live_state_of_the_attempts_execute_job_and_never_goes_back(
    launcher, fake, capsys, tmp_path, execute, status, expected
):
    fake.jobs = [
        {"name": "provision", "status": "completed", "conclusion": "success", "run_attempt": 2},
        execute,
    ]
    fake.comments = [
        a_comment(1, body=a_body(a_row(status=status, track=LINKS if status == "passed" else "—")))
    ]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0, err
    assert fake.comments[0]["body"] == a_body(a_row(status=expected, track=LINKS))
    assert response_json["execute"] == ("queued" if execute == an_execute() else "running")
    (jobs,) = fake.sent("GET", "/jobs")
    assert jobs["path"] == f"/repos/r/r/actions/runs/{RUN_ID}/attempts/2/jobs"


@pytest.mark.parametrize(
    ("run", "execute", "reason"),
    [
        ({"run_attempt": 3}, an_execute(), f"run {RUN_ID} is at attempt 3, not 2"),
        ({}, an_execute("completed", "r", [("Set up job", "completed")], "success"), "execute has ended"),
        ({}, an_execute("completed", conclusion="cancelled"), "execute has ended"),
        ({"status": "completed", "conclusion": "failure"}, an_execute(), f"run {RUN_ID} has completed"),
    ],
    ids=["later-attempt", "ended", "cancelled", "run-completed"],
)
def test_a_stale_attempt_or_an_ended_campaign_writes_nothing(
    launcher, fake, capsys, tmp_path, run, execute, reason
):
    fake.run = {**fake.run, **run}
    fake.jobs = [execute]
    fake.comments = [a_comment(1)]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0, err
    assert response_json == {"issue": 5, "comment_id": 1, "track": "skipped", "reason": reason}
    assert not fake.sent("PATCH") and fake.comments[0]["body"] == a_body()


@pytest.mark.parametrize(
    ("run", "jobs", "reason"),
    [
        ({"path": ".github/workflows/other.yml"}, [an_execute()], "is not a run of run-on-safe.yml"),
        ({"event": "push"}, [an_execute()], "is not a dispatched run of main in r/r"),
        ({"head_branch": "feature"}, [an_execute()], "is not a dispatched run of main in r/r"),
        (
            {"head_repository": {"full_name": "fork/r"}},
            [an_execute()],
            "is not a dispatched run of main in r/r",
        ),
        ({"head_repository": None}, [an_execute()], "is not a dispatched run of main in r/r"),
        ({"display_title": "campaign #6 gemm x1"}, [an_execute()], "is not a campaign of issue 5"),
        ({"display_title": None}, [an_execute()], "is not a campaign of issue 5"),
        ({"status": None}, [an_execute()], "is None"),
        ({}, [], "has 0 jobs execute, not one"),
        ({}, [an_execute(), an_execute()], "has 2 jobs execute, not one"),
        ({}, [an_execute(run_attempt=1)], "execute of attempt 1, not 2"),
        ({}, [an_execute(run_attempt=None)], "execute of attempt None, not 2"),
        ({}, [an_execute("unknown")], "execute is 'unknown'"),
        ({}, [an_execute(None)], "execute is None"),
        ({}, [an_execute(steps=[("Set up job", None)])], "execute is 'queued'"),
        ({}, [{**an_execute(), "steps": "x"}], "execute is 'queued'"),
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
def test_a_run_whose_campaign_job_is_not_certain_writes_nothing(
    launcher, fake, capsys, tmp_path, run, jobs, reason
):
    fake.run = {**fake.run, **run}
    fake.jobs = jobs
    fake.comments = [a_comment(1)]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 1 and response_json is None
    assert err.startswith("launcher.py: refused: ") and reason in err
    assert not fake.sent("PATCH")


@pytest.mark.parametrize(
    ("execute", "expected"),
    [(running_execute(2), "running"), (waiting_execute(2), "queued")],
    ids=["replayed-running", "pending-steps-waiting"],
)
def test_the_status_of_a_job_as_github_lists_it_with_pending_steps(
    launcher, fake, capsys, tmp_path, execute, expected
):
    fake.jobs = [execute]
    fake.comments = [a_comment(1)]
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0 and response_json["execute"] == expected, err
    assert fake.comments[0]["body"] == a_body(a_row(status=expected, track=LINKS))


def test_the_track_is_published_without_primus_safes_key(launcher, fake, capsys, tmp_path):
    fake.comments = [a_comment(1)]
    code, response_json, err = publish_track(launcher, capsys, tmp_path, SAFE_API_KEY="")
    assert code == 0 and response_json["track"] == "added", err
    assert not [call for call in fake.calls if "/api/v1" in call["path"]]
    assert all(KEY not in json.dumps(call["headers"]) for call in fake.calls)


def test_the_live_state_is_read_after_the_comment_and_just_before_the_write(
    launcher, fake, capsys, tmp_path, monkeypatch
):
    fake.comments = [a_comment(1)]
    answer = fake.answer

    def execute_starts_while_the_comment_is_read(method, path, query):
        if path.endswith("/comments"):
            fake.jobs = [STARTED]
        return answer(method, path, query)

    monkeypatch.setattr(fake, "answer", execute_starts_while_the_comment_is_read)
    code, response_json, err = publish_track(launcher, capsys, tmp_path)
    assert code == 0 and response_json["execute"] == "running", err
    assert fake.steps() == [
        "GET /issues/5/comments",
        f"GET /actions/runs/{RUN_ID}",
        f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
        "PATCH /issues/comments/1",
    ]
    assert fake.comments[0]["body"] == a_body(a_row(status="running", track=LINKS))


def test_two_runs_of_one_request_each_keep_the_others_row(launcher, fake, capsys, tmp_path):
    tagged = (f"`{SCHEMA}` `run:gemm` (m=6)", f"`{SCHEMA}` `run:gemm-large` (m=4096)")
    fake.comments = [a_comment(1, body=a_body(a_row(tagged[0]), a_row(tagged[1])))]
    fake.jobs = [STARTED]
    code, _, err = publish_track(launcher, capsys, tmp_path, CAMPAIGN_PAYLOAD=a_payload(slug="gemm-large"))
    assert code == 0, err
    other_links = LINKS.replace(RUN_ID, "987654321").replace("id=w-1", "id=w-2")
    fake.run, fake.jobs = {**fake.run, "id": 987654321}, [an_execute()]
    code, _, err = publish_track(
        launcher, capsys, tmp_path, GITHUB_RUN_ID="987654321", WORKLOAD_ID="w-2", CAMPAIGN_PAYLOAD=a_payload()
    )
    assert code == 0, err
    assert fake.comments[0]["body"] == a_body(
        a_row(tagged[0], status="queued", track=other_links),
        a_row(tagged[1], status="running", track=LINKS),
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
def test_track_links_with_a_wrong_environment_write_nothing(launcher, fake, capsys, tmp_path, env):
    code, response_json, err = publish_track(launcher, capsys, tmp_path, **env)
    assert code == 2 and response_json is None and err and fake.calls == []


@pytest.mark.parametrize(
    "sizes",
    [
        {"cpu": 16, "memory_gi": "128", "shared_memory_gi": 32.0},
        {"cpu": "16", "memory_gi": 128, "shared_memory_gi": "32", "ephemeral_storage_gi": None},
        {"cpu": "16", "memory_gi": "128.0", "shared_memory_gi": "32", "ephemeral_storage_gi": ""},
    ],
    ids=["numbers", "strings-null", "strings-empty"],
)
def test_pod_sizes_come_from_inputs_or_defaults(launcher, fake, capsys, tmp_path, stack, sizes):
    given = inputs(workspace=WORKSPACES[1], timeout_minutes="300", **sizes)
    code, response_json, err, _ = provision(launcher, capsys, tmp_path, stack, given)
    assert code == 0, err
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
def test_inputs_outside_the_config_start_nothing(launcher, fake, capsys, tmp_path, stack, given, reason):
    code, response_json, err, output = provision(launcher, capsys, tmp_path, stack, inputs(**given))
    assert code == 1 and response_json is None and output == ""
    assert err.strip() == f"launcher.py: refused: {reason}"
    assert {call["method"] for call in fake.calls} <= {"GET"}


@pytest.mark.parametrize("variable", ["SHEPHERD_INPUTS_JSON", "SHEPHERD_INPUTS"])
def test_inputs_that_are_not_an_object_start_nothing(launcher, fake, capsys, tmp_path, stack, variable):
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack, **{variable: "[1]"})
    assert code == 2 and f"{variable} is not a JSON object" in err and fake.calls == []


def test_the_inputs_are_read_from_their_former_variable_too(launcher, fake, capsys, tmp_path, stack):
    given = json.dumps(inputs(workspace=WORKSPACES[1]))
    code, response_json, err, _ = provision(launcher, capsys, tmp_path, stack, SHEPHERD_INPUTS=given)
    assert code == 0, err
    assert response_json["workspace"] == WORKSPACES[1]


@pytest.mark.parametrize(
    "missing", ["GH_TOKEN", "SAFE_API_KEY", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT"]
)
def test_a_provision_without_its_environment_says_what_is_missing(
    launcher, fake, capsys, tmp_path, stack, missing
):
    code, response_json, err, _ = provision(launcher, capsys, tmp_path, stack, **{missing: ""})
    assert code == 2 and response_json is None and f"needs {missing}" in err and fake.calls == []


@pytest.mark.parametrize(("run_id", "attempt"), [("0", "1"), ("12a", "1"), (RUN_ID, "0"), (RUN_ID, "x")])
def test_a_provision_in_a_run_that_is_not_one_starts_nothing(
    launcher, fake, capsys, tmp_path, stack, run_id, attempt
):
    code, _, err, _ = provision(
        launcher, capsys, tmp_path, stack, GITHUB_RUN_ID=run_id, GITHUB_RUN_ATTEMPT=attempt
    )
    assert code == 2 and "GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT" in err and fake.calls == []


def test_active_pods_are_counted_across_workspaces(launcher, fake, capsys, tmp_path, stack):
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
    code, response_json, err, _ = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=3)
    )
    assert code == 0, err
    fake.calls.clear()
    fake.listed[WORKSPACES[1]].append({"displayName": "shepherd-17-3", "phase": "Running"})
    code, response_json, err, output = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=3)
    )
    assert code == 1 and output == ""
    assert err.strip() == "launcher.py: refused: 3 pods run, and max_concurrent is 3"
    listed = [parse_qs(urlsplit(call["url"]).query) for call in fake.sent("GET", "/api/v1/workloads")]
    assert listed == [
        {"limit": ["1000"], "offset": ["0"], "workspaceId": [workspace]} for workspace in WORKSPACES
    ]
    assert [call["method"] for call in fake.calls] == ["GET", "GET"]


def test_the_pods_that_run_are_counted_on_every_page_of_a_workspace(launcher, fake, capsys, tmp_path, stack):
    ended = [{"displayName": f"shepherd-{run}-1", "phase": "Succeeded"} for run in range(1, 1001)]
    fake.listed[WORKSPACES[0]] = ended + [{"displayName": "shepherd-2000-1", "phase": "Running"}]
    code, _, err, _ = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=1)
    )
    assert code == 1 and err.strip() == "launcher.py: refused: 1 pods run, and max_concurrent is 1"
    offsets = [
        parse_qs(urlsplit(call["url"]).query)["offset"] for call in fake.sent("GET", "/api/v1/workloads")
    ]
    assert offsets == [["0"], ["1000"], ["0"]]


def test_pods_that_cannot_be_counted_are_not_started(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (503, {"message": f"down, {KEY}"})
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and "could not count the running pods: GET /api/v1/workloads: 503" in err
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
def test_a_list_of_pods_that_may_not_be_whole_starts_nothing(launcher, fake, capsys, tmp_path, stack, listed):
    fake.answers[("GET", "/api/v1/workloads")] = (200, listed)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert "could not count the running pods: GET /api/v1/workloads: not a whole list of workloads" in err
    assert [call["method"] for call in fake.calls] == ["GET"]


def test_an_empty_list_of_pods_may_have_no_items(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (200, {"totalCount": 0, "items": None})
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err


def test_the_image_is_the_one_the_stack_pins_by_digest(launcher, fake, capsys, tmp_path):
    unpinned = tmp_path / "unpinned.json"
    unpinned.write_text(json.dumps({"aiter_image": "registry.example/aiter:latest"}))
    code, response_json, err, _ = provision(launcher, capsys, tmp_path, unpinned)
    assert code == 2 and response_json is None and "pinned by digest" in err and fake.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        {"runner": {"id": 7}, "encoded_jit_config": "abc'\nrm -rf /;'"},
        {"runner": {"id": 7}, "encoded_jit_config": ""},
        {"runner": {"id": 7}},
    ],
    ids=["shell", "empty", "missing"],
)
def test_non_base64_registration_removes_runner(launcher, fake, capsys, tmp_path, stack, answer):
    fake.answers[("POST", "generate-jitconfig")] = (201, answer)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert "is not base64; removed runner 7" in err and "rm -rf" not in err
    assert fake.steps()[-2:] == ["POST /actions/runners/generate-jitconfig", "DELETE /actions/runners/7"]
    assert not fake.sent("POST", "/api/v1/workloads")


def test_a_pod_safe_does_not_start_removes_its_runner(launcher, fake, capsys, tmp_path, stack):
    echoed = {"message": f"refused {REGISTRATION} and {STORED} with {KEY} and {TOKEN}"}
    fake.answers[("POST", "/api/v1/workloads")] = (500, echoed)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert err.startswith("launcher.py: refused: POST /api/v1/workloads: 500 ")
    assert err.strip().endswith("; removed runner 7") and "***" in err
    label = fake.sent("POST", "generate-jitconfig")[0]["body"]["name"]
    assert fake.steps()[-3:] == [
        "POST /api/v1/workloads",
        f"DELETE /api/v1/secrets/{label}",
        "DELETE /actions/runners/7",
    ]


@pytest.mark.parametrize("step", ["generate-jitconfig", "/api/v1/secrets"])
def test_a_credential_call_that_fails_says_only_its_status(launcher, fake, capsys, tmp_path, stack, step):
    fake.answers[("POST", step)] = (500, {"message": "echoed credential material"})
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "echoed" not in err
    assert f"{step}: 500" in err
    assert not fake.sent("POST", "/api/v1/workloads")


@pytest.mark.parametrize(
    "secret_id",
    ["", "other-secret", "shepherd-jit-000000000000", "../secrets", "SHEPHERD-JIT-x", "x" * 64],
    ids=["empty", "other", "other-nonce", "path", "upper", "long"],
)
def test_wrong_secret_id_removes_runner(launcher, fake, capsys, tmp_path, stack, secret_id):
    fake.secret = secret_id
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "SaFE named no secret id" in err
    assert err.strip().endswith("; removed runner 7")
    assert not fake.sent("POST", "/api/v1/workloads") and not fake.sent("DELETE", "/api/v1/secrets")


def test_a_secret_id_may_carry_a_suffix_safe_gives_it(launcher, fake, capsys, tmp_path, stack):
    fake.secret = "{name}-x7k2p"
    code, response_json, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err
    assert response_json["secret_id"] == response_json["runner_label"] + "-x7k2p"
    assert output.endswith(f"secret_id={response_json['runner_label']}-x7k2p\n")


@pytest.mark.parametrize(
    "workload_id",
    ["", None, 7, "w-1\nrunner_label=shepherd-jit-000000000000", "../workloads", "-w"],
    ids=["empty", "null", "number", "newline", "path", "dash"],
)
def test_missing_workload_id_removes_runner_without_outputs(
    launcher, fake, capsys, tmp_path, stack, workload_id
):
    fake.answers[("POST", "/api/v1/workloads")] = (200, {"workloadId": workload_id})
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "SaFE named no workload id" in err
    assert err.strip().endswith("; removed runner 7") and "\nrunner_label" not in err
    assert fake.steps()[-1] == "DELETE /actions/runners/7" and not fake.sent("POST", WAKE_DISPATCH)


def test_outputs_that_cannot_be_written_remove_the_pod_and_the_runner(
    launcher, fake, capsys, tmp_path, stack
):
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack, GITHUB_OUTPUT=str(tmp_path / "no/such"))
    assert code == 1 and "could not write the outputs" in err
    label = fake.sent("POST", "generate-jitconfig")[0]["body"]["name"]
    assert err.strip().endswith(f"; removed workload w-1; removed secret {label}; removed runner 7")
    # The wake already dispatched finds the run ended when its timer is up, and resumes nothing.
    assert fake.steps()[-4:] == [
        f"POST {WAKE_DISPATCH}",
        "DELETE /api/v1/workloads/w-1",
        f"DELETE /api/v1/secrets/{label}",
        "DELETE /actions/runners/7",
    ]


@pytest.mark.parametrize(
    "answer",
    [(403, {"message": "Resource not accessible by integration"}), OSError("connection reset")],
    ids=["refused", "unreachable"],
)
def test_a_queue_timeout_wake_that_is_not_dispatched_undoes_the_pod_and_the_runner(
    launcher, fake, capsys, tmp_path, stack, answer
):
    fake.answers[("POST", WAKE_DISPATCH)] = answer
    code, response_json, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and response_json is None and output == ""
    label = fake.sent("POST", "generate-jitconfig")[0]["body"]["name"]
    assert f"POST /repos/r/r{WAKE_DISPATCH}" in err
    assert err.strip().endswith(f"; removed workload w-1; removed secret {label}; removed runner 7")
    assert fake.steps()[-4:] == [
        f"POST {WAKE_DISPATCH}",
        "DELETE /api/v1/workloads/w-1",
        f"DELETE /api/v1/secrets/{label}",
        "DELETE /actions/runners/7",
    ]


def test_a_started_run_and_pod_are_tracked_in_the_step_summary(launcher, fake, capsys, tmp_path, stack):
    summary = tmp_path / "summary.md"
    code, response_json, err, _ = provision(
        launcher, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(summary)
    )
    assert code == 0, err
    assert summary.read_text() == (
        f"Track: [{RUN_ID}]({SERVER}/r/r/actions/runs/{RUN_ID}) · "
        "[pod](https://global.primus-safe.amd.com/training/detail?id=w-1)\n"
    )


def test_unwritable_summary_does_not_undo_provision(launcher, fake, capsys, tmp_path, stack):
    code, response_json, err, output = provision(
        launcher, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(tmp_path / "no/such")
    )
    assert code == 0 and response_json["workload_id"] in output
    assert "could not write the step summary" in err
    assert not fake.sent("DELETE")


def test_what_could_not_be_undone_is_said(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "/api/v1/workloads")] = (500, b"")
    fake.answers[("DELETE", "/actions/runners/7")] = (500, b"gone wrong")
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and err.strip().endswith(
        "; could not remove runner 7: DELETE /repos/r/r/actions/runners/7: 500 gone wrong"
    )


def test_no_key_or_registration_is_printed_whatever_fails(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "generate-jitconfig")] = OSError(f"connection reset for {TOKEN}")
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and err.strip() == (
        "launcher.py: refused: POST /repos/r/r/actions/runners/generate-jitconfig: connection reset for ***"
    )


def a_cancel(**more):
    return {"type": "cancel_safe_workload", "workload_id": "w-9", "run_id": RUN_ID, "attempt": "2", **more}


ONE_CANCEL = [
    "GET /api/v1/workloads/w-9",
    f"GET /actions/runs/{RUN_ID}",
    f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
    f"POST /actions/runs/{RUN_ID}/cancel",
    f"GET /actions/runs/{RUN_ID}",
    f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
    "GET /api/v1/workloads/w-9",
    "DELETE /api/v1/workloads/w-9",
]


def hours_ago(hours):
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
    return when.strftime("%Y-%m-%dT%H:%M:%S")


def test_cancel_deletes_pod_once_run_has_ended(launcher, fake, capsys, tmp_path):
    calls = [a_cancel(reason="Pending 7 hours"), {**a_cancel(), "type": "cancel-safe-workload"}]
    code, response_json, _ = cancel(launcher, capsys, tmp_path, calls[:1] + [{"type": "noop"}])
    assert code == 0 and response_json["refused"] == []
    assert fake.steps() == ONE_CANCEL
    listed = fake.sent("GET", "/jobs")[0]
    assert parse_qs(urlsplit(listed["url"]).query) == {"per_page": ["100"]}
    assert response_json["cancelled"] == [
        {
            "workload_id": "w-9",
            "name": f"shepherd-{RUN_ID}-2",
            "workspace": WORKSPACES[0],
            "run_id": RUN_ID,
            "attempt": 2,
            "run": "cancelled",
        }
    ]
    fake.calls.clear()
    code, response_json, _ = cancel(launcher, capsys, tmp_path, calls[1:])
    assert code == 0 and response_json["cancelled"][0]["run"] == "had ended"
    assert not fake.sent("POST", "/cancel") and len(fake.sent("DELETE")) == 1


@pytest.mark.parametrize(
    "workload",
    [
        {"phase": "Pending", "creationTime": hours_ago(6.1)},
        {"phase": "Pending", "creationTime": "2020-01-01T00:00:00Z"},
        {"phase": "Pending", "creationTime": hours_ago(6.1) + "+00:00"},
        {"phase": "Failed", "creationTime": hours_ago(0.1), "startTime": hours_ago(0.05)},
        {"phase": "Evicted", "startTime": hours_ago(1)},
    ],
    ids=["pending-6h-short", "pending-z", "pending-offset", "failed", "evicted"],
)
def test_a_pod_pending_6_hours_failed_or_evicted_may_be_cancelled(launcher, fake, capsys, tmp_path, workload):
    fake.workload = {**fake.workload, **workload}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and response_json["refused"] == []
    assert fake.steps() == ONE_CANCEL


@pytest.mark.parametrize("seconds", [359 * 60, 360 * 60 - 5], ids=["359-minutes", "just-under-360-minutes"])
def test_a_pod_pending_up_to_360_minutes_is_not_cancelled(launcher, fake, capsys, tmp_path, seconds):
    fake.workload = {**fake.workload, "creationTime": hours_ago(seconds / 3600)}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and "Pending for less than 6 hours" in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_a_pod_pending_just_over_360_minutes_may_be_cancelled(launcher, fake, capsys, tmp_path):
    fake.workload = {**fake.workload, "creationTime": hours_ago(6 + 1 / 3600)}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and response_json["refused"] == []
    assert fake.steps() == ONE_CANCEL


@pytest.mark.parametrize(
    ("workload", "why"),
    [
        ({"phase": "Pending", "creationTime": hours_ago(5.9)}, "Pending for less than 6 hours"),
        ({"phase": "Pending", "creationTime": hours_ago(7) + "-02:00"}, "Pending for less than 6 hours"),
        ({"phase": "Pending", "startTime": hours_ago(7)}, "started"),
        ({"phase": "Pending", "creationTime": "yesterday"}, "no creationTime"),
        ({"phase": "Pending", "creationTime": None}, "no creationTime"),
        ({"phase": "Running"}, "is Running"),
        ({"phase": "Running", "pods": [{"phase": "Failed", "failedMessage": "Evicted"}]}, "is Running"),
        ({"phase": "NotReady"}, "is NotReady"),
        ({"phase": "Succeeded"}, "is Succeeded"),
        ({"phase": "Stopped"}, "is Stopped"),
    ],
    ids=lambda value: None,
)
def test_a_pod_that_is_not_stuck_or_failed_is_not_cancelled(launcher, fake, capsys, tmp_path, workload, why):
    fake.workload = {**fake.workload, **workload}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["cancelled"] == [] and why in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


@pytest.mark.parametrize(
    "jobs",
    [
        [{"name": "execute", "status": "in_progress", "conclusion": None, "runner_name": "shepherd-jit-x"}],
        [{"name": "execute", "status": "completed", "conclusion": "failure", "runner_name": "x"}],
        [{"name": "execute", "status": "queued", "conclusion": None, "runner_name": "shepherd-jit-x"}],
        [{"name": "execute", "status": "queued", "conclusion": None, "runner_id": 5}],
        [{"name": "execute", "status": "queued", "steps": [{"status": "in_progress"}]}],
        [running_execute(2)],
        [{"name": "execute", "status": "queued", "steps": [{"status": "unknown"}]}],
        [{"name": "provision", "status": "completed", "conclusion": "success", "runner_name": "r"}],
        [{"name": "execute", "status": "queued"}, {"name": "execute", "status": "queued"}],
    ],
    ids=[
        "running",
        "ran",
        "taken",
        "runner-id",
        "stepped",
        "replayed-running",
        "unknown-step",
        "missing",
        "twice",
    ],
)
def test_an_attempt_whose_campaign_started_or_is_unknown_is_not_cancelled(
    launcher, fake, capsys, tmp_path, jobs
):
    fake.jobs = jobs
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["cancelled"] == []
    assert "execute" in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_a_campaign_whose_steps_are_all_pending_is_unstarted_and_may_be_cancelled(
    launcher, fake, capsys, tmp_path
):
    fake.jobs = [waiting_execute(2)]
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and response_json["refused"] == []
    assert fake.steps() == ONE_CANCEL


def test_a_list_of_jobs_that_is_not_whole_cancels_nothing(launcher, fake, capsys, tmp_path):
    fake.answers[("GET", "/jobs")] = (200, {"total_count": 9, "jobs": fake.jobs})
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and "not a whole list of jobs" in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_pod_of_run_cancelled_before_start_may_be_deleted(launcher, fake, capsys, tmp_path):
    fake.run = {**fake.run, "status": "completed", "conclusion": "cancelled"}
    fake.jobs = [{"name": "execute", "status": "completed", "conclusion": "cancelled", "runner_name": None}]
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and response_json["cancelled"][0]["run"] == "had ended"
    assert not fake.sent("POST") and len(fake.sent("DELETE", "/api/v1/workloads/w-9")) == 1


@pytest.mark.parametrize(
    ("run", "reason"),
    [
        ({"run_attempt": 3}, f"run {RUN_ID} has attempt 3 as its latest, not 2"),
        ({"status": "completed", "conclusion": "failure"}, f"run {RUN_ID} ended 'failure', not cancelled"),
    ],
    ids=["later-attempt", "ended-otherwise"],
)
def test_a_run_that_has_moved_on_or_ended_otherwise_keeps_its_pod(
    launcher, fake, capsys, tmp_path, run, reason
):
    fake.run = {**fake.run, **run}
    if run.get("status") == "completed":
        fake.jobs[1] = {**fake.jobs[1], "status": "completed", "conclusion": "cancelled"}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["refused"][0]["reason"] == reason
    assert not fake.sent("POST") and not fake.sent("DELETE")


@pytest.mark.parametrize(
    "answer",
    [(202, {}), (409, {"message": "Cannot cancel a workflow run that is completed."})],
    ids=["accepted", "conflict"],
)
def test_run_not_ended_after_cancel_keeps_pod_for_later_pass(launcher, fake, capsys, tmp_path, answer):
    fake.cancel_ends_run = False
    fake.answers[("POST", "/cancel")] = answer
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["cancelled"] == []
    assert "has not ended yet" in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE")
    del fake.answers[("POST", "/cancel")]
    fake.run = {**fake.run, "status": "completed", "conclusion": "cancelled"}
    fake.jobs[1] = {**fake.jobs[1], "status": "completed", "conclusion": "cancelled"}
    fake.calls.clear()
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and response_json["cancelled"][0]["run"] == "had ended"
    assert len(fake.sent("DELETE", "/api/v1/workloads/w-9")) == 1


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        ({"run": {"path": ".github/workflows/other.yml"}}, f"run {RUN_ID} is not a run of run-on-safe.yml"),
        ({"run": {"run_attempt": 3}}, "has attempt 3 as its latest, not 2"),
        ({"run": {"display_title": "campaign #6 gemm x1"}}, "is not a campaign of issue 5"),
        ({"run": {"head_branch": "feature"}}, "is not a dispatched run of main in r/r"),
        ({"run": {"conclusion": "success"}}, "ended 'success', not cancelled"),
        ({"jobs": {"runner_name": "shepherd-jit-x"}}, "its job execute has started"),
        ({"workload": {"displayName": f"shepherd-{RUN_ID}-3"}}, "not shepherd-"),
        ({"workload": {"workspaceId": WORKSPACES[1]}}, f"moved to '{WORKSPACES[1]}'"),
        ({"workload": {"workspaceId": "elsewhere"}}, "not one of allowed_workspaces"),
        ({"workload": {"phase": "Running", "startTime": hours_ago(0)}}, "is Running"),
    ],
    ids=[
        "run",
        "new-attempt",
        "other-issue",
        "other-branch",
        "not-cancelled",
        "taken",
        "name",
        "moved",
        "workspace",
        "started",
    ],
)
def test_what_changed_while_the_run_was_cancelled_deletes_nothing(
    launcher, fake, capsys, tmp_path, after, reason
):
    original = fake.answer

    def answer(method, path, query):
        if fake.sent("POST", "/cancel") and method == "GET":
            fake.run = {**fake.run, **after.get("run", {})}
            fake.workload = {**fake.workload, **after.get("workload", {})}
            fake.jobs[1] = {**fake.jobs[1], **after.get("jobs", {})}
        return original(method, path, query)

    fake.answer = answer
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and reason in response_json["refused"][0]["reason"]
    assert len(fake.sent("POST", "/cancel")) == 1 and not fake.sent("DELETE")


def test_one_refused_cancel_does_not_stop_the_others(launcher, fake, capsys, tmp_path):
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel(attempt="x"), a_cancel()])
    assert code == 1 and [entry["call"] for entry in response_json["refused"]] == [0]
    assert len(response_json["cancelled"]) == 1 and len(fake.sent("DELETE")) == 1


@pytest.mark.parametrize(
    ("call", "workload", "run", "reason"),
    [
        ({"workload_id": "../workloads"}, None, None, "workload_id '../workloads' is not a workload's id"),
        ({"workload_id": "-x"}, None, None, "workload_id '-x' is not a workload's id"),
        ({"workload_id": 5}, None, None, "workload_id 5 is not a workload's id"),
        ({"run_id": None}, None, None, "run_id None is not a run's id"),
        ({"run_id": "0"}, None, None, "run_id '0' is not a run's id"),
        ({"run_id": "12a"}, None, None, "run_id '12a' is not a run's id"),
        ({"run_id": True}, None, None, "run_id True is not a run's id"),
        ({"attempt": None}, None, None, "attempt None is not a run's attempt"),
        ({"attempt": "0"}, None, None, "attempt '0' is not a run's attempt"),
        ({"attempt": 2}, None, None, "attempt 2 is not a run's attempt"),
        (
            {},
            {"displayName": "training-job", "workspaceId": WORKSPACES[0]},
            None,
            f"workload w-9 is 'training-job', not shepherd-{RUN_ID}-2",
        ),
        (
            {},
            {"displayName": f"shepherd-{RUN_ID}-1", "workspaceId": WORKSPACES[0]},
            None,
            f"workload w-9 is 'shepherd-{RUN_ID}-1', not shepherd-{RUN_ID}-2",
        ),
        (
            {},
            {"displayName": f"shepherd-{RUN_ID}-2", "workspaceId": "elsewhere"},
            None,
            "workload w-9 is in 'elsewhere', not one of allowed_workspaces",
        ),
        (
            {},
            None,
            {"path": ".github/workflows/fortnightly-release.lock.yml"},
            f"run {RUN_ID} is not a run of run-on-safe.yml",
        ),
        ({}, None, {"id": 1}, f"run {RUN_ID} is not a run of run-on-safe.yml"),
        ({}, None, {"run_attempt": 1}, f"run {RUN_ID} has attempt 1 as its latest, not 2"),
        ({}, None, {"run_attempt": None}, f"run {RUN_ID} has attempt None as its latest, not 2"),
    ],
    ids=lambda value: None,
)
def test_a_cancel_deletes_nothing_but_the_pod_of_that_run_attempt(
    launcher, fake, capsys, tmp_path, call, workload, run, reason
):
    fake.workload = workload or fake.workload
    fake.run = {**fake.run, **(run or {})}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel(**call)])
    assert code == 1 and response_json == {"cancelled": [], "refused": [{"call": 0, "reason": reason}]}
    assert not fake.sent("DELETE") and not fake.sent("POST")


@pytest.mark.parametrize(
    ("run", "reason"),
    [
        ({"display_title": "campaign #6 gemm x1"}, "is not a campaign of issue 5"),
        ({"display_title": "campaign #56 gemm x1"}, "is not a campaign of issue 5"),
        ({"display_title": "nightly"}, "is not a campaign of issue 5"),
        ({"display_title": None}, "is not a campaign of issue 5"),
        ({"event": "workflow_run"}, "is not a dispatched run of main in r/r"),
        ({"head_branch": "feature"}, "is not a dispatched run of main in r/r"),
        ({"head_repository": {"full_name": "fork/r"}}, "is not a dispatched run of main in r/r"),
        ({"head_repository": None}, "is not a dispatched run of main in r/r"),
    ],
    ids=[
        "other-issue",
        "issue-prefix",
        "no-issue",
        "untitled",
        "not-dispatched",
        "other-branch",
        "fork",
        "no-head",
    ],
)
def test_a_cancel_acts_only_on_a_dispatched_campaign_of_main_for_its_issue(
    launcher, fake, capsys, tmp_path, run, reason
):
    fake.run = {**fake.run, **run}
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["cancelled"] == []
    (refused,) = response_json["refused"]
    assert refused["call"] == 0 and refused["reason"].startswith(f"run {RUN_ID} {reason}")
    assert not fake.sent("DELETE") and not fake.sent("POST") and not fake.sent("GET", "/jobs")


def test_the_issue_a_cancel_acts_for_is_the_workflows_not_the_agents(launcher, fake, capsys, tmp_path):
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel(issue="5")], ISSUE="6")
    assert code == 1 and response_json["cancelled"] == []
    assert "is not a campaign of issue 6" in response_json["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


@pytest.mark.parametrize("staged", ["true", ""], ids=["staged", "live"])
@pytest.mark.parametrize("issue", ["", "0", "05", "5\n", "#5", "x"])
def test_a_cancel_without_the_issue_it_runs_for_does_nothing(launcher, fake, capsys, tmp_path, issue, staged):
    code, response_json, err = cancel(
        launcher, capsys, tmp_path, [a_cancel()], ISSUE=issue, GH_AW_SAFE_OUTPUTS_STAGED=staged
    )
    assert code == 2 and response_json is None and "ISSUE" in err and fake.calls == []


def test_a_run_github_does_not_know_deletes_nothing(launcher, fake, capsys, tmp_path):
    fake.answers[("GET", f"/actions/runs/{RUN_ID}")] = (404, {"message": "Not Found"})
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and response_json["refused"][0]["reason"].startswith(
        f"GET /repos/r/r/actions/runs/{RUN_ID}: 404"
    )
    assert not fake.sent("DELETE")


def test_a_staged_cancel_does_nothing(launcher, fake, capsys, tmp_path):
    code, response_json, _ = cancel(
        launcher, capsys, tmp_path, [a_cancel()], GH_AW_SAFE_OUTPUTS_STAGED="true"
    )
    assert code == 0 and response_json == {
        "cancelled": [{"staged": True, "workload_id": "w-9"}],
        "refused": [],
    }
    assert fake.calls == []


def test_cancel_job_runs_launcher_after_clean_detection(launcher):
    front = yaml.safe_load(RUN_ON_SAFE.read_text().split("---\n")[1])
    job = front["safe-outputs"]["jobs"]["cancel-safe-workload"]
    assert job["if"] == "needs.detection.outputs.detection_conclusion == 'success'"
    assert job["max"] == launcher.MAX_CANCEL_CALLS == 32
    required = {name for name, given in job["inputs"].items() if given.get("required")}
    assert required == {"workload_id", "run_id", "attempt"}
    run = " ".join(job["steps"][-1]["run"].split())
    script, config = run.split("python3 -I ", 1)[1].split(" cancel --config ")
    assert (REPOSITORY / script) == SCRIPT and (REPOSITORY / config) == CONFIG and CONFIG.is_file()


@pytest.mark.parametrize("staged", ["true", ""], ids=["staged", "live"])
def test_more_cancels_than_the_job_allows_do_nothing_at_all(launcher, fake, capsys, tmp_path, staged):
    calls = [a_cancel(workload_id=f"w-{call_index}") for call_index in range(33)]
    code, response_json, _ = cancel(launcher, capsys, tmp_path, calls, GH_AW_SAFE_OUTPUTS_STAGED=staged)
    assert code == 1 and response_json["cancelled"] == [] and len(response_json["refused"]) == 33
    assert all(
        "33 cancel_safe_workload calls, more than 32" in each["reason"] for each in response_json["refused"]
    )
    assert fake.calls == []


def test_only_cancel_calls_count_toward_the_most_the_job_allows(launcher, fake, capsys, tmp_path):
    calls = [a_cancel(workload_id=f"w-{call_index}") for call_index in range(16)]
    calls += [
        {**a_cancel(workload_id=f"x-{call_index}"), "type": "cancel-safe-workload"}
        for call_index in range(16)
    ]
    calls += [{"type": "noop", "message": "m"}, {"type": "run_on_safe", "workload_id": "w-0"}] * 8
    code, response_json, _ = cancel(launcher, capsys, tmp_path, calls, GH_AW_SAFE_OUTPUTS_STAGED="true")
    assert code == 0 and response_json["refused"] == [] and len(response_json["cancelled"]) == 32
    assert [each["workload_id"] for each in response_json["cancelled"]][15:17] == ["w-15", "x-0"]
    assert fake.calls == []


def test_as_many_cancels_as_the_job_allows_are_each_tried(launcher, fake, capsys, tmp_path):
    code, response_json, _ = cancel(launcher, capsys, tmp_path, [a_cancel()] * 32)
    assert (
        len(response_json["cancelled"]) + len(response_json["refused"]) == 32
        and len(response_json["cancelled"]) >= 1
    )
    assert not any("more than 32" in each["reason"] for each in response_json["refused"])
    assert fake.steps()[: len(ONE_CANCEL)] == ONE_CANCEL


def test_launcher_runs_isolated_with_nothing_to_cancel(tmp_path):
    output = tmp_path / "agent_output.json"
    output.write_text(json.dumps({"items": [{"type": "noop", "message": "x"}]}))
    process_result = subprocess.run(
        [sys.executable, "-I", SCRIPT, "cancel", "--config", a_config(tmp_path)],
        env={"PATH": os.environ["PATH"], "GH_AW_AGENT_OUTPUT": str(output)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert process_result.returncode == 0, process_result.stderr
    assert json.loads(process_result.stdout) == {"cancelled": [], "refused": []}


def test_a_provision_or_cancel_with_a_wrong_config_does_nothing(launcher, fake, capsys, tmp_path, stack):
    config = a_config(tmp_path, "---\nmcp-servers:\n  primus-safe:\n    url: http://safe.example/\n---\n")
    code, response_json, err, _ = provision(launcher, capsys, tmp_path, stack, config=config)
    assert code == 2 and response_json is None and "primus-safe" in err and fake.calls == []
    code, response_json, err = cancel(launcher, capsys, tmp_path, [a_cancel()], config)
    assert code == 2 and response_json is None and "primus-safe" in err and fake.calls == []


def test_safe_mcp_page_gives_resources_and_origin(safe_config):
    config = safe_config.read_resources(CONFIG)
    assert config == {**RESOURCES, "url": "https://global.primus-safe.amd.com"}


def test_a_json_block_is_the_first_of_the_page_or_of_its_section(safe_config, tmp_path):
    path = tmp_path / "page.md"
    path.write_text(
        '# Page\n\n```json\n{"first": 1}\n```\n\n## Other\n\n```json\n{"other": 2}\n```\n'
        '\n## Wanted\n\ntext\n\n```json\n{"wanted": 3}\n```\n\n```json\n{"later": 4}\n```\n'
        "\n## Empty\n\nno block\n\n## Last\n\n```json\n{}\n```\n"
    )
    assert safe_config.json_block(path) == {"first": 1}
    assert safe_config.json_block(path, "Wanted") == {"wanted": 3}
    with pytest.raises(ValueError, match="has no json block in 'Empty'"):
        safe_config.json_block(path, "Empty")
    with pytest.raises(ValueError, match="has no json block in 'Missing'"):
        safe_config.json_block(path, "Missing")


def test_resource_configuration_is_read_with_safe_origin(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(a_page(FRONTMATTER.replace("global.primus-safe", "Global.Primus-SaFE"), {"defaults": {}}))
    assert safe_config.read_resources(path) == {"defaults": {}, "url": "https://global.primus-safe.amd.com"}
    path.write_text(a_page(resources={"url": "https://evil.example"}))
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
def test_a_resource_configuration_that_is_not_whole_is_refused(launcher, tmp_path, change, wrong):
    for name in ("limits", "defaults"):
        if isinstance(change.get(name), dict):
            change = {name: {**RESOURCES[name], **change[name]}}
    with pytest.raises(ValueError, match=wrong):
        launcher.read_config(a_config(tmp_path, **change))


def test_a_page_without_its_resource_configuration_is_refused(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(FRONTMATTER + '\n```json\n{"max_concurrent": 1}\n```\n')
    with pytest.raises(ValueError, match="has no json block in 'Resource configuration'"):
        safe_config.read_resources(path)


def test_runner_script_runs_one_runner_without_github_api_calls():
    text = RUNNER_SCRIPT.read_text()
    assert subprocess.run(["sh", "-n", RUNNER_SCRIPT]).returncode == 0
    assert "pipefail" not in text and "[[" not in text
    assert "gh api" not in text and "api.github.com" not in text and "generate-jitconfig" not in text
    assert "docker" not in text and "env -i" not in text and "PATH=" not in text and "shared_nfs" not in text
    assert "sha256sum -c" in text and "tar --no-same-owner -xzf runner.tgz" in text
    assert "REGISTRATION" not in text and "--jitconfig" not in text and "launcher.py provision" in text


def a_runner_pack(tmp_path):
    """A runner release whose run.sh writes what it was given, and the tools that fetch it."""
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "run.sh").write_text(
        f'#!/bin/bash\n{{ echo "$RUNNER_ALLOW_RUNASROOT"; echo "$ACTIONS_RUNNER_INPUT_JITCONFIG"; echo "$PATH"; }} > {tmp_path}/seen\n'
    )
    (pack / "run.sh").chmod(0o755)
    subprocess.run(["tar", "-czf", tmp_path / "runner.tgz", "-C", pack, "."], check=True)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "curl").write_text(
        f'#!/bin/bash\nwhile [[ $1 != -o ]]; do shift; done\ncp {tmp_path}/runner.tgz "$2"\n'
    )
    (tools / "sha256sum").write_text("#!/bin/bash\ncat > /dev/null\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    return tools


def a_mounted_secret(tmp_path, text="abc+/=\n"):
    """A SaFE secret mounted as Kubernetes mounts one: every directory and file readable by anyone."""
    secrets = tmp_path / "etc/secrets"
    (secrets / "shepherd-jit-0123456789ab").mkdir(parents=True)
    jit = secrets / "shepherd-jit-0123456789ab/jitconfig"
    jit.write_text(text)
    secrets.chmod(0o755)
    return secrets, jit


def run_runner(tmp_path, tools, jit):
    path = f"{tools}:/opt/venv/bin:{os.environ['PATH']}"
    script = f"JIT_FILE='{jit}'\n" + RUNNER_SCRIPT.read_text()
    env = {**os.environ, "PATH": path, "TMPDIR": str(tmp_path)}
    return subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True), path


def test_runner_reads_registration_from_root_only_secret(tmp_path):
    tools = a_runner_pack(tmp_path)
    secrets, jit = a_mounted_secret(tmp_path)
    process_result, _ = run_runner(tmp_path, tools, jit)
    assert process_result.returncode == 0, process_result.stderr
    assert secrets.stat().st_mode & 0o777 == 0o700
    root, registration, seen = (tmp_path / "seen").read_text().split()
    assert (root, registration) == ("1", "abc+/=") and f"{tools}:/opt/venv/bin:" in seen


@pytest.mark.parametrize("broken", ["unrestricted", "missing", "empty"])
def test_runner_without_root_only_readable_secret_does_not_start(tmp_path, monkeypatch, broken):
    tools = a_runner_pack(tmp_path)
    secrets, jit = a_mounted_secret(tmp_path, "" if broken == "empty" else "abc+/=\n")
    if broken == "missing":
        jit.unlink()
    if broken == "unrestricted":
        (tools / "chmod").write_text("#!/bin/sh\nexit 1\n")
        (tools / "chmod").chmod(0o755)
    process_result, _ = run_runner(tmp_path, tools, jit)
    assert process_result.returncode != 0 and not (tmp_path / "seen").exists()
    assert "abc+/=" not in process_result.stdout + process_result.stderr


def cleanup(launcher, capsys, tmp_path, config=None, **env):
    config = config or a_config(tmp_path)
    environ = {"SAFE_API_KEY": KEY, "SECRET_ID": "shepherd-jit-0123456789ab", **env}
    code = launcher.main(["cleanup", "--config", str(config)], environ)
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    return code, json.loads(printed.out) if printed.out.strip() else None, printed.err


@pytest.mark.parametrize(
    ("secret_id", "answer", "secret_state"),
    [
        ("shepherd-jit-0123456789ab", None, "removed"),
        ("shepherd-jit-0123456789ab-x7k2p", None, "removed"),
        ("shepherd-jit-0123456789ab", (404, {"message": "not found"}), "absent"),
    ],
    ids=["removed", "suffixed", "gone"],
)
def test_a_cleanup_removes_the_runs_secret_with_safes_key_alone(
    launcher, fake, capsys, tmp_path, secret_id, answer, secret_state
):
    if answer:
        fake.answers[("DELETE", "/api/v1/secrets/" + secret_id)] = answer
    code, response_json, err = cleanup(launcher, capsys, tmp_path, SECRET_ID=secret_id)
    assert code == 0, err
    assert response_json == {"secret_id": secret_id, "secret": secret_state}
    (removed,) = fake.calls
    assert removed["method"] == "DELETE" and removed["url"] == f"{SAFE}/secrets/{secret_id}"
    assert removed["headers"]["Authorization"] == f"Bearer {KEY}"


def test_a_cleanup_safe_refuses_says_only_its_status(launcher, fake, capsys, tmp_path):
    fake.answers[("DELETE", "/api/v1/secrets/shepherd-jit-0123456789ab")] = (500, {"message": "echo"})
    code, response_json, err = cleanup(launcher, capsys, tmp_path)
    assert code == 1 and response_json is None and "500" in err and "echo" not in err


@pytest.mark.parametrize(
    "secret_id",
    [
        "",
        "other",
        "shepherd-jit-0123",
        "shepherd-jit-0123456789ab/../x",
        "shepherd-jit-0123456789AB",
        "x" * 64,
    ],
    ids=["empty", "other", "short", "path", "upper", "long"],
)
def test_a_cleanup_removes_no_secret_but_a_runners(launcher, fake, capsys, tmp_path, secret_id):
    code, response_json, err = cleanup(launcher, capsys, tmp_path, SECRET_ID=secret_id)
    assert code == 2 and response_json is None and "SECRET_ID" in err and fake.calls == []


def test_a_cleanup_needs_no_github_token(launcher, fake, capsys, tmp_path):
    code, _, err = cleanup(launcher, capsys, tmp_path, SAFE_API_KEY="")
    assert code == 2 and "needs SAFE_API_KEY" in err and fake.calls == []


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


def test_private_safe_ca_is_trusted_for_safe_only(launcher, private_tls):
    origin, ca = private_tls
    environ = {"GITHUB_REPOSITORY": "r/r", "GH_TOKEN": TOKEN, "SAFE_API_KEY": KEY, "GITHUB_API_URL": origin}
    apis = launcher.GitHubAndSafeClient({"url": origin}, environ)
    with pytest.raises(launcher.SafeRequestError, match="CERTIFICATE_VERIFY_FAILED"):
        apis.safe("GET", "/hello")
    apis = launcher.GitHubAndSafeClient({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": ca})
    assert apis.safe("GET", "/hello") == (200, {"ok": True})
    # The CA is SaFE's alone: GitHub keeps the system's trust, and neither follows a redirect.
    with pytest.raises(launcher.SafeRequestError, match="CERTIFICATE_VERIFY_FAILED"):
        apis.github("GET", "/hello")
    with pytest.raises(launcher.SafeRequestError, match=": 302"):
        apis.safe("GET", "/moved")
    with pytest.raises(ValueError, match="SHEPHERD_SAFE_CA"):
        launcher.GitHubAndSafeClient({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": "not a certificate"})
