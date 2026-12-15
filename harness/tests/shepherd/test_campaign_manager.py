import io
import json
import os
import subprocess
import sys
import threading
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
SHEPHERD = REPO / "harness/automations/shepherd"
SCRIPT = SHEPHERD / "scripts/campaign/manager.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"
TOKEN = "github-token"
CONFIG = {
    "campaign": {"timeout_minutes": 300},
    "runtime": {
        "hyperloom_sha": "f" * 40,
        "claude_version": "2.1.317",
        "effort": "high",
        "plateau_rounds": 3,
    },
    "limits": {
        "campaigns_per_request": 2,
        "campaigns_per_gpu": {"default": 1, "max": 4},
        "loop_hours": {"min": 1.5, "max": 4, "default": 2},
    },
    "results": {"created_within_hours": 72, "artifact_max_mb": 1},
}
SAFE_CONFIG_PATH = SHEPHERD / "workflows/shared/safe-mcp.md"
PLAYBOOK_PATH = SHEPHERD / "playbooks/optimize-and-deliver-kernels.md"
BRANCH_TIP_SHA = "c" * 40
TASK = "optimize-and-deliver-kernels"
MOVED = SCHEMA.replace("abc.json", "def.json")
CAMPAIGN_STEP = "Run campaigns as UID 65534"
POD_WAIT_STEP = "Wait for SaFE pod"
RUNNING_EXECUTE_JOB = {"status": "in_progress", "steps": [{"name": CAMPAIGN_STEP, "status": "in_progress"}]}


def execute_job(status, **steps):
    """A job execute of run-on-safe on its CPU runner, with each named step at its status: a status, or a
    (status, conclusion) pair."""
    listed = []
    for name, state in steps.items():
        status_of, conclusion = state if isinstance(state, tuple) else (state, None)
        listed.append({"name": name, "status": status_of, "conclusion": conclusion})
    return {"status": status, "runner_name": "aklr-shepherd-safe-1", "runner_id": 9, "steps": listed}


def pod_resources():
    section = SAFE_CONFIG_PATH.read_text().split("\n## Resource configuration\n", 1)[1].split("\n## ", 1)[0]
    return json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])


def block(value):
    return f"```json\n{json.dumps(value, indent=2)}\n```\n"


def configure(root, config):
    """Write the playbook's page, whose section "Task configuration" is the configuration."""
    (root / "playbook.md").write_text(
        f"# A playbook\n\n## Gate\n\n{block({'not': 'this'})}\n## Task configuration\n\nProse.\n\n"
        f"{block(config)}\n## Launch\n\n{block({'nor': 'this'})}"
    )


def schema_text(*ms):
    return json.dumps({"kernel": {"sources": []}, "workloads": [{"axes": {"m": m}} for m in ms]})


class FakeGitHubHandler(BaseHTTPRequestHandler):
    """GitHub's REST API for one repository, r/r: an issue, branch refs, the campaign workflow's runs and
    their artifacts, whose zip only the `gh` CLI fetches: zips["<run>/<name>"], or else zips["<run>"]."""

    def log_message(self, *args):
        pass

    def respond(self, code, body, headers=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def page(self, key, items, query, total=None):
        size, number = int(query.get("per_page", ["30"])[0]), int(query.get("page", ["1"])[0])
        page_items = items[(number - 1) * size : number * size]
        return self.respond(200, {"total_count": len(items) if total is None else total, key: page_items})

    def do_GET(self):
        state, url = self.server.state, urlsplit(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        token = self.headers.get("Authorization")
        state["calls"].append((path, query, token))
        if token != f"Bearer {TOKEN}":
            return self.respond(401, {"message": "Bad credentials"})
        path = path.removeprefix("/repos/r/r")
        if path == "/issues/5":
            return self.respond(200, state["issue"])
        if path.startswith("/contents/"):
            text = state["files"].get((query["ref"][0], path.removeprefix("/contents/")))
            if self.headers.get("Accept") != "application/vnd.github.raw+json":
                return self.respond(415, {"message": "asked for other than the file itself"})
            return self.respond(200, text.encode()) if text else self.respond(404, {})
        if path.startswith("/git/ref/heads/"):
            sha = state["branches"].get(path.removeprefix("/git/ref/heads/"))
            return self.respond(200, {"object": {"sha": sha}}) if sha else self.respond(404, {})
        if path == "/actions/workflows/run-on-safe.yml/runs" and "repeat" in state:
            counted = {} if state.get("uncounted") else {"total_count": 10**6}
            return self.respond(200, {**counted, "workflow_runs": state["repeat"]})
        if path == "/actions/workflows/run-on-safe.yml/runs":
            # Like GitHub, a filtered listing pages through no more than its first 1000 runs.
            if "created" in query and int(query["page"][0]) > 10:
                return self.respond(422, {"message": "Only the first 1000 results are available."})
            return self.page("workflow_runs", state["runs"], query, state.get("total", len(state["runs"])))
        if path.startswith("/actions/runs/") and path.endswith("/jobs"):
            run_id = path.split("/")[3]
            jobs = [{"name": "provision", "status": state.get("provisions", {}).get(run_id, "completed")}]
            jobs += [
                {"name": f"other-{index}", "status": "completed"} for index in range(state.get("others", 0))
            ]
            if run_id not in state.get("unprovisioned", ()):
                wait = state.get("waits", {}).get(run_id, RUNNING_EXECUTE_JOB)
                jobs.append({"name": "execute", **({"status": wait} if isinstance(wait, str) else wait)})
            jobs = [{"id": index, **job} for index, job in enumerate(jobs)]
            return self.page("jobs", jobs, query)
        if path.startswith("/actions/runs/") and path.endswith("/artifacts"):
            run_id = path.split("/")[3]
            artifacts = [{"id": int(run_id) * 1000 + index, "name": name,
                          "size_in_bytes": state.get("sizes", {}).get(f"{run_id}/{name}",
                                                        len(artifact_zip(state, run_id, name) or b""))}
                         for index, name in enumerate(state["artifacts"].get(run_id, []))]  # fmt: skip
            return self.page("artifacts", artifacts, query)
        if path.startswith("/actions/artifacts/") and path.endswith("/zip"):
            if self.headers.get("User-Agent") != "fake-gh":
                return self.respond(403, {"message": "an artifact's zip is fetched through gh"})
            run_id, index = divmod(int(path.split("/")[3]), 1000)
            packed = artifact_zip(state, str(run_id), state["artifacts"][str(run_id)][index])
            return self.respond(200, packed) if packed is not None else self.respond(404, {})
        return self.respond(404, {"message": path})


def artifact_zip(state, run_id, name):
    return state["zips"].get(f"{run_id}/{name}", state["zips"].get(run_id))


GH = """#!{python}
import json, os, sys, urllib.request
with open({log!r}, "a") as log:
    log.write(json.dumps({{"argv": sys.argv[1:], "token": os.environ.get("GH_TOKEN")}}) + "\\n")
if sys.argv[1:2] != ["api"] or len(sys.argv) != 3 or sys.argv[2].startswith("/"):
    sys.exit("fake gh: not `gh api <path>`")
request = urllib.request.Request(os.environ["GITHUB_API_URL"] + "/" + sys.argv[2])
request.add_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
request.add_header("User-Agent", "fake-gh")
try:
    with urllib.request.urlopen(request) as response:
        sys.stdout.buffer.write(response.read())
except urllib.error.HTTPError as error:
    sys.exit("gh: HTTP " + str(error.code))
"""


@pytest.fixture
def fake(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHubHandler)
    server.state = {
        "calls": [],
        "issue": {"state": "open", "labels": [{"name": "shepherd:running"}]},
        "branches": {"shepherd/5-abc": BRANCH_TIP_SHA},
        "files": {(BRANCH_TIP_SHA, SCHEMA): schema_text(1, 2, 512)},
        "runs": [],
        "artifacts": {},
        "zips": {},
    }
    server.bin = tmp_path / "bin"
    server.bin.mkdir()
    server.gh_log = tmp_path / "gh.log"
    (server.bin / "gh").write_text(GH.format(python=sys.executable, log=str(server.gh_log)))
    (server.bin / "gh").chmod(0o755)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / SCHEMA).parent.mkdir(parents=True)
    (root / SCHEMA).write_text(schema_text(1, 2, 512))
    configure(root, CONFIG)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root


def make_target(**more):
    """One campaign of the payload's `targets`, as JSON has it."""
    return {"schema": SCHEMA, "points": None, "mode": "new", "backend": "flydsl", "loop_hours": None,
            "start_from": None, **more}  # fmt: skip


def payload(*targets, **more):
    """The input `payload`: the request's slug, the agents' model and the campaigns that share the pod."""
    return json.dumps({"slug": "abc", "model": "claude-opus-5-5", "targets": list(targets), **more})


def inputs(*targets, **more):
    """The inputs of a run of run-on-safe, as toJSON(inputs) gives them: one campaign unless more are given."""
    return {
        "task": TASK,
        "issue": "5",
        "workspace": "ws-a",
        "cpu": "",
        "memory_gi": "",
        "shared_memory_gi": "",
        "ephemeral_storage_gi": "",
        "timeout_minutes": "",
        "payload": payload(*(targets or [make_target()])),
        **more,
    }


def several(*targets, **more):
    """The inputs of a run whose campaigns share a pod."""
    return inputs(*targets, **more)


def run(fake, repo, command, out, given=None, one_cpu=False, inputs_env="SHEPHERD_INPUTS_JSON"):
    env = {
        **os.environ,
        "GITHUB_API_URL": f"http://127.0.0.1:{fake.server_port}",
        "GITHUB_REPOSITORY": "r/r",
        "GITHUB_RUN_ID": "77",
        "GH_TOKEN": TOKEN,
        "PATH": f"{fake.bin}{os.pathsep}{os.environ.get('PATH', '')}",
        inputs_env: json.dumps(inputs() if given is None else given),
    }
    # On one CPU, a launcher pins itself to it and becomes the script, which keeps the pin.
    pin = (
        "import os, sys; os.sched_setaffinity(0, {min(os.sched_getaffinity(0))});"
        " os.execv(sys.argv[1], sys.argv[1:])"
    )
    return subprocess.run(
        [
            *([sys.executable, "-I", "-c", pin] if one_cpu else []),
            sys.executable,
            "-I",
            str(SCRIPT),
            command,
            "--out",
            out,
            "--playbook",
            str(repo / "playbook.md"),
        ],  # fmt: skip
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def refused(fake, repo, tmp_path, *targets, **more):
    completed = run(fake, repo, "check", tmp_path / "out", inputs(*targets, **more))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert not (tmp_path / "out").exists()
    return json.loads(completed.stdout)["refused"]


def make_run(number, issue="5", status="completed", conclusion="success", title_suffix=" x1", attempt=1):
    return {
        "id": number,
        "run_attempt": attempt,
        "display_title": f"campaign #{issue} abc{title_suffix}",
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at": None,
        "html_url": f"https://github.example/r/r/actions/runs/{number}",
    }


def zipped(files):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as file:
        for name, text in files.items():
            file.writestr(name, text)
    return packed.getvalue()


def broken_stream(packed):
    """The zip with its first member's deflate stream made invalid (a reserved block type)."""
    data = bytearray(packed)
    data[30 + int.from_bytes(data[26:28], "little") + int.from_bytes(data[28:30], "little")] = 0xFF
    return bytes(data)


def make_workload_record(number, attempt=1, **more):
    """The workload.json of a run attempt's artifact safe-workload-<attempt>, as its provision job writes it."""
    return {
        "workload_id": f"w-{number}",
        "workspace": "crusoe-hyperloom-dev",
        "run_id": str(number),
        "workload_name": f"shepherd-{number}-{attempt}",
        "attempt": attempt,
        **more,
    }


def test_check_writes_spec_and_container_env(fake, repo, tmp_path):
    completed = run(fake, repo, "check", tmp_path / "out")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert (
        spec
        == json.loads(completed.stdout)["campaign"]
        == {
            "id": "c77",
            "issue": "5",
            "target": {"schema": SCHEMA, "points": None},
            "mode": "new",
            "backend": "flydsl",
            "loop_hours": 2,
            "model": "claude-opus-5-5",
            "plateau_rounds": 3,
        }
    )
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert (tmp_path / "out/container.env").read_text().splitlines() == [
        f"MAIN_SHA={head.strip()}",
        "REPOSITORY=r/r",
        "TIMEOUT_MINUTES=300",
        "HYPERLOOM_SHA=" + "f" * 40,
        "CLAUDE_VERSION=2.1.317",
        "EFFORT=high",
    ]


def test_check_reads_legacy_shepherd_inputs(fake, repo, tmp_path):
    completed = run(fake, repo, "check", tmp_path / "out", inputs_env="SHEPHERD_INPUTS")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads((tmp_path / "out/spec.json").read_text())["id"] == "c77"


def test_check_reads_points_and_loop_hours(fake, repo, tmp_path):
    given = inputs(make_target(points=[{"m": 2}, {"m": 512}], loop_hours=1.5))
    assert run(fake, repo, "check", tmp_path / "out", given).returncode == 0
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["target"]["points"] == [{"m": 2}, {"m": 512}] and spec["loop_hours"] == 1.5


def test_campaign_starts_from_issue_branch(fake, repo, tmp_path):
    given = inputs(make_target(start_from="shepherd/5-abc"))
    assert run(fake, repo, "check", tmp_path / "out", given).returncode == 0
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["start_from"] == {"branch": "shepherd/5-abc", "sha": BRANCH_TIP_SHA}


def test_branch_campaign_reads_branch_schema(fake, repo, tmp_path):
    # An earlier round replaced the target's schema on its branch: main has abc.json, the branch def.json.
    fake.state["files"] = {(BRANCH_TIP_SHA, MOVED): schema_text(1, 8)}
    given = inputs(make_target(schema=MOVED, points=[{"m": 8}], start_from="shepherd/5-abc"))
    completed = run(fake, repo, "check", tmp_path / "out", given)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["target"] == {"schema": MOVED, "points": [{"m": 8}]}
    assert refused(fake, repo, tmp_path / "main", make_target(schema=MOVED)) == [
        f"targets[0] schema {MOVED!r} is not a schema file on main"
    ]
    assert refused(fake, repo, tmp_path / "old", make_target(start_from="shepherd/5-abc")) == [
        f"targets[0] schema {SCHEMA!r} is not a schema file on shepherd/5-abc at ccccccccc"
    ]
    again = make_target(schema=MOVED, points=[{"m": 512}], start_from="shepherd/5-abc")
    assert "is no Point of the schema" in refused(fake, repo, tmp_path / "points", again)[0]


def test_shared_pod_campaign_reads_own_branch_schema(fake, repo, tmp_path):
    fake.state["files"] = {(BRANCH_TIP_SHA, MOVED): schema_text(1, 8)}
    given = several(make_target(schema=MOVED, start_from="shepherd/5-abc"), make_target())
    completed = run(fake, repo, "check", tmp_path / "out", given)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    given = several(make_target(start_from="shepherd/5-abc"), make_target(points=[{"m": 1}]))
    assert json.loads(run(fake, repo, "check", tmp_path / "old", given).stdout)["refused"] == [
        f"targets[0] schema {SCHEMA!r} is not a schema file on shepherd/5-abc at ccccccccc"
    ]


@pytest.mark.parametrize(
    "sizes",
    [{}, {"workspace": "ws-b", "cpu": 16, "memory_gi": 128, "timeout_minutes": 360},
     {"cpu": "16", "shared_memory_gi": None, "ephemeral_storage_gi": 40.0}],
    ids=["defaults", "numbers", "text-and-null"],
)  # fmt: skip
def test_pod_sizes_do_not_change_campaign(fake, repo, tmp_path, sizes):
    completed = run(fake, repo, "check", tmp_path / "out", inputs(**sizes))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads((tmp_path / "out/spec.json").read_text())["id"] == "c77"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"task": "other"}, "task 'other' is not optimize-and-deliver-kernels"),
        ({"issue": 5}, "the issue 5 is not a number"),
        ({"workspace": ["ws-a"]}, "input 'workspace' is not a string"),
        ({"cpu": True}, "input 'cpu' is neither a number nor a string"),
        ({"cpu": "12.5"}, "input 'cpu' '12.5' is not a positive whole number"),
        ({"cpu": 0}, "input 'cpu' 0 is not a positive whole number"),
        ({"payload": "{"}, "payload is not a JSON object"),
        ({"payload": "[]"}, "payload is not a JSON object"),
        ({"payload": payload(make_target(), slug="Abc")}, "slug 'Abc' is not lowercase words joined by hyphens"),
        ({"payload": payload(make_target(), slug="abc-")}, "slug 'abc-' is not lowercase words joined by hyphens"),
        ({"payload": payload(make_target(), slug=None)}, "slug None is not lowercase words joined by hyphens"),
        ({"payload": payload(make_target(), schema=SCHEMA)}, "payload has 'schema', which is not one of model, slug, targets"),
        ({"payload": json.dumps({"slug": "abc", "targets": [make_target()]})}, "model None is not a name"),
    ],
)  # fmt: skip
def test_invalid_inputs_or_payload_are_refused(fake, repo, tmp_path, change, reason):
    assert reason in refused(fake, repo, tmp_path, **change)


def test_playbook_without_json_block_fails(fake, repo, tmp_path):
    (repo / "playbook.md").write_text(f"## Gate\n\n{block(CONFIG)}\n## Task configuration\n\nProse.\n")
    completed = run(fake, repo, "check", tmp_path / "out")
    assert completed.returncode == 2 and "has no json block in 'Task configuration'" in completed.stderr


@pytest.mark.parametrize(
    ("targets", "timeout", "reason"),
    [
        ([make_target(loop_hours=4)], "329", "timeout_minutes 329 is under the longest loop_hours, 4, plus 90 minutes"),
        ([make_target()], 209, "timeout_minutes 209 is under the longest loop_hours, 2, plus 90 minutes"),
        ([make_target(points=[{"m": 1}], loop_hours=1.5), make_target(points=[{"m": 2}], loop_hours=3.5)], 299.0,
         "timeout_minutes 299.0 is under the longest loop_hours, 3.5, plus 90 minutes"),
        ([make_target()], "soon", "input 'timeout_minutes' 'soon' is not a whole number"),
        ([make_target()], float("nan"), "input 'timeout_minutes' nan is not a whole number"),
        ([make_target()], "330.5", "input 'timeout_minutes' '330.5' is not a whole number"),
    ],
    ids=["text", "default-hours", "longest-of-several", "not-a-number", "nan", "fraction"],
)  # fmt: skip
def test_short_pod_timeout_is_refused(fake, repo, tmp_path, targets, timeout, reason):
    assert reason in refused(fake, repo, tmp_path, *targets, timeout_minutes=timeout)


@pytest.mark.parametrize(
    "timeout", ["330", 330, 360, "", None], ids=["text", "number", "more", "empty", "null"]
)
def test_sufficient_pod_timeout_is_accepted(fake, repo, tmp_path, timeout):
    given = inputs(make_target(loop_hours=4), timeout_minutes=timeout)
    completed = run(fake, repo, "check", tmp_path / "out", given)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_check_does_not_use_image(fake, repo, tmp_path):
    assert not (repo / "stack.json").exists()
    completed = run(fake, repo, "check", tmp_path / "out")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "IMAGE" not in (tmp_path / "out/container.env").read_text()


def test_campaigns_are_counted_across_pages(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(1000 + number, issue="6") for number in range(10050)]
    fake.state["runs"] += [make_run(70), make_run(71)]
    assert refused(fake, repo, tmp_path) == ["issue #5 has 2 campaigns, limits.campaigns_per_request is 2"]


def test_repeated_page_ends_incomplete_listing(fake, repo, tmp_path):
    fake.state["repeat"] = [make_run(1000 + number, issue="6") for number in range(100)]
    assert refused(fake, repo, tmp_path) == [
        "GitHub listed 100 of the 1000000 runs of the workflow: issue #5's campaigns cannot be counted"
    ]
    assert len([path for path, _, _ in fake.state["calls"] if path.endswith("/runs")]) == 2


def test_uncounted_endless_listing_is_incomplete(fake, repo, tmp_path):
    fake.state["repeat"], fake.state["uncounted"] = (
        [make_run(1000 + number, issue="6") for number in range(100)],
        1,
    )
    assert refused(fake, repo, tmp_path) == [
        "GitHub listed 100 of an unknown number of runs of the workflow: issue #5's campaigns cannot be counted"
    ]


def test_incomplete_run_listing_is_refused(fake, repo, tmp_path):
    fake.state["runs"], fake.state["total"] = [make_run(70)], 3
    assert refused(fake, repo, tmp_path) == [
        "GitHub listed 1 of the 3 runs of the workflow: issue #5's campaigns cannot be counted"
    ]


@pytest.mark.parametrize("branch", ["shepherd/6-abc", "main", "shepherd/5-Abc", "shepherd/5-abc;id"])
def test_foreign_start_branch_is_refused_offline(fake, repo, tmp_path, branch):
    assert (
        "is not a branch shepherd/5-<slug>"
        in refused(fake, repo, tmp_path, make_target(start_from=branch))[0]
    )
    assert not [path for path, _, _ in fake.state["calls"] if "/git/ref/" in path]


def test_missing_start_branch_is_refused(fake, repo, tmp_path):
    assert "does not exist" in refused(fake, repo, tmp_path, make_target(start_from="shepherd/5-gone"))[0]


@pytest.mark.parametrize("value", ["--gpus", "a b", "a;id", "$(id)", ""])
def test_unsafe_backend_or_model_is_refused(fake, repo, tmp_path, value):
    assert refused(fake, repo, tmp_path, make_target(backend=value)) == [
        f"targets[0] backend {value!r} is not a name"
    ]
    two = (make_target(points=[{"m": 1}]), make_target(points=[{"m": 2}]))
    assert refused(fake, repo, tmp_path / "model", payload=payload(*two, model=value)) == [
        f"model {value!r} is not a name"
    ]


@pytest.mark.parametrize("hours", [1, 5, float("nan"), "soon", True])
def test_loop_hours_outside_the_range_are_refused(fake, repo, tmp_path, hours):
    assert "loop_hours" in refused(fake, repo, tmp_path, make_target(loop_hours=hours))[0]


@pytest.mark.parametrize(
    "schema", ["aklr/x.json", "/etc/passwd", "aklr/../impls/a.json", SCHEMA + "x", "README.md"]
)
def test_non_schema_target_is_refused(fake, repo, tmp_path, schema):
    assert "is not a schema file on main" in refused(fake, repo, tmp_path, make_target(schema=schema))[0]


@pytest.mark.parametrize(
    ("points", "reason"),
    [
        ([{"m": 3}], "is no Point of the schema"),
        ([{"m": 1}, {"m": 1}], "names a Point twice"),
        ({"m": 1}, "is neither empty nor a JSON list"),
        ([], "is neither empty nor a JSON list"),
        ("[]", "is neither empty nor a JSON list"),
    ],
)
def test_points_must_be_points_of_the_schema(fake, repo, tmp_path, points, reason):
    assert reason in " ".join(refused(fake, repo, tmp_path, make_target(points=points)))


def test_closed_or_unlabeled_issue_is_refused(fake, repo, tmp_path):
    fake.state["issue"] = {"state": "closed", "labels": [{"name": "shepherd:idle"}]}
    assert refused(fake, repo, tmp_path) == [
        "issue #5 is closed, not open",
        "issue #5 does not have the label shepherd:running",
    ]


def test_campaigns_are_counted_in_any_run_state(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(77, status="in_progress"), make_run(70), make_run(71, issue="6")]
    assert run(fake, repo, "check", tmp_path / "out").returncode == 0
    fake.state["runs"].append(make_run(72, conclusion="failure"))
    assert refused(fake, repo, tmp_path / "again") == [
        "issue #5 has 2 campaigns, limits.campaigns_per_request is 2"
    ]


def test_check_writes_spec_per_shared_pod_campaign(fake, repo, tmp_path):
    fake.state["issue"]["labels"].append({"name": "x"})
    configure(repo, {**CONFIG, "limits": {**CONFIG["limits"], "campaigns_per_request": 4}})
    fake.state["runs"] = [make_run(77, status="in_progress", title_suffix=" x3"), make_run(70)]
    given = several(
        make_target(points=[{"m": 1}], loop_hours=1.5),
        make_target(points=[{"m": 2}], start_from="shepherd/5-abc"),
        make_target(points=[{"m": 512}], loop_hours=None, start_from=None),
    )
    out = tmp_path / "out"
    completed = run(fake, repo, "check", out, given, one_cpu=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    specs = [json.loads((out / f"{campaign_index}/spec.json").read_text()) for campaign_index in range(3)]
    assert specs == json.loads(completed.stdout)["campaigns"] and not (out / "spec.json").exists()
    assert [spec["id"] for spec in specs] == ["c77-0", "c77-1", "c77-2"]
    assert [spec["target"]["points"] for spec in specs] == [[{"m": 1}], [{"m": 2}], [{"m": 512}]]
    assert [spec["loop_hours"] for spec in specs] == [1.5, 2, 2]
    assert specs[1]["start_from"] == {"branch": "shepherd/5-abc", "sha": "c" * 40}
    assert "start_from" not in specs[0] and {spec["model"] for spec in specs} == {"claude-opus-5-5"}
    # The check runs on a CPU runner, not in the pod: the pod's campaigns share the CPUs asked for the pod,
    # its default here, whatever the check's own machine has (one CPU here).
    default_cpus = pod_resources()["defaults"]["cpu"]
    assert (out / "container.env").read_text().splitlines()[-1] == f"MAX_JOBS={max(1, default_cpus // 3)}"
    sized = run(fake, repo, "check", tmp_path / "sized", {**given, "cpu": "16"}, one_cpu=True)
    assert sized.returncode == 0, sized.stdout + sized.stderr
    assert (tmp_path / "sized/container.env").read_text().splitlines()[-1] == "MAX_JOBS=5"
    # The run before it had three campaigns, as its title says: one more is the request's fourth and last.
    fake.state["runs"] = [make_run(77, status="in_progress"), make_run(70, title_suffix=" x3")]
    assert run(fake, repo, "check", tmp_path / "one").returncode == 0
    assert "MAX_JOBS" not in (tmp_path / "one/container.env").read_text()
    again = run(fake, repo, "check", tmp_path / "two", several(make_target(), make_target(points=[{"m": 1}])))
    assert json.loads(again.stdout)["refused"] == [
        "issue #5 has 3 campaigns and this run 2 more, limits.campaigns_per_request is 4"
    ]


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        (inputs(payload=payload()), "targets is not a JSON list of 1 to 4 campaigns"),
        (inputs(payload=json.dumps({"slug": "abc", "model": "m", "targets": make_target()})),
         "targets is not a JSON list of 1 to 4 campaigns"),
        (several(*[make_target(points=[{"m": m}]) for m in (1, 2, 512)], make_target(), make_target(mode="reoptimize")),
         "targets is not a JSON list of 1 to 4 campaigns"),
        (several(make_target(), make_target()), "targets names a target twice"),
        (several(make_target(), schema=SCHEMA), "has the input 'schema', which is not a run's"),
        (several(make_target(), "x"), "targets[1] is not an object"),
        (several(make_target(), make_target(schema="README.md")), "targets[1] schema 'README.md' is not a schema file on main"),
        (several(make_target(mode="fast", points=[{"m": 1}])), "targets[0] mode 'fast' is not one of ['new', 'reoptimize']"),
        (several(make_target(loop_hours="2", points=[{"m": 1}])), "targets[0] loop_hours '2' is not a number"),
        (several(make_target(loop_hours=9, points=[{"m": 1}])), "targets[0] loop_hours 9 is outside limits.loop_hours, 1.5 to 4"),
        (several(make_target(backend=["-x"], points=[{"m": 1}])), "targets[0] backend is not a string"),
        (several(make_target(model="other", points=[{"m": 1}])), "targets[0] has 'model', which is not a campaign's"),
        (several(make_target(start_from="shepherd/6-abc")), "targets[0] start_from 'shepherd/6-abc' is not a branch shepherd/5-<slug>"),
        (several(make_target(points=[{"m": 3}])), "targets[0] points names {'m': 3}, which is no Point of the schema"),
    ],
)  # fmt: skip
def test_one_invalid_campaign_refuses_whole_run(fake, repo, tmp_path, given, reason):
    completed = run(fake, repo, "check", tmp_path / "out", given)
    assert completed.returncode == 1 and not (tmp_path / "out").exists(), completed.stdout + completed.stderr
    assert reason in json.loads(completed.stdout)["refused"]


def test_all_refusal_reasons_are_reported(fake, repo, tmp_path):
    wrong = make_target(mode="fast", backend="-x", loop_hours=9)
    assert len(refused(fake, repo, tmp_path, wrong, extra="1")) == 4
    assert refused(fake, repo, tmp_path, issue="5; id") == ["the issue '5; id' is not a number"]


@pytest.mark.parametrize(
    ("change", "target"),
    [
        ({"issue": "5 "}, {}),
        ({"issue": " 5"}, {}),
        ({}, {"schema": " " + SCHEMA}),
        ({}, {"schema": SCHEMA + " "}),
    ],
)
def test_padded_issue_or_schema_is_refused(fake, repo, tmp_path, change, target):
    assert refused(fake, repo, tmp_path, make_target(**target), **change)


def test_collect_results_indexes_runs_and_artifacts(fake, repo, tmp_path):
    files = {"result.json": '{"stage": "loop"}', "changes.patch": "From 0\n", "log_tail.txt": "tail\n"}
    fake.state["runs"] = [
        make_run(70),
        make_run(71, status="in_progress", attempt=2),
        make_run(72, conclusion="failure"),
        make_run(73, issue="6"),
    ]
    fake.state["runs"] += [make_run(74, status="in_progress"), make_run(75, status="in_progress")]
    fake.state["runs"] += [make_run(76, status="in_progress"), make_run(78, title_suffix=" x3")]
    # 79's second attempt failed before its pod ran: the artifact of its first is not this attempt's.
    fake.state["runs"].append(make_run(79, conclusion="failure", attempt=2))
    # 75's pod is being asked for; 76's campaign waits for its pod; 74's runs on its GPU.
    fake.state["provisions"] = {"75": "in_progress"}
    fake.state["unprovisioned"] = {"75"}
    fake.state["waits"] = {"76": "queued"}
    fake.state["artifacts"] = {
        "70": ["campaign-1"],
        "72": ["campaign"],
        "73": ["other", "campaign-1"],
        "78": ["campaign-1"],
        "79": ["campaign-1"],
    }
    shared = {
        "0/result.json": '{"id": "c78-0"}',
        "0/changes.patch": "From 0\n",
        "2/result.json": '{"id": "c78-2"}',
    }
    fake.state["zips"] = {
        "70": zipped({**files, "run.sh": "id\n", "../escape": "x", "sub/result.json": "{}"}),
        "78": zipped({**shared, "4/result.json": "{}", "1/run.sh": "id\n", "0/sub/result.json": "{}"}),
        "73": b"not a zip",
        "79": zipped(files),
    }
    out = tmp_path / "out"
    completed = run(fake, repo, "collect-results", out)
    assert completed.returncode == 0, completed.stderr
    index = json.loads((out / "index.json").read_text())["campaigns"]
    assert sorted(index) == ["70", "71", "72", "73", "74", "75", "76", "78", "79"]
    assert all("pod" not in record for record in index.values())
    assert (index["70"]["workload_name"], index["70"]["attempt"]) == ("shepherd-70-1", 1)
    assert (index["71"]["workload_name"], index["71"]["attempt"]) == ("shepherd-71-2", 2)
    assert index["70"]["returned"] == ["result.json", "changes.patch", "log_tail.txt"]
    assert (index["70"]["issue"], index["70"]["conclusion"], index["70"]["failed"]) == ("5", "success", None)
    assert sorted(path.name for path in (out / "70").iterdir()) == sorted(files)
    assert json.loads((out / "70/result.json").read_text()) == {"stage": "loop"}
    assert not (tmp_path / "escape").exists()
    assert (index["71"]["status"], index["71"]["returned"], index["71"]["failed"]) == (
        "in_progress",
        [],
        None,
    )
    assert index["72"]["failed"] == "the run has no artifact" and not (out / "72").exists()
    assert index["79"]["failed"] == "the run has no artifact" and not (out / "79").exists()
    # A run whose campaigns shared a pod returns each one's files in the folder of its place.
    assert index["78"]["returned"] == list(shared) and index["78"]["failed"] is None
    assert sorted(str(path.relative_to(out / "78")) for path in (out / "78").rglob("*.*")) == sorted(shared)
    assert index["78"]["title"].endswith(" x3")
    assert (index["74"]["status"], index["75"]["status"], index["76"]["status"]) == (
        "in_progress",
        "in_progress",
        "queued",
    )
    assert (index["73"]["issue"], index["73"]["returned"]) == ("6", [])
    assert "not a zip" in index["73"]["failed"]
    (query,) = [query for path, query, _ in fake.state["calls"] if path.endswith("/runs")]
    assert query["created"][0].startswith(">=20")
    assert json.loads((out / "index.json").read_text())["complete"] is True


def test_collect_results_reads_attempt_workload_record(fake, repo, tmp_path):
    files = {"result.json": '{"stage": "loop"}'}
    wrong = {
        "69": make_workload_record(69, workspace=["crusoe-hyperloom-dev"]),
        "74": make_workload_record(74, run_id="75"),
        "75": make_workload_record(75, workspace="elsewhere"),
        "76": make_workload_record(76, workload_name="shepherd-76-2"),
        "77": make_workload_record(77, attempt="1"),
        "78": make_workload_record(78, workload_id="../w"),
        "79": make_workload_record(79, pod="extra"),
        "80": make_workload_record(80, attempt=True),
    }
    fake.state["runs"] = [
        make_run(70),
        make_run(71, status="in_progress", attempt=2),
        make_run(72, status="in_progress", attempt=2),
        make_run(73),
        *(make_run(int(run_id)) for run_id in wrong),
        *(make_run(number) for number in range(81, 88)),
        make_run(88, status="queued"),
    ]
    fake.state["artifacts"] = {
        run_id: ["campaign-1", "safe-workload-1"] for run_id in [*wrong, "70", *map(str, range(81, 88))]
    }
    fake.state["artifacts"].update(
        {
            "71": ["safe-workload-1", "safe-workload-2"],
            "72": ["safe-workload-1"],
            "73": ["campaign-1"],
            "88": ["safe-workload-1"],
        }
    )
    fake.state["zips"] = {run_id: zipped(files) for run_id in fake.state["artifacts"]}
    fake.state["zips"].update(
        {
            f"{run_id}/safe-workload-1": zipped({"workload.json": json.dumps(record)})
            for run_id, record in wrong.items()
        }
    )
    fake.state["zips"].update({
        "70/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(70))}),
        "71/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(71, workload_id="w-old"))}),
        "71/safe-workload-2": zipped({"workload.json": json.dumps(make_workload_record(71, attempt=2))}),
        # A rerun's attempt 2 has no record of its own yet: its first attempt's pod is not this attempt's.
        "72/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(72))}),
        "81/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(81)), "other.json": "{}"}),
        "82/safe-workload-1": b"not a zip",
        "83/safe-workload-1": zipped({"workload.json": "{"}),
        "84/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(84)) + " " * 8192}),
        "85/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(85, pad=os.urandom(200 << 10).hex()))}),
        "86/safe-workload-1": broken_stream(zipped({"workload.json": json.dumps(make_workload_record(86))})),
        "87/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(87))}),
        "88/safe-workload-1": zipped({"workload.json": json.dumps(make_workload_record(88))}),
    })  # fmt: skip
    fake.state["sizes"] = {"87/safe-workload-1": "64"}
    completed = run(fake, repo, "collect-results", tmp_path / "out")
    assert completed.returncode == 0 and completed.stderr == "", completed.stderr
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    assert {run_id: (record["workload_id"], record["workspace"]) for run_id, record in index.items()
            if "workload_id" in record or "workspace" in record} == {
        "70": ("w-70", "crusoe-hyperloom-dev"),
        "71": ("w-71", "crusoe-hyperloom-dev"),
    }  # fmt: skip
    assert (index["70"]["workload_name"], index["71"]["workload_name"]) == ("shepherd-70-1", "shepherd-71-2")
    for run_id in ["70", "73", *wrong, *map(str, range(81, 88))]:
        assert (index[run_id]["returned"], index[run_id]["failed"]) == (["result.json"], None), run_id
    assert (index["71"]["failed"], index["72"]["failed"]) == (None, None)
    # The record is fetched only when it is the attempt's own and small; it is never printed.
    fetched = [json.loads(line)["argv"][1] for line in fake.gh_log.read_text().splitlines()]
    for artifact in (85001, 71000, 72000):
        assert f"repos/r/r/actions/artifacts/{artifact}/zip" not in fetched
    assert "w-7" not in completed.stdout and "elsewhere" not in completed.stdout
    # A queued run's provision has not run: it has no record to list.
    assert not [path for path, _, _ in fake.state["calls"] if path.endswith("/runs/88/artifacts")]


def test_collect_results_downloads_with_gh_api(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(70), make_run(71, attempt=2)]
    fake.state["artifacts"] = {"70": ["campaign-1"], "71": ["campaign-1", "campaign-2"]}
    fake.state["zips"] = {"70": zipped({"result.json": "{}"}), "71": zipped({"log_tail.txt": "x\n"})}
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    calls = [json.loads(line) for line in fake.gh_log.read_text().splitlines()]
    assert sorted(call["argv"] for call in calls) == [
        ["api", "repos/r/r/actions/artifacts/70000/zip"],
        ["api", "repos/r/r/actions/artifacts/71001/zip"],
    ]
    assert all(call["token"] == TOKEN for call in calls)
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    assert (index["70"]["returned"], index["71"]["returned"]) == (["result.json"], ["log_tail.txt"])


def test_failed_download_fails_only_its_run(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(70), make_run(71)]
    fake.state["artifacts"] = {"70": ["campaign-1"], "71": ["campaign-1"]}
    fake.state["zips"] = {"71": zipped({"result.json": "{}"})}
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    assert "gh api" in index["70"]["failed"] and TOKEN not in index["70"]["failed"]
    assert (index["71"]["failed"], index["71"]["returned"]) == (None, ["result.json"])


def test_collect_results_skips_jobs_of_completed_runs(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(70), make_run(71, status="in_progress")]
    fake.state["others"], fake.state["waits"] = 120, {"71": "queued"}
    fake.state["artifacts"] = {"70": [f"other-{index}" for index in range(120)] + ["campaign-1"]}
    fake.state["zips"] = {"70": zipped({"result.json": "{}"})}
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())
    assert index["complete"] is True and "incomplete" not in index
    assert index["campaigns"]["70"]["returned"] == ["result.json"]
    assert index["campaigns"]["71"]["status"] == "queued"
    assert not [path for path, _, _ in fake.state["calls"] if "/runs/70/" in path and path.endswith("/jobs")]


def test_campaign_runs_once_campaign_step_starts(fake, repo, tmp_path):
    legacy = make_run(77, status="in_progress")
    del legacy["run_attempt"]
    fake.state["runs"] = [
        make_run(71, status="in_progress", attempt=2),
        *(make_run(number, status="in_progress") for number in range(72, 77)),
        legacy,
    ]
    # The CPU runner takes execute at once and waits there for the pod: a runner, a started job and its
    # earlier steps are no campaign that runs. Only the campaign step is, once it runs or ran.
    fake.state["waits"] = {
        "71": "queued",
        "72": execute_job("in_progress", **{"Set up job": ("completed", "success"),
                                            POD_WAIT_STEP: "in_progress", CAMPAIGN_STEP: "pending"}),
        "73": execute_job("in_progress", **{POD_WAIT_STEP: ("completed", "success"), CAMPAIGN_STEP: "in_progress"}),
        "74": "unknown",
        "75": execute_job("in_progress", **{POD_WAIT_STEP: ("completed", "failure"),
                                            CAMPAIGN_STEP: ("completed", "skipped")}),
        "76": execute_job("in_progress", **{CAMPAIGN_STEP: ("completed", "success"),
                                            "Upload campaign artifacts": "in_progress"}),
        "77": "waiting",
    }  # fmt: skip
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    statuses = {run_id: index[run_id]["status"] for run_id in ("71", "72", "73", "74", "75", "76", "77")}
    # A status GitHub does not document leaves the run's own.
    assert statuses == {
        "71": "queued",
        "72": "queued",
        "73": "in_progress",
        "74": "in_progress",
        "75": "queued",
        "76": "in_progress",
        "77": "queued",
    }
    assert (index["77"]["attempt"], index["77"]["workload_name"]) == (1, "shepherd-77-1")
    jobs = sorted(path for path, _, _ in fake.state["calls"] if path.endswith("/jobs"))
    assert jobs == [
        "/repos/r/r/actions/runs/71/attempts/2/jobs",
        *(f"/repos/r/r/actions/runs/{number}/attempts/1/jobs" for number in range(72, 77)),
        "/repos/r/r/actions/runs/77/attempts/1/jobs",
    ]


def test_collect_results_is_complete_for_counted_runs(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(1000 + number, status="in_progress") for number in range(1000)]
    fake.state["unprovisioned"] = {str(1000 + number) for number in range(1000)}
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())
    assert index["complete"] is True and len(index["campaigns"]) == 1000
    assert len([path for path, _, _ in fake.state["calls"] if path.endswith("/runs")]) == 10


def test_collect_results_reports_runs_past_1000(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(1000 + number) for number in range(1050)]
    completed = run(fake, repo, "collect-results", tmp_path / "out")
    assert completed.returncode == 0, completed.stderr
    index = json.loads((tmp_path / "out/index.json").read_text())
    assert (index["complete"], len(index["campaigns"])) == (False, 1000)
    assert index["incomplete"] == "GitHub listed 1000 of the 1050 runs created in the last 72 hours"


def test_collect_results_reports_short_listing(fake, repo, tmp_path):
    fake.state["runs"], fake.state["total"] = [make_run(70, status="in_progress")], 1500
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())
    assert index["complete"] is False and sorted(index["campaigns"]) == ["70"]
    assert index["incomplete"] == "GitHub listed 1 of the 1500 runs created in the last 72 hours"


def test_results_alias_runs_collect_results(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(70, status="in_progress")]
    completed = run(fake, repo, "results", tmp_path / "out")
    assert completed.returncode == 0, completed.stderr
    assert sorted(json.loads((tmp_path / "out/index.json").read_text())["campaigns"]) == ["70"]


def test_oversized_artifact_is_not_written(fake, repo, tmp_path):
    fake.state["runs"] = [make_run(70), make_run(71), make_run(72), make_run(73)]
    fake.state["artifacts"] = {name: ["campaign-1"] for name in ("70", "71", "72", "73")}
    fake.state["zips"] = {
        "70": zipped({"result.json": "{}", "changes.patch": "0" * (2 << 20)}),
        "71": zipped({"result.json": os.urandom(5 << 20).hex()}),
        "72": zipped({f"{index}/result.json": os.urandom(300 << 10).hex() for index in range(4)}),
        "73": zipped({"0/result.json": "{}", "1/changes.patch": "0" * (2 << 20)}),
    }
    assert run(fake, repo, "collect-results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    assert "unpacks to more than" in index["70"]["failed"] and "larger than" in index["71"]["failed"]
    assert "unpacks to more than" in index["73"]["failed"]
    assert not list((tmp_path / "out").glob("7[01]/*"))
    # The limit is each campaign's: four campaigns' files may take four times it.
    assert index["72"]["failed"] is None and len(index["72"]["returned"]) == 4


def test_max_campaigns_per_gpu_reads_playbook_limit(tmp_path):
    section = PLAYBOOK_PATH.read_text().split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    config = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import manager;"
        " print(repr(manager.max_campaigns_per_gpu()))"
    )
    asked = subprocess.run(
        [sys.executable, "-I", "-c", code, str(SCRIPT.parent)],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert asked.returncode == 0, asked.stderr
    assert asked.stdout == f"{config['limits']['campaigns_per_gpu']['max']}\n" == "4\n"


def test_configuration_has_keys_scripts_read():
    section = PLAYBOOK_PATH.read_text().split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    config = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert set(config) == set(CONFIG) and "image" not in config["campaign"]
    for name, keys in CONFIG.items():
        assert set(keys) <= set(config[name]), name
    # A pod of the default size outlives its campaign, with time for the runtime's install and the upload.
    section = SAFE_CONFIG_PATH.read_text().split("\n## Resource configuration\n", 1)[1].split("\n## ", 1)[0]
    pod = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    # SaFE gives these workspaces' pods 6 hours at most without the long-runtime grant, so no pod asks more.
    assert pod["defaults"]["timeout_minutes"] == pod["limits"]["timeout_minutes"]["max"] == 360
    # The campaign stops first, its step in the job execute 20 minutes later, and the pod 40 minutes after
    # that. The step before it waits for the pod to be ready, before the pod's lifetime runs.
    workflow = yaml.safe_load((REPO / ".github/workflows/run-on-safe.yml").read_text())
    (step,) = [step for step in workflow["jobs"]["execute"]["steps"] if step.get("name") == CAMPAIGN_STEP]
    execute = step["timeout-minutes"]
    assert (config["campaign"]["timeout_minutes"], execute) == (300, 320)
    assert config["campaign"]["timeout_minutes"] + 20 == execute == pod["defaults"]["timeout_minutes"] - 40
    # A pod left to its default timeout covers the longest loop a campaign may ask for and 90 minutes more.
    assert config["limits"]["loop_hours"]["max"] == 4
    assert config["limits"]["loop_hours"]["max"] * 60 + 90 <= pod["defaults"]["timeout_minutes"]
