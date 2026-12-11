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

SHEPHERD = Path(__file__).resolve().parents[2] / "automations/shepherd"
SCRIPT = SHEPHERD / "optimize-and-deliver-kernels/campaign.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
TOKEN = "github-token"
CONFIG = {
    "runner": {"url": "https://safe.example/", "cpu": "12"},
    "campaign": {"timeout_minutes": 480},
    "runtime": {
        "hyperloom_sha": "f" * 40,
        "claude_version": "2.1.317",
        "effort": "high",
        "plateau_rounds": 3,
    },
    "limits": {
        "campaigns_per_request": 2,
        "campaigns_per_gpu": {"default": 1, "max": 4},
        "loop_hours": {"min": 1.5, "max": 6, "default": 2},
    },
    "results": {"created_within_hours": 72, "artifact_max_mb": 1},
}
RUNNER = SHEPHERD / "gpu-runner.json"
PLAYBOOK = SHEPHERD / "playbooks/optimize-and-deliver-kernels.md"
TIP = "c" * 40
MOVED = SCHEMA.replace("abc.json", "def.json")


def block(value):
    return f"```json\n{json.dumps(value, indent=2)}\n```\n"


def configure(root, config):
    """Write the three files a configuration is read from, as the repository has them."""
    own = {name: value for name, value in config.items() if name != "runner"}
    (root / "playbook.md").write_text(
        f"# A playbook\n\n## Gate\n\n{block({'not': 'this'})}\n## Task configuration\n\nProse.\n\n"
        f"{block(own)}\n## Launch\n\n{block({'nor': 'this'})}"
    )
    (root / "gpu-runner.json").write_text(json.dumps(config["runner"]))


def schema_text(*ms):
    return json.dumps({"kernel": {"sources": []}, "workloads": [{"axes": {"m": m}} for m in ms]})


class Fake(BaseHTTPRequestHandler):
    """GitHub's REST API for one repository, r/r: an issue, branch refs, the campaign workflow's runs and
    their artifacts, whose zip is at a second URL that must be fetched without the token."""

    def log_message(self, *args):
        pass

    def answer(self, code, body, headers=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        state, url = self.server.state, urlsplit(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        token = self.headers.get("Authorization")
        state["calls"].append((path, query, token))
        if path.startswith("/blob/"):
            if token is not None:
                return self.answer(400, {"message": "the storage takes no token"})
            return self.answer(200, state["zips"][path.removeprefix("/blob/")])
        if token != f"Bearer {TOKEN}":
            return self.answer(401, {"message": "Bad credentials"})
        path = path.removeprefix("/repos/r/r")
        if path == "/issues/5":
            return self.answer(200, state["issue"])
        if path.startswith("/contents/"):
            text = state["files"].get((query["ref"][0], path.removeprefix("/contents/")))
            if self.headers.get("Accept") != "application/vnd.github.raw+json":
                return self.answer(415, {"message": "asked for other than the file itself"})
            return self.answer(200, text.encode()) if text else self.answer(404, {})
        if path.startswith("/git/ref/heads/"):
            sha = state["branches"].get(path.removeprefix("/git/ref/heads/"))
            return self.answer(200, {"object": {"sha": sha}}) if sha else self.answer(404, {})
        if path == "/actions/workflows/shepherd-campaign.yml/runs":
            return self.answer(200, {"workflow_runs": state["runs"]})
        if path.startswith("/actions/runs/") and path.endswith("/jobs"):
            steps = [{"name": name} for name in state["steps"].get(path.split("/")[3], [])]
            status = state.get("waits", {}).get(path.split("/")[3], "in_progress")
            track = {"name": "track", "status": "completed", "steps": [{"name": "Pod of-another-job"}]}
            return self.answer(200, {"jobs": [track, {"name": "campaign", "status": status, "steps": steps}]})
        if path.startswith("/actions/runs/") and path.endswith("/artifacts"):
            run = path.split("/")[3]
            found = [{"id": int(run), "name": name, "size_in_bytes": len(state["zips"].get(run, b""))}
                     for name in state["artifacts"].get(run, [])]  # fmt: skip
            return self.answer(200, {"artifacts": found})
        if path.startswith("/actions/artifacts/") and path.endswith("/zip"):
            host = f"http://127.0.0.1:{self.server.server_port}"
            return self.answer(302, b"", [("Location", f"{host}/blob/{path.split('/')[3]}")])
        return self.answer(404, {"message": path})


@pytest.fixture
def fake():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    server.state = {
        "calls": [],
        "issue": {"state": "open", "labels": [{"name": "shepherd:running"}]},
        "branches": {"shepherd/5-abc": TIP},
        "files": {(TIP, SCHEMA): schema_text(1, 2, 512)},
        "runs": [],
        "steps": {},
        "artifacts": {},
        "zips": {},
    }
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / SCHEMA).parent.mkdir(parents=True)
    (root / SCHEMA).write_text(schema_text(1, 2, 512))
    configure(root, CONFIG)
    (root / "stack.json").write_text(json.dumps({"aiter_image": IMAGE, "aiter": "a" * 40}))
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root


def inputs(**more):
    return {
        "issue": "5",
        "schema": SCHEMA,
        "points": "",
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": "",
        "model": "claude-opus-5-5",
        "start_from": "",
        **more,
    }


def run(fake, repo, command, out, given=None):
    env = {
        **os.environ,
        "GITHUB_API_URL": f"http://127.0.0.1:{fake.server_port}",
        "GITHUB_REPOSITORY": "r/r",
        "GITHUB_RUN_ID": "77",
        "GH_TOKEN": TOKEN,
        "SHEPHERD_INPUTS": json.dumps(inputs() if given is None else given),
    }
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            command,
            "--out",
            out,
            "--playbook",
            str(repo / "playbook.md"),
            "--runner",
            str(repo / "gpu-runner.json"),
        ],  # fmt: skip
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def refused(fake, repo, tmp_path, **more):
    done = run(fake, repo, "check", tmp_path / "out", inputs(**more))
    assert done.returncode == 1, done.stdout + done.stderr
    assert not (tmp_path / "out").exists()
    return json.loads(done.stdout)["refused"]


def a_run(number, issue="5", status="completed", conclusion="success", several=""):
    return {
        "id": number,
        "display_title": f"campaign #{issue} {SCHEMA}{several}",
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


def test_check_writes_the_spec_and_the_containers_environment_from_the_configuration(fake, repo, tmp_path):
    done = run(fake, repo, "check", tmp_path / "out")
    assert done.returncode == 0, done.stdout + done.stderr
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert (
        spec
        == json.loads(done.stdout)["campaign"]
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
        f"SHEPHERD_IMAGE={IMAGE}",
        f"MAIN_SHA={head.strip()}",
        "REPOSITORY=r/r",
        "TIMEOUT_MINUTES=480",
        "HYPERLOOM_SHA=" + "f" * 40,
        "CLAUDE_VERSION=2.1.317",
        "EFFORT=high",
    ]


def test_the_points_and_the_loop_hours_are_read_from_their_text(fake, repo, tmp_path):
    given = inputs(points='[{"m": 2}, {"m": 512}]', loop_hours="1.5")
    assert run(fake, repo, "check", tmp_path / "out", given).returncode == 0
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["target"]["points"] == [{"m": 2}, {"m": 512}] and spec["loop_hours"] == 1.5


def test_a_campaign_may_start_from_its_targets_branch_of_this_issue(fake, repo, tmp_path):
    assert run(fake, repo, "check", tmp_path / "out", inputs(start_from="shepherd/5-abc")).returncode == 0
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["start_from"] == {"branch": "shepherd/5-abc", "sha": TIP}


def test_a_campaign_that_starts_from_a_branch_names_the_schema_and_the_points_the_branch_has(
    fake, repo, tmp_path
):
    # An earlier round replaced the target's schema on its branch: main has abc.json, the branch def.json.
    fake.state["files"] = {(TIP, MOVED): schema_text(1, 8)}
    given = inputs(schema=MOVED, points='[{"m": 8}]', start_from="shepherd/5-abc")
    done = run(fake, repo, "check", tmp_path / "out", given)
    assert done.returncode == 0, done.stdout + done.stderr
    spec = json.loads((tmp_path / "out/spec.json").read_text())
    assert spec["target"] == {"schema": MOVED, "points": [{"m": 8}]}
    assert refused(fake, repo, tmp_path / "main", schema=MOVED) == [
        f"schema {MOVED!r} is not a schema file on main"
    ]
    assert refused(fake, repo, tmp_path / "old", start_from="shepherd/5-abc") == [
        f"schema {SCHEMA!r} is not a schema file on shepherd/5-abc at ccccccccc"
    ]
    again = inputs(schema=MOVED, points='[{"m": 512}]', start_from="shepherd/5-abc")
    assert "is no Point of the schema" in refused(fake, repo, tmp_path / "points", **again)[0]


def test_one_of_several_campaigns_reads_its_schema_on_its_own_branch(fake, repo, tmp_path):
    fake.state["files"] = {(TIP, MOVED): schema_text(1, 8)}
    given = several(a_target(schema=MOVED, start_from="shepherd/5-abc"), a_target())
    done = run(fake, repo, "check", tmp_path / "out", given)
    assert done.returncode == 0, done.stdout + done.stderr
    given = several(a_target(start_from="shepherd/5-abc"), a_target(points=[{"m": 1}]))
    assert json.loads(run(fake, repo, "check", tmp_path / "old", given).stdout)["refused"] == [
        f"targets[0] schema {SCHEMA!r} is not a schema file on shepherd/5-abc at ccccccccc"
    ]


def test_the_runs_own_mode_is_not_read_beside_targets_since_github_may_fill_a_choice(fake, repo, tmp_path):
    done = run(fake, repo, "check", tmp_path / "out", several(a_target(mode="reoptimize"), mode="new"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((tmp_path / "out/0/spec.json").read_text())["mode"] == "reoptimize"


def test_a_page_without_its_json_block_is_not_a_configuration(fake, repo, tmp_path):
    (repo / "playbook.md").write_text(f"## Gate\n\n{block(CONFIG)}\n## Task configuration\n\nProse.\n")
    done = run(fake, repo, "check", tmp_path / "out")
    assert done.returncode == 2 and "has no json block in 'Task configuration'" in done.stderr


def test_the_image_is_the_one_the_stack_pins_and_nothing_else(fake, repo, tmp_path):
    (repo / "stack.json").write_text(json.dumps({"aiter_image": "registry.example/aiter:latest"}))
    done = run(fake, repo, "check", tmp_path / "out")
    assert done.returncode == 2 and "aiter_image is not an image pinned by digest" in done.stderr


@pytest.mark.parametrize("branch", ["shepherd/6-abc", "main", "shepherd/5-Abc", "shepherd/5-abc;id"])
def test_a_start_from_of_another_issue_or_not_a_target_branch_is_refused_without_asking_github(
    fake, repo, tmp_path, branch
):
    assert "is not a branch shepherd/5-<slug>" in refused(fake, repo, tmp_path, start_from=branch)[0]
    assert not [path for path, _, _ in fake.state["calls"] if "/git/ref/" in path]


def test_a_start_from_branch_the_repository_lacks_is_refused(fake, repo, tmp_path):
    assert "does not exist" in refused(fake, repo, tmp_path, start_from="shepherd/5-gone")[0]


@pytest.mark.parametrize("field", ["backend", "model"])
@pytest.mark.parametrize("value", ["--gpus", "a b", "a;id", "$(id)", ""])
def test_a_backend_or_model_that_is_an_option_or_holds_shell_is_refused(fake, repo, tmp_path, field, value):
    assert refused(fake, repo, tmp_path, **{field: value}) == [f"{field} {value!r} is not a name"]


@pytest.mark.parametrize("hours", ["1", "7", "nan", "soon"])
def test_loop_hours_outside_the_range_are_refused(fake, repo, tmp_path, hours):
    assert "loop_hours" in refused(fake, repo, tmp_path, loop_hours=hours)[0]


@pytest.mark.parametrize(
    "schema", ["aklr/x.json", "/etc/passwd", "aklr/../impls/a.json", SCHEMA + "x", "README.md"]
)
def test_a_target_that_is_not_a_schema_on_main_is_refused(fake, repo, tmp_path, schema):
    assert "is not a schema file on main" in refused(fake, repo, tmp_path, schema=schema)[0]


@pytest.mark.parametrize(
    ("points", "reason"),
    [
        ('[{"m": 3}]', "is no Point of the schema"),
        ('[{"m": 1}, {"m": 1}]', "names a Point twice"),
        ('{"m": 1}', "is neither empty nor a JSON list"),
        ("[", "points is not JSON"),
    ],
)
def test_points_must_be_points_of_the_schema(fake, repo, tmp_path, points, reason):
    assert reason in " ".join(refused(fake, repo, tmp_path, points=points))


def test_an_issue_that_is_closed_or_lacks_the_running_label_is_refused(fake, repo, tmp_path):
    fake.state["issue"] = {"state": "closed", "labels": [{"name": "shepherd:idle"}]}
    assert refused(fake, repo, tmp_path) == [
        "issue #5 is closed, not open",
        "issue #5 does not have the label shepherd:running",
    ]


def test_the_campaigns_an_issue_has_are_counted_from_the_workflows_runs_whatever_their_state(
    fake, repo, tmp_path
):
    fake.state["runs"] = [a_run(77, status="in_progress"), a_run(70), a_run(71, issue="6")]
    assert run(fake, repo, "check", tmp_path / "out").returncode == 0
    fake.state["runs"].append(a_run(72, conclusion="failure"))
    assert refused(fake, repo, tmp_path / "again") == [
        "issue #5 has 2 campaigns, limits.campaigns_per_request is 2"
    ]


def several(*targets, **more):
    """The inputs of a run whose campaigns share a pod."""
    return {"issue": "5", "model": "claude-opus-5-5", "targets": json.dumps(list(targets)), **more}


def a_target(**more):
    return {"schema": SCHEMA, "mode": "new", "backend": "flydsl", **more}


def test_check_writes_a_spec_per_campaign_of_a_run_whose_campaigns_share_a_pod(fake, repo, tmp_path):
    fake.state["issue"]["labels"].append({"name": "x"})
    configure(repo, {**CONFIG, "limits": {**CONFIG["limits"], "campaigns_per_request": 4}})
    fake.state["runs"] = [a_run(77, status="in_progress", several=" x3"), a_run(70)]
    given = several(
        a_target(points=[{"m": 1}], loop_hours=1.5),
        a_target(points=[{"m": 2}], start_from="shepherd/5-abc"),
        a_target(points=[{"m": 512}], loop_hours=None, start_from=None),
    )
    out = tmp_path / "out"
    done = run(fake, repo, "check", out, given)
    assert done.returncode == 0, done.stdout + done.stderr
    specs = [json.loads((out / f"{place}/spec.json").read_text()) for place in range(3)]
    assert specs == json.loads(done.stdout)["campaigns"] and not (out / "spec.json").exists()
    assert [spec["id"] for spec in specs] == ["c77-0", "c77-1", "c77-2"]
    assert [spec["target"]["points"] for spec in specs] == [[{"m": 1}], [{"m": 2}], [{"m": 512}]]
    assert [spec["loop_hours"] for spec in specs] == [1.5, 2, 2]
    assert specs[1]["start_from"] == {"branch": "shepherd/5-abc", "sha": "c" * 40}
    assert "start_from" not in specs[0] and {spec["model"] for spec in specs} == {"claude-opus-5-5"}
    assert (out / "container.env").read_text().splitlines()[-1] == "MAX_JOBS=4"
    # The run before it had three campaigns, as its title says: one more is the request's fourth and last.
    fake.state["runs"] = [a_run(77, status="in_progress"), a_run(70, several=" x3")]
    assert run(fake, repo, "check", tmp_path / "one").returncode == 0
    assert "MAX_JOBS" not in (tmp_path / "one/container.env").read_text()
    again = run(fake, repo, "check", tmp_path / "two", several(a_target(), a_target(points=[{"m": 1}])))
    assert json.loads(again.stdout)["refused"] == [
        "issue #5 has 3 campaigns and this run 2 more, limits.campaigns_per_request is 4"
    ]


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"targets": "[]"}, "targets is not a JSON list of 1 to 4 campaigns"),
        ({"targets": "{"}, "targets is not a JSON list of 1 to 4 campaigns"),
        (several(*[a_target(points=[{"m": m}]) for m in (1, 2, 512)], a_target(), a_target(mode="reoptimize")),
         "targets is not a JSON list of 1 to 4 campaigns"),
        (several(a_target(), a_target()), "targets names a target twice"),
        (several(a_target(), schema=SCHEMA, backend="flydsl"),
         "has targets and backend, schema: a run with targets gives each campaign's there"),
        (several(a_target(), "x"), "targets[1] is not an object"),
        (several(a_target(), a_target(schema="README.md")), "targets[1] schema 'README.md' is not a schema file on main"),
        (several(a_target(mode="fast", points=[{"m": 1}])), "targets[0] mode 'fast' is not one of ['new', 'reoptimize']"),
        (several(a_target(loop_hours="2", points=[{"m": 1}])), "targets[0] loop_hours '2' is not a number"),
        (several(a_target(loop_hours=9, points=[{"m": 1}])), "targets[0] loop_hours 9 is outside limits.loop_hours, 1.5 to 6"),
        (several(a_target(backend=["-x"], points=[{"m": 1}])), "targets[0] backend is not a string"),
        (several(a_target(model="other", points=[{"m": 1}])), "targets[0] has 'model', which is not a campaign's"),
        (several(a_target(start_from="shepherd/6-abc")), "targets[0] start_from 'shepherd/6-abc' is not a branch shepherd/5-<slug>"),
        (several(a_target(points=[{"m": 3}])), "targets[0] points names {'m': 3}, which is no Point of the schema"),
    ],
)  # fmt: skip
def test_a_run_of_several_campaigns_is_refused_whole_for_what_one_of_them_breaks(
    fake, repo, tmp_path, given, reason
):
    done = run(fake, repo, "check", tmp_path / "out", {"issue": "5", "model": "claude-opus-5-5", **given})
    assert done.returncode == 1 and not (tmp_path / "out").exists(), done.stdout + done.stderr
    assert reason in json.loads(done.stdout)["refused"]


def test_every_reason_is_given_at_once_and_an_issue_is_a_number(fake, repo, tmp_path):
    assert len(refused(fake, repo, tmp_path, mode="fast", backend="-x", loop_hours="9", extra="1")) == 4
    assert refused(fake, repo, tmp_path, issue="5; id") == ["the issue '5; id' is not a number"]


@pytest.mark.parametrize(
    "change", [{"issue": "5 "}, {"issue": " 5"}, {"schema": " " + SCHEMA}, {"schema": SCHEMA + " "}]
)
def test_an_issue_or_schema_with_space_around_it_is_refused_for_its_run_would_not_be_counted(
    fake, repo, tmp_path, change
):
    assert refused(fake, repo, tmp_path, **change)


def test_results_write_what_each_completed_campaign_returned_and_index_every_run(fake, repo, tmp_path):
    files = {"result.json": '{"stage": "loop"}', "changes.patch": "From 0\n", "log_tail.txt": "tail\n"}
    fake.state["runs"] = [
        a_run(70),
        a_run(71, status="in_progress"),
        a_run(72, conclusion="failure"),
        a_run(73, issue="6"),
    ]
    fake.state["runs"] += [a_run(74, status="in_progress"), a_run(75, status="queued")]
    fake.state["runs"] += [a_run(76, status="in_progress"), a_run(78, several=" x3")]
    fake.state["waits"] = {"75": "queued", "76": "queued"}
    pod = "shepherd-campaign-b6c13d-36b05496-bf25l"
    fake.state["steps"] = {
        "70": [f"Pod {pod}"],
        "71": ["Set up job", f"Pod {pod}"],
        "74": ["Pod ", "Pod a); x"],
    }
    fake.state["artifacts"] = {"70": ["campaign"], "73": ["other", "campaign"], "78": ["campaign"]}
    shared = {
        "0/result.json": '{"id": "c78-0"}',
        "0/changes.patch": "From 0\n",
        "2/result.json": '{"id": "c78-2"}',
    }
    fake.state["zips"] = {
        "70": zipped({**files, "run.sh": "id\n", "../escape": "x", "sub/result.json": "{}"}),
        "78": zipped({**shared, "4/result.json": "{}", "1/run.sh": "id\n", "0/sub/result.json": "{}"}),
        "73": b"not a zip",
    }
    out = tmp_path / "out"
    done = run(fake, repo, "results", out)
    assert done.returncode == 0, done.stderr
    index = json.loads((out / "index.json").read_text())["campaigns"]
    assert sorted(index) == ["70", "71", "72", "73", "74", "75", "76", "78"]
    assert index["70"]["pod"] == index["71"]["pod"] == f"https://safe.example/training/detail?id={pod}"
    assert [index[name]["pod"] for name in ("72", "74", "75", "76")] == [None, None, None, None]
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
    # A run whose campaigns shared a pod returns each one's files in the folder of its place.
    assert index["78"]["returned"] == list(shared) and index["78"]["failed"] is None
    assert sorted(str(path.relative_to(out / "78")) for path in (out / "78").rglob("*.*")) == sorted(shared)
    assert index["78"]["title"].endswith(" x3")
    assert (index["74"]["status"], index["75"]["status"], index["76"]["status"]) == (
        "in_progress",
        "queued",
        "queued",
    )
    assert (index["73"]["issue"], index["73"]["returned"]) == ("6", [])
    assert "not a zip" in index["73"]["failed"]
    (query,) = [query for path, query, _ in fake.state["calls"] if path.endswith("/runs")]
    assert query["created"][0].startswith(">=20")


def test_an_artifact_larger_than_the_limit_is_not_written(fake, repo, tmp_path):
    fake.state["runs"] = [a_run(70), a_run(71), a_run(72), a_run(73)]
    fake.state["artifacts"] = {name: ["campaign"] for name in ("70", "71", "72", "73")}
    fake.state["zips"] = {
        "70": zipped({"result.json": "{}", "changes.patch": "0" * (2 << 20)}),
        "71": zipped({"result.json": os.urandom(5 << 20).hex()}),
        "72": zipped({f"{place}/result.json": os.urandom(300 << 10).hex() for place in range(4)}),
        "73": zipped({"0/result.json": "{}", "1/changes.patch": "0" * (2 << 20)}),
    }
    assert run(fake, repo, "results", tmp_path / "out").returncode == 0
    index = json.loads((tmp_path / "out/index.json").read_text())["campaigns"]
    assert "unpacks to more than" in index["70"]["failed"] and "larger than" in index["71"]["failed"]
    assert "unpacks to more than" in index["73"]["failed"]
    assert not list((tmp_path / "out").glob("7[01]/*"))
    # The limit is each campaign's: four campaigns' files may take four times it.
    assert index["72"]["failed"] is None and len(index["72"]["returned"]) == 4


def test_the_shepherds_configuration_has_every_key_the_scripts_read():
    shared = {"runner": json.loads(RUNNER.read_text())}
    assert "image" not in shared["runner"], "the image is the stack's"
    section = PLAYBOOK.read_text().split("\n## Task configuration\n", 1)[1].split("\n## ", 1)[0]
    own = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert set(own) == set(CONFIG) - {"runner"} and "image" not in own["campaign"]
    config = {**own, **shared}
    for name, keys in CONFIG.items():
        assert set(keys) <= set(config[name]), name
    assert config["campaign"]["timeout_minutes"] + 20 + 40 <= config["runner"]["timeout_minutes"]
    stack = json.loads((SHEPHERD.parents[2] / "stack.json").read_text())
    assert "@sha256:" in stack["aiter_image"]
