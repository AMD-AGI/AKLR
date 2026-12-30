"""Runs the published Actions workflows with `act`, on the machine itself and without a network.

act evaluates the YAML as GitHub does: conditions, needs, outputs, matrices, reusable workflows and local actions. Its
`gh` and the actions of GitHub are stand-ins (bin/ and actions/), which reach the GitHub kept in memory through a server
of this process.
"""

import io
import json
import os
import re
import shutil
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common.github import BOT, GitHubError
from mocks.github import GitHub
from mocks.inference_request import ROOT, git

MOCKS = Path(__file__).parent
# What the jobs read of the repository.
SOURCES = (
    "harness/automations",
    "harness/scripts",
    "harness/skills/gpu-lock",
    ".github/workflows",
    "aklr",
    "stack.json",
)
# What act does not know, or would do with a container. A simulated target needs none.
UNSUPPORTED = (
    r"^ +deployment: false\n",
    r"^ +queue: max\n",
    r"^    container:\n      image: .*\n",
    r"^    container: .*\n",
)
# In the copy of the scripts: what a GPU, a model or an image is needed for.
SCRIPTS = "harness/automations/shepherd/scenarios/inference"
MAIN = r"(?<=if __name__ == \"__main__\":\n)"
# The benchmarks are not in the copy.
ANY_WORKLOAD = "    from scenarios.inference.workers import workload\n    workload.check_workload = lambda target: None\n"
STAND_INS = {
    f"{SCRIPTS}/workers/experiment/worker.py": (
        MAIN,
        f"    from mocks.workers import RecordedWorkload as WorkloadCli\n{ANY_WORKLOAD}",
    ),
    f"{SCRIPTS}/workers/plugin/worker.py": (
        MAIN,
        f"    from mocks.workers import Interface as PluginCheck\n{ANY_WORKLOAD}",
    ),
    f"{SCRIPTS}/workers/prepare.py": (MAIN, "    from mocks.workers import prepare_benchmark\n"),
    f"{SCRIPTS}/workers/run_on_version.sh": (r"-f prepared/install.env", "-f no-image"),
    # The agent answers that it wrote an interface.
    ".github/workflows/add-aklr-plugin.lock.yml": (
        r"(?s)\A.*",
        """name: add-aklr-plugin
on:
  workflow_call:
    inputs:
      version: {type: string}
      target: {type: string}
      directory: {type: string}
jobs:
  agent:
    runs-on: ubuntu-latest
    steps:
      - run: |
          test -n '${{ inputs.version }}' && jq -e .hotspot.call_site <<< '${{ inputs.target }}'
          test '${{ inputs.directory }}' = "interface-$(jq -r .id <<< '${{ inputs.target }}')"
""",
    ),
}
KEYS = {"runs": "workflow_runs", "artifacts": "artifacts", "jobs": "jobs"}


class ActionsHost(GitHub):
    def __init__(self, monkeypatch, directory):
        super().__init__(monkeypatch, directory)
        self.origin = directory / "origin"
        self._create_origin()
        # The workflows that were dispatched by gh, each with its inputs.
        self.dispatched = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def run_worker(self, workflow, *targets, by_person=False, **inputs):
        """Dispatch the Worker workflow and run it to its end. Returns its id and the result of each of its jobs."""
        id = self._add_run("Worker #42", f"{workflow}.yml", commit=git(self.origin, "rev-parse", "main"))
        context = "" if by_person else json.dumps({"run_id": "1"})
        inputs = {"issue": "42", "targets": json.dumps(targets), "aw_context": context, **inputs}
        results = self.run_workflow(workflow, "workflow_dispatch", {"inputs": inputs}, id)
        self.end(id, "failure" if "failure" in results.values() else "success")
        return id, results

    def run_workflow(self, workflow, event_name, event, id=1):
        """The result of each job that ran, by the job's name."""
        directory = self.directory / f"act-{len(list(self.directory.glob('act-*')))}"
        (directory / "home").mkdir(parents=True)
        event_file = directory / "event.json"
        event_file.write_text(json.dumps({"repository": {"default_branch": "main"}, **event}))
        references = set(re.findall(r"uses: (actions/[\w-]+)[\w/-]*@(\S+)", self._workflow_text()))
        environment = {
            "GITHUB_REPOSITORY": self.name,
            "GITHUB_RUN_ID": id,
            "GITHUB_RUN_ATTEMPT": 1,
            # act would take any branch at the same commit.
            "GITHUB_REF": "refs/heads/main",
            "MOCK_GITHUB": f"http://127.0.0.1:{self.server.server_port}",
            "MOCK_ORIGIN": self.origin,
            "PATH": f"{MOCKS / 'bin'}:{os.environ['PATH']}",
            "PYTHONPATH": f"{MOCKS.parent}:harness/automations/shepherd",
        }
        command = ["act", event_name, "--json", "--no-skip-checkout", "--directory", self.origin]
        command += ["--workflows", f".github/workflows/{workflow}.yml", "--eventpath", event_file]
        command += ["--secret", "GITHUB_TOKEN=token"]
        for label in ("ubuntu-latest", "aklr-gpu-mi355x"):
            command += ["--platform", f"{label}=-self-hosted"]
        for name, value in environment.items():
            command += ["--env", f"{name}={value}"]
        for repository, reference in sorted(references):
            stand_in = MOCKS / "actions" / repository.removeprefix("actions/")
            if stand_in.is_dir():
                command += ["--local-repository", f"{repository}@{reference}={stand_in}"]
        # act keeps its files and settings below the home directory.
        home = {**os.environ, "HOME": str(directory / "home"), "XDG_CACHE_HOME": str(directory / "cache")}
        done = subprocess.run(list(map(str, command)), env=home, capture_output=True, text=True)
        entries = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        self.log = "\n".join([*(entry["msg"].rstrip() for entry in entries), done.stderr])
        return {entry["jobID"]: entry["jobResult"] for entry in entries if entry.get("jobResult")}

    def list_artifacts(self, run_id):
        return [
            {**artifact, "id": f"{run_id}.{artifact['name']}"} for artifact in super().list_artifacts(run_id)
        ]

    def send(self, method, path, body):
        if path == "issues/42/comments":
            self.say(body["body"], BOT, "Bot")
        elif method == "PATCH":
            self.comments[int(path.split("/")[-1]) - 1].update(body)
        elif path.endswith("/dispatches"):
            self.dispatched.append((path.split("/")[2], body["inputs"]))
            super().send(method, path, body)
        else:
            super().send(method, path, body)

    # What the workflows see.

    def _create_origin(self):
        command = ["ls-files", "--cached", "--others", "--exclude-standard", "--", *SOURCES]
        for name in git(ROOT, *command).splitlines():
            if (ROOT / name).is_file() and not name.startswith("aklr/plugins/"):
                (self.origin / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / name, self.origin / name)
        # A simulated kernel asks torch for its GPUs from the root of the checkout.
        shutil.copy(MOCKS / "python/torch.py", self.origin)
        for file in (self.origin / ".github/workflows").glob("*.yml"):
            text = file.read_text()
            for pattern in UNSUPPORTED:
                text = re.sub(pattern, "", text, flags=re.M)
            # On GitHub every job has a machine of its own. Here the jobs of a matrix share the home directory.
            text = re.sub(r"^( +)fail-fast: false\n", r"\g<0>\1max-parallel: 1\n", text, flags=re.M)
            file.write_text(text)
        for name, (pattern, text) in STAND_INS.items():
            file = self.origin / name
            file.write_text(re.sub(pattern, lambda _, text=text: text, file.read_text(), count=1))
        git(self.origin, "init", "-q", "-b", "main")
        git(self.origin, "add", "--force", ".")
        git(self.origin, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "main")

    def _workflow_text(self):
        files = [*self.origin.glob(".github/workflows/*.yml"), *self.origin.rglob("action.yml")]
        return "\n".join(file.read_text() for file in files)

    def _handler(host):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    code, output = 0, host._answer(**request)
                except (GitHubError, KeyError) as error:
                    code, output = 1, str(error).encode()
                self.send_response(200)
                self.send_header("Exit-Code", str(code))
                self.end_headers()
                self.wfile.write(output)

            def log_message(self, *_):
                pass

        return Handler

    def _answer(self, arguments, input, run, directory):
        """What a command of gh prints."""
        if arguments[0] == "mock-upload":
            self.artifacts[int(run)][arguments[1]] = read_files(Path(directory), arguments[2])
        elif arguments[0] == "mock-download":
            files = self.artifacts[int(run)][arguments[1]]
            self.download_artifact({"files": files}, Path(directory, arguments[2]))
        elif arguments[:2] == ["workflow", "run"]:
            inputs = (
                json.loads(input) if input else dict([arguments[arguments.index("-f") + 1].split("=", 1)])
            )
            self.dispatched.append((arguments[2], inputs))
        else:
            return self._answer_api(arguments, input)
        return b""

    def _answer_api(self, arguments, input):
        path = arguments[-1].removeprefix(f"repos/{self.name}/")
        if "--method" in arguments:
            self.send(arguments[arguments.index("--method") + 1], path, json.loads(input))
            return b""
        if path.endswith("/zip"):
            run, name = path.split("/")[2].split(".", 1)
            return zip_files(self.artifacts[int(run)][name])
        if "--paginate" not in arguments:
            return json.dumps(self.get(path)).encode()
        key = KEYS.get(path.split("?")[0].split("/")[-1])
        items = self.list_artifacts(int(path.split("/")[2])) if key == "artifacts" else self.list(path, key)
        return json.dumps([{key: items} if key else items]).encode()


def read_files(directory, paths):
    """The files at the paths, one on each line, by their name in the artifact, as actions/upload-artifact names them."""
    lines = paths.split()
    left_out = [directory / line[1:] for line in lines if line.startswith("!")]
    roots = [directory / line for line in lines if not line.startswith("!")]
    files = {}
    for root in roots:
        # Of several paths each keeps its name.
        base = root if root.is_dir() and len(roots) == 1 else root.parent
        for file in [root, *root.rglob("*")]:
            if file.is_file() and not any(map(file.is_relative_to, left_out)):
                files[str(file.relative_to(base))] = file.read_text()
    return files


def zip_files(files):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as opened:
        for name, text in files.items():
            opened.writestr(name, text)
    return archive.getvalue()
