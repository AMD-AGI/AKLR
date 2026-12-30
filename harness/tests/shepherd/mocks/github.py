"""GitHub kept in memory: the runs, artifacts and comments of one issue."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common.github import GitHubError
from common.request.dispatch import admit_worker, ask_shepherd, stop_request, wake_shepherd

# The Shepherd of the scenario that the issue names, and the triage.
SHEPHERD = "inference-orchestrator.lock.yml"
TRIAGE = "shepherd.lock.yml"


class GitHub:
    """Runs, artifacts and comments. What the code under test sends changes them as GitHub would."""

    name = "o/r"

    def __init__(self, monkeypatch, directory):
        self.monkeypatch = monkeypatch
        self.directory = directory
        self.runs = {}
        self.artifacts = {}
        self.comments = []
        self.state = "open"
        self.labels = ["shepherd-inference"]
        self.now = datetime.now(timezone.utc) - timedelta(hours=1)
        self.stubborn_runs = set()
        # What Shepherd was last dispatched with.
        self.inputs = None
        # Of a run's artifacts.
        self.sizes = {}

    # What people, Shepherd and the workflows do.

    def say(self, body, author="ann", type="User"):
        comment = {
            "id": len(self.comments) + 1,
            "body": body,
            "user": {"login": author, "type": type},
            "created_at": self.tick(),
        }
        self.comments.append(comment)
        if body.startswith("/shepherd stop"):
            stop_request(self, 42, comment)

    def round(self, conclusion="success", issue=42):
        """Shepherd reads the issue and ends."""
        id = self._add_run(f"Shepherd #{issue}", SHEPHERD)
        self.end(id, conclusion)
        return id

    def label(self, label, sender="ann", type="User"):
        """A person, or the triage as the App, sets a label, and the request job runs. Returns the workflow it started."""
        self.labels.append(label)
        event = {"issue": self._issue(), "label": {"name": label}, "sender": {"login": sender, "type": type}}
        before = set(self.runs)
        ask_shepherd(self, event)
        return [self.runs[id]["path"] for id in set(self.runs) - before]

    def ask(self, body="/shepherd go on"):
        """A person writes a comment, and the request job runs. Returns whether it started a round."""
        self.say(body)
        event = {"issue": self._issue(), "comment": self.comments[-1], "sender": {"login": "ann"}}
        before = len(self.runs)
        ask_shepherd(self, event)
        return len(self.runs) > before

    def continued(self):
        """The run whose session the last round was told to continue."""
        return json.loads(self.inputs["aw_context"]).get("continuation_run_id")

    def dispatch(self, *targets, by_person=False, issue="42", branch="main", commit="0"):
        """Start a Worker. Returns its id, or why its plan job refused it."""
        id = self._add_run(f"Example #{issue or 0}", "kernel-worker.yml", branch, commit)
        targets = json.dumps([{"id": target} for target in targets])
        context = "" if by_person else json.dumps({"run_id": "1"})
        self.monkeypatch.chdir(self.directory)
        self.monkeypatch.setenv("GITHUB_RUN_ID", str(id))
        self.monkeypatch.setenv("GITHUB_REF_NAME", branch)
        self.monkeypatch.setenv("GITHUB_SHA", commit)
        self.monkeypatch.setenv("GITHUB_OUTPUT", str(self.directory / "output"))
        self.monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(self.directory / "summary"))
        self.monkeypatch.setenv(
            "INPUTS", json.dumps({"issue": issue, "targets": targets, "aw_context": context})
        )
        admit_worker(self)
        refused = Path("refused.txt")
        if refused.exists():
            assert (self.directory / "output").read_text() == "refused=true\n"
            (self.directory / "output").unlink()
            reason = refused.read_text()
            refused.unlink()
            self.artifacts[id]["refused"] = {"refused.txt": reason}
            self.end(id, "failure")
            return reason
        self.artifacts[id]["plan"] = {"plan.json": json.dumps({"targets": json.loads(targets)})}
        return id

    def end(self, id, conclusion="success"):
        self.runs[id].update(status="completed", conclusion=conclusion, updated_at=self.tick())
        if self.runs[id]["path"] == SHEPHERD and conclusion == "success":
            self.artifacts[id][f"durable-shepherd-scope-{id}-1"] = {}

    def wake(self):
        """The wake job. Returns whether it started a round, which then waits."""
        before = set(self.runs)
        assert wake_shepherd(self) == []
        started = set(self.runs) - before
        assert len(started) <= 1
        for id in started:
            self.runs[id]["status"] = "queued"
        return bool(started)

    def begin_round(self):
        """The waiting round begins, reads everything and ends."""
        (id,) = [id for id, run in self.runs.items() if run["status"] == "queued"]
        self.runs[id]["began_at"] = self.tick()
        self.end(id)

    def running(self):
        return [id for id, run in self.runs.items() if run["status"] == "in_progress"]

    def tick(self):
        self.now += timedelta(seconds=1)
        return self.now.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _add_run(self, title, workflow, branch="main", commit="0"):
        id = len(self.runs) + 10
        now = self.tick()
        self.artifacts[id] = {}
        self.runs[id] = {
            "id": id,
            "run_attempt": 1,
            "head_branch": branch,
            "head_sha": commit,
            "display_title": title,
            "path": workflow,
            "status": "in_progress",
            "conclusion": None,
            "created_at": now,
            "run_started_at": now,
            "updated_at": now,
        }
        return id

    # The API.

    def get(self, path):
        if path.startswith("collaborators/"):
            login = path.split("/")[1]
            if login == "stranger":
                raise GitHubError("gh: Not Found (HTTP 404)")
            return {"permission": "write" if login == "ann" else "read"}
        if path != "issues/42":
            return {"state": "closed"}
        return self._issue()

    def _issue(self):
        return {"number": 42, "state": self.state, "labels": [{"name": label} for label in self.labels]}

    def list(self, path, key=None):
        if key == "jobs":
            run = self.runs[int(path.split("/")[2])]
            if run.get("has_no_job"):
                return []
            return [{"started_at": run.get("began_at", run["created_at"])}, {"started_at": self.tick()}]
        if key == "workflow_runs":
            return [dict(run) for run in self.runs.values() if run["path"] == path.split("/")[2]]
        assert path.startswith("issues/42/comments")
        return self.comments

    def list_artifacts(self, run_id):
        files = self.artifacts[run_id]
        size = self.sizes.get(run_id, 0)
        return [
            {"name": name, "expired": False, "files": files[name], "size_in_bytes": size} for name in files
        ]

    def download_artifact(self, artifact, directory):
        for name, text in artifact["files"].items():
            path = Path(directory, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def send(self, method, path, body):
        if path.endswith("/dispatches"):
            assert body["ref"] == "main" and body["inputs"]["issue"] == "42"
            self.inputs = body["inputs"]
            self._add_run("Shepherd #42", path.split("/")[2])
        elif path.endswith("/cancel"):
            id = int(path.split("/")[2])
            if id in self.stubborn_runs:
                raise GitHubError("HTTP 409")
            self.end(id, "cancelled")
        elif path.endswith("/reactions"):
            self.comments[int(path.split("/")[2]) - 1]["applied"] = True
        else:
            self.say(body["body"], "bot", "Bot")
