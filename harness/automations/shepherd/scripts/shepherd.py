"""The shepherd's deterministic side: requests, batches, limits, the progress comment and the status label.

A request is an issue a member labeled `shepherd`, frozen as the event carried it. Its record is
`<execution.state_dir>/requests/<issue>.json`; only this script writes it. Two workflows' agents read it, each
as an inbox the workflow hands over: the foreman's (workflows/foreman.md), which starts the workflow a request
needs and does itself a request no workflow does, and a playbook's (workflows/optimize-and-deliver-kernels.md).
Both answer through the `answer_request` safe output (INTERFACE.md has the formats). A batch is a Primus-SaFE workload,
and SaFE is this script's alone, in the playbook's `batch` job: it creates the workload from the specs the
agent asked for, waits for it, keeps what it returned and deletes it. Every command takes
`--config <RESOURCES.md>`, whose front matter is the configuration.

`shepherd.py enter --event-name <name> --actor <login> --members <JSON list of logins> [--event <payload>]
[--issue <n>] --main-sha <sha>` is the foreman's gate. A member's `shepherd` label freezes the issue's text:
the same text again resumes a request that waits for its owner or is idle, a changed text replaces the
request. Closing the issue stops its request. A member's dispatch with `--issue` takes that issue as if
labeled now. Whoever is not a member changes nothing (`refused`). A playbook's run that ended is nobody's.
Then it observes, as below.
`shepherd.py observe --main-sha <sha> [--issue <n>]` looks at every open request: the pull requests by the
marker `shepherd-campaign: <id>` in their body, a batch whose job was lost. It writes the run's inbox and
prints `{"due": <whether the agent has anything to do>}`. With `--issue`, a playbook's gate: only that request.
`shepherd.py handover --to <dir> [--playbook <name>]` runs as the agent's job starts: it writes there the
requests of this run's inbox as they are now, less the ones another run's agent has, with what their batches
returned, and marks each as that run's pass. It prints `{"requests": [<issue>, ...]}`; an empty list means
the agent has nothing to do.
`shepherd.py record --answers <gh-aw's agent output>` checks each `answer_request` item against its request
and the limits and records it: its verdicts on what a batch returned, the specs of the next batch. An answer
counts only for a request that run's agent was handed, and the foreman's only for one no playbook has.
`shepherd.py batch --issue <n>` is the run's batch job: it creates the workload of the batch this run's agent
asked for, waits until its worker ended, the request stopped or its time is over, unpacks what it returned
to `<execution.work_dir>/batches/<batch>/`, deletes the workload and records what the campaigns came to.
`shepherd.py release --issue <n>` runs after it whatever happened: a workload the job left is deleted.
`shepherd.py progress` rewrites each request's one comment and sets its `shepherd:<status>` label, and ends
this run's passes.

Environment: `GITHUB_REPOSITORY`, `GITHUB_RUN_ID` (a pass is its run's), `GITHUB_SHA` (observe, batch),
`GITHUB_RUN_ATTEMPT` (batch); `SHEPHERD_SAFE_API_KEY` (batch, release); `gh` needs a token that may write
issues and pull requests.
Exit 2: error.
"""

import argparse
import base64
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # harness/automations/shepherd
# What a batch's pod runs, and the files that ride along with it.
WORKER = HERE / "campaign-runner"
sys.path[:0] = [str(HERE), str(WORKER)]  # -I imports no sibling module otherwise
import campaign_io  # noqa: E402
from safe import Safe  # noqa: E402

# The workflow whose agent asks for batches: its `allowed-files` are the paths a campaign may change.
WORKFLOW = ROOT / "workflows/optimize-and-deliver-kernels.md"
# The safe output the agent answers with, and its inputs that carry JSON.
ANSWER, STRUCTURED = "answer_request", ("plan", "limits", "outcomes", "batch")
# How long a pass, its inbox and what a batch returned are kept: far longer than a run lasts.
KEPT = timedelta(days=3)
# What each structured input of an answer is, once read back from its string.
SHAPES = {"plan": dict, "limits": dict, "outcomes": list, "batch": dict}
SCHEMA_PATH = re.compile(r"aklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json")
MARKER = re.compile(r"shepherd-campaign:\s*(\d+-b\d+-c\d+)")
STATUSES = ("queued", "running", "needs-owner", "idle", "done")
# The records' format. One of another format is not read: its request starts anew when a member labels its issue.
VERSION = 2
# The stages a campaign's result may name (scripts/campaign-runner/campaign_io.py), before `RAN`.
STAGES = ("started", "prepare", "no-time", "loop", "finalize", "validated")
# A campaign's stages that mean its loop ran (scripts/campaign-runner/campaign_io.py).
RAN = ("loop", "finalize", "validated")
# Outcomes that use up one of a target's attempts.
COUNTED = ("delivered", "delivered-below-goal", "no-gain", "rejected")
DELIVERED = ("delivered", "delivered-below-goal")
SPEC_FIELDS = {"target", "mode", "backend", "loop_hours", "model", "goal", "brief"}
GOALS = {"entry_bar": False, "speedup": True, "roofline": True}
# Passes a playbook's agent may leave a request unanswered before its owner is asked.
UNANSWERED = 3
# How long a run holds a request, when it never ends its pass: longer than its agent, detection and answer take.
PASS = timedelta(minutes=120)
# What the pod prints last (scripts/campaign-runner/entrypoint.sh).
DONE, ERROR = re.compile(r"SHEPHERD_DONE (\d+) (\d+) ([0-9a-f]{64})"), re.compile(r"SHEPHERD_ERROR (.*)")
# SaFE's phases of a workload that will not run again.
OVER = ("Failed", "Stopped", "Succeeded")
# What the pod runs: the batch's worker from this repository at the workflow's commit.
ENTRY = (
    'd=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 '
    'https://github.com/{repository}.git {commit} && git -C "$d" checkout -q FETCH_HEAD && '
    'exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"'
)


def now():
    return datetime.now(timezone.utc)


def stamp(time=None):
    return (time or now()).isoformat(timespec="seconds")


def pause(seconds):
    time.sleep(seconds)


def gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def clipped(value, limit):
    return value[:limit] if isinstance(value, str) else ""


class Shepherd:
    def __init__(self, config):
        self.config = config
        self.repository = os.environ["GITHUB_REPOSITORY"]
        # A pass belongs to the workflow run whose gate made it: runs overlap.
        self.run = os.environ["GITHUB_RUN_ID"]
        if not re.fullmatch(r"[0-9]+", self.run):
            raise ValueError("GITHUB_RUN_ID is not a run's number")
        self.state = Path(config["execution"]["state_dir"])
        self.work = Path(config["execution"]["work_dir"])
        self.limits = config["limits"]
        self.ranges = config["request"]
        self.workload = config["workload"]
        self.queue_minutes = int(self.workload["queue_minutes"])

    @contextmanager
    def locked(self):
        """One command at a time on the records: gates overlap, and a batch's job waits for hours beside them."""
        self.state.mkdir(parents=True, exist_ok=True)
        with open(self.state / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    # Records.

    def load(self, issue):
        path = self.state / "requests" / f"{int(issue)}.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        return record if record.get("version") == VERSION else None

    def records(self):
        paths = sorted((self.state / "requests").glob("*.json"), key=lambda path: int(path.stem))
        return [record for path in paths if (record := self.load(path.stem))]

    def save(self, record, bump=True):
        """`bump`: the change is one the agent's answer must have seen (the answer's `rev`)."""
        if bump:
            record["rev"] += 1
        directory = self.state / "requests"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{record['issue']}.tmp"
        temporary.write_text(json.dumps(record, indent=1))
        os.replace(temporary, directory / f"{record['issue']}.json")

    def flying(self, record):
        """The pass of the run that has the request now: handed over, and neither answered nor ended."""
        held = record.get("pass")
        if held and now() < datetime.fromisoformat(held["at"]) + PASS:
            return held
        return None

    @staticmethod
    def due(record, why):
        record["todo"] = sorted({*record["todo"], why})

    def ask_owner(self, record, alert):
        """A stop the request did not ask for: nothing more runs until a member labels the issue again."""
        record.update(status="needs-owner", alert=alert)
        # The foreman's, once: it starts the doctor.
        self.due(record, "stopped")

    # A request's text.

    def freeze(self, event):
        issue = event["issue"]
        number, body = int(issue["number"]), issue.get("body") or ""
        if issue.get("state") == "closed":
            return {"issue": number, "frozen": False, "why": "the issue is closed"}
        if not body.strip():
            gh(
                "api",
                f"repos/{self.repository}/issues/{number}/comments",
                "-f",
                "body=shepherd: this issue is empty; nothing was requested.",
            )
            return {"issue": number, "frozen": False, "why": "the issue is empty"}
        sha = hashlib.sha256(body.encode()).hexdigest()
        fresh = {
            "frozen": {"text": body, "by": event["sender"]["login"], "at": stamp(), "sha256": sha},
            "status": "queued",
            "message": "",
            "alert": None,
            "limits": {},
            "plan": None,
            "stopped_at": None,
            "closed_at": None,
            "unanswered": 0,
        }
        record = self.load(number)
        if record is None:
            record = {
                "version": VERSION,
                "issue": number,
                "rev": 0,
                **fresh,
                "batches": [],
                "batches_base": 0,
            }
            record.update(todo=["new"], playbook=None, comment=None)
        elif record.get("closed_at") or sha != record["frozen"]["sha256"]:
            # A member labeled the edited issue again: its text is the request now, read anew. What ran
            # stays, as the targets' attempts; a batch still running is harvested under the new plan.
            record.update(fresh, batches_base=len(record["batches"]))
            record["todo"] = ["replaced"]
        elif record["status"] in ("needs-owner", "idle"):
            # The owner's answer to a question, and to "nothing is left", is to label the issue again.
            record.update(status="queued", alert=None, unanswered=0, batches_base=len(record["batches"]))
            record["todo"] = sorted({*record["todo"], "resumed"} - {"stopped"})
        else:
            return {"issue": number, "frozen": False, "why": "the request is already frozen from this text"}
        self.save(record)
        return {"issue": number, "frozen": True, "why": record["todo"]}

    def stop(self, event):
        record = self.load(event["issue"]["number"])
        if record is None or record.get("stopped_at") or record.get("closed_at"):
            return {"stopped": False}
        # The job that waits for its batch reads this and ends it; the agent closes the request after.
        record["stopped_at"] = stamp()
        self.save(record)
        return {"stopped": True}

    def enter(self, name, event, actor, members, issue, main_sha):
        """The foreman's gate: what the event changes of a request, if a member caused it, then a look."""
        if name == "issues":
            if event["repository"]["full_name"] != self.repository:
                raise ValueError(f"the event is of {event['repository']['full_name']}, not {self.repository}")
            labels = [label["name"] for label in event["issue"].get("labels") or []]
            if event.get("action") == "labeled" and (event.get("label") or {}).get("name") == "shepherd":
                change = self.freeze
            elif event.get("action") == "closed" and "shepherd" in labels:
                change = self.stop
            else:
                return {"due": False, "why": "not a request's event"}
            who = (
                ("caused the event", event["sender"]["login"]),
                ("wrote the issue", event["issue"]["user"]["login"]),
            )
        elif name in ("workflow_dispatch", "push"):
            change, who = None, (("started this run", actor),)
            if issue:
                # As an issues event of now: dispatching it approves its text as it stands.
                fetched = json.loads(gh("api", f"repos/{self.repository}/issues/{int(issue)}"))
                if "pull_request" in fetched:
                    raise ValueError(f"#{issue} is not an issue")
                event, change = {"issue": fetched, "sender": {"login": actor}}, self.freeze
                who += (("wrote the issue", fetched["user"]["login"]),)
        elif name == "workflow_run":
            # Nobody's: only what members froze is looked at.
            change, who = None, ()
        else:
            raise ValueError(f"the foreman has no entry for a {name} event")
        for role, login in who:
            if login not in members:
                return {"due": False, "refused": f"{login}, who {role}, is not a member"}
        if change:
            change(event)
        return self.observe(main_sha)

    # Batches.

    @staticmethod
    def live(record):
        return [batch for batch in record["batches"] if not batch.get("ended_at")]

    def running(self):
        """Batches that hold or are about to hold a node, over all requests."""
        return sum(len(self.live(record)) + bool(record.get("asked")) for record in self.records())

    def batches_left(self, record):
        asked = record["limits"].get("max_batches", self.ranges["max_batches"]["default"])
        return max(0, int(asked) - (len(record["batches"]) - record["batches_base"]))

    def deadline(self, batch):
        """When the batch's workload is over whatever it did: its limit, its wait for a node, and a margin."""
        return datetime.fromisoformat(batch["submitted_at"]) + timedelta(
            minutes=batch["timeout_minutes"] + self.queue_minutes + 15
        )

    def held(self, record):
        """Why the request gets no batch now, if so."""
        if self.config["mode"] != "run":
            return f"the mode is {self.config['mode']}: no batch is created"
        if record.get("stopped_at"):
            return "the request is stopped"
        if record["status"] in ("needs-owner", "done"):
            return f"the request is {record['status']}"
        if self.live(record) or record.get("asked"):
            return "the request has a batch running"
        if self.batches_left(record) < 1:
            return "the request has used its batches"
        if self.running() >= self.limits["max_running_batches"]:
            return f"{self.limits['max_running_batches']} batches are running already"
        if not self.workload.get("model_secret"):
            return "workload.model_secret is empty: a batch has no model access"
        return None

    def ended(self, record, batch, why, returned):
        """The batch's workload is over: what its campaigns came to, from the files it returned (or none)."""
        batch["ended"], batch["ended_at"] = clipped(why, 300) or "the batch ended", stamp()

        def read(path):
            try:
                return json.loads((returned / path).read_text()) if returned else None
            except (OSError, ValueError):
                return None

        stage = (read("batch.json") or {}).get("stage")
        batch["stage"] = stage if stage in ("bootstrap", "campaigns") else None
        import yaml

        front = yaml.safe_load(WORKFLOW.read_text().split("---")[1])
        allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
        for campaign in batch["campaigns"] if batch["stage"] == "campaigns" else []:
            result = read(f"{campaign['id']}/result.json")
            if not isinstance(result, dict) or result.get("stage") not in STAGES:
                continue
            campaign["stage"], files = result["stage"], result.get("changed_files")
            files = [file for file in files if isinstance(file, str)] if isinstance(files, list) else []
            outside = [file for file in files if not any(fnmatch.fnmatch(file, glob) for glob in allowed)]
            if campaign["stage"] == "started":
                campaign.update(outcome="prepare-failed", summary="forge_task prepare failed")
            elif campaign["stage"] in ("prepare", "no-time"):
                campaign.update(outcome="infra-failed", summary="the loop did not start")
            elif outside:
                campaign.update(
                    outcome="rejected", summary=f"changes {outside[0]}, outside the workflow's allowed-files"
                )
            elif campaign["stage"] == "finalize":
                campaign.update(outcome="rejected", summary="the batch's own checks failed")
        for campaign in batch["campaigns"]:
            if not campaign.get("stage") and not campaign.get("outcome"):
                campaign.update(outcome="infra-failed", summary=batch["ended"])
        if record.get("stopped_at"):
            return
        if not any(campaign.get("stage") in RAN for campaign in batch["campaigns"]):
            # Nothing reached its loop: the environment, not the targets. Another batch would fail alike.
            where = " in its bootstrap" if batch["stage"] == "bootstrap" else ""
            self.ask_owner(
                record,
                f"Batch `{batch['name']}` started no optimization loop ({batch['ended']}{where}). Nothing "
                "more is created until a member labels the issue `shepherd` again.",
            )
        else:
            # The next run's agent judges what returned, and asks for the next batch or closes.
            self.due(record, "harvest")

    def payload(self, batch):
        """The batch's workload, as SaFE's REST API takes it (RESOURCES.md says where each value is from)."""
        workload, runtime = self.workload, self.config["runtime"]
        # The image AKLR's GPU CI tests the batch's main commit in, pinned by digest.
        stack = gh(
            "api", "-H", "Accept: application/vnd.github.raw",
            f"repos/{self.repository}/contents/stack.json?ref={batch['main_sha']}",
        )  # fmt: skip
        image = json.loads(stack).get(workload["image_key"])
        if not isinstance(image, str) or "@sha256:" not in image:
            raise ValueError(f"stack.json's {workload['image_key']} is not an image pinned by digest")
        # SaFE counts from the moment the workload is created, the wait for a node included; the pod limits the worker.
        seconds = (batch["timeout_minutes"] + self.queue_minutes) * 60
        specs = [
            {name: value for name, value in campaign["spec"].items() if name not in ("id", "card")}
            for campaign in batch["campaigns"]
        ]
        entry = ENTRY.format(repository=self.repository, commit=os.environ["GITHUB_SHA"])
        return {
            "workloadId": batch["name"],
            "displayName": batch["name"],
            "workspaceId": workload["workspace_id"],
            "groupVersionKind": {"kind": workload["kind"], "version": "v1"},
            "resources": [dict(workload["resources"])],
            "images": [image],
            "useWorkspaceStorage": False,
            "entryPoints": [base64.b64encode(entry.encode()).decode()],
            "priority": workload["priority"],
            "timeout": seconds,
            # A batch leaves the GPUs idle while it installs and while its agents think.
            "lowUtilizationExempt": bool(workload["low_utilization_exempt"]),
            # The model's access is SaFE's to mount: the workload carries no key.
            "secrets": [{"id": workload["model_secret"], "type": "general"}],
            "env": {
                "MAIN_SHA": batch["main_sha"],
                "REPOSITORY": self.repository,
                "SHEPHERD_BATCH": batch["batch"],
                "SHEPHERD_SPECS": base64.b64encode(json.dumps(specs).encode()).decode(),
                "SHEPHERD_MODEL_SECRET": workload["model_secret"],
                "TIMEOUT_MINUTES": str(batch["timeout_minutes"]),
                "SAFE_DEADLINE": str(int(now().timestamp()) + seconds),
                "HYPERLOOM_SHA": str(runtime["hyperloom_sha"]),
                "CLAUDE_VERSION": str(runtime["claude_version"]),
                "EFFORT": str(runtime["effort"]),
            },
        }

    def safe(self):
        return Safe(self.workload["url"], self.workload.get("ca_urls"))

    def batch(self, issue):
        """The run's batch job: the workload of the batch this run's agent asked for, from its creation to its delete."""
        with self.locked():
            record = self.load(issue)
            asked = (record or {}).get("asked")
            if not asked or asked["run"] != self.run:
                return {"batch": None}
            del record["asked"]
            why = self.held(record)
            if why:
                record["refused"] = [*(record.get("refused") or []), f"batch: {why}"][-5:]
                self.refresh(record)
                self.save(record)
                self.publish()
                return {"batch": None, "refused": why}
            digest = hashlib.sha256()
            for path in sorted(path for path in WORKER.iterdir() if path.is_file()):
                digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
            attempt = os.environ["GITHUB_RUN_ATTEMPT"]
            if not re.fullmatch(r"[0-9]+", attempt):
                raise ValueError("GITHUB_RUN_ATTEMPT is not a number")
            batch = {
                # SaFE answers 200 to an ID it has had and creates nothing, and a request whose record is
                # gone counts its batches from one again: the run and its attempt make the name a new one.
                "name": f"shp-{asked['batch']}-{self.run}-{attempt}",
                "batch": asked["batch"],
                "run": self.run,
                "worker_sha256": digest.hexdigest(),
                "main_sha": asked["main_sha"],
                "submitted_at": stamp(),
                "timeout_minutes": asked["timeout_minutes"],
                "campaigns": asked["campaigns"],
            }
            name = batch["name"]
            record["batches"].append(batch)
            self.refresh(record)
            # Recorded before it exists: a job lost right after the create leaves no workload nobody knows of.
            self.save(record)
            try:
                safe = self.safe()
                safe.create(self.payload(batch))
            except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as error:
                self.ended(record, batch, f"its workload was not created: {error}", None)
                self.refresh(record)
                self.save(record)
                self.publish()
                return {"batch": batch["batch"], "ended": batch["ended"]}
            self.publish()
        why, lines = self.watch(safe, issue, name)
        returned = None
        if lines:
            try:
                returned = self.collect(safe, name, batch["batch"], lines)
            except (ValueError, OSError) as error:
                why = f"its output could not be read: {error}"
        try:
            safe.delete(name)
        except RuntimeError as error:
            why = f"{why}; {error}"
        with self.locked():
            record = self.load(issue)
            batch = next(batch for batch in record["batches"] if batch["name"] == name)
            self.ended(record, batch, why, returned)
            self.refresh(record)
            self.save(record)
            self.publish()
        return {"batch": batch["batch"], "ended": batch["ended"], "stage": batch["stage"]}

    def watch(self, safe, issue, name):
        """Looks at the workload until it is over: why, and how many lines of its log hold its output."""
        while True:
            state = safe.state(name)
            tail = safe.log(name, state, 50) if state else []
            with self.locked():
                record = self.load(issue)
                batch = next(batch for batch in record["batches"] if batch["name"] == name)
                phase = (
                    " ".join(filter(None, [state.get("phase"), state.get("message")])) if state else "absent"
                )
                started = bool(state) and state.get("phase") == "Running" and not batch.get("started_at")
                if started or clipped(phase, 200) != batch.get("phase"):
                    # Shown in the progress comment: why a batch still waits is SaFE's to say.
                    batch["phase"] = clipped(phase, 200)
                    if started:
                        batch["started_at"] = stamp()
                    self.save(record, bump=False)
                    self.publish()
            if record.get("stopped_at"):
                return "the request was stopped", 0
            if state is None:
                return "SaFE has no such workload", 0
            done = [found for line in tail if (found := DONE.search(line))]
            if done:
                return "the worker ended", int(done[-1].group(2)) + 4000
            error = [found for line in tail if (found := ERROR.search(line))]
            if error:
                return error[-1].group(1), 0
            if state.get("phase") in OVER:
                return f"SaFE ended the workload: {phase}", 0
            if batch.get("started_at") and state.get("phase") != "Running":
                # SaFE keeps the workload and queues it for another node, where the worker starts from nothing.
                return f"its pod stopped running and a new one would start the batch over: {phase}", 0
            if now() > self.deadline(batch):
                return "the workload outlived its time limit", 0
            pause(int(self.workload["poll_seconds"]))

    def collect(self, safe, name, batch, lines):
        """What the worker left in `$OUTPUT`, from the pod's log to `<work_dir>/batches/<batch>/`."""
        target = self.work / "batches" / batch
        shutil.rmtree(target, ignore_errors=True)
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            log.write("\n".join(safe.log(name, safe.state(name) or {}, lines)))
            log.flush()
            campaign_io.unpack(log.name, target)
        return target

    def release(self, issue):
        """After the batch job, whatever became of it: a workload it left holds a node."""
        with self.locked():
            record = self.load(issue)
            left = [
                batch["name"]
                for batch in self.live(record or {"batches": []})
                if batch.get("run") == self.run
            ]
        if not left:
            return {"released": None}
        why = "its job ended before the batch did"
        try:
            self.safe().delete(left[0])
        except RuntimeError as error:
            why = f"{why}; {error}"
        with self.locked():
            record = self.load(issue)
            batch = next(batch for batch in record["batches"] if batch["name"] == left[0])
            self.ended(record, batch, why, None)
            self.refresh(record)
            self.save(record)
            self.publish()
        return {"released": left[0]}

    # Pull requests.

    def pull_requests(self):
        """Every pull request whose body carries a campaign's marker, by campaign."""
        search = ("pr", "list", "--repo", self.repository, "--state", "all", "--limit", "200")
        search += ("--search", '"shepherd-campaign:" in:body', "--json")
        try:
            listed = json.loads(gh(*search, "number,state,isDraft,body,url,statusCheckRollup"))
        except subprocess.CalledProcessError:
            # The token may not read checks: the pull requests are still recorded, their CI shown as unknown.
            listed = [
                {**pull, "checks": "?"} for pull in json.loads(gh(*search, "number,state,isDraft,body,url"))
            ]
        found = {}
        for pull in listed:
            marker = MARKER.search(pull.get("body") or "")
            if marker:
                rollup = pull.get("statusCheckRollup") or []
                concluded = [check.get("conclusion") or check.get("state") or "" for check in rollup]
                if any(c in ("FAILURE", "ERROR", "TIMED_OUT", "CANCELLED") for c in concluded):
                    checks = "failing"
                elif any(c in ("", "PENDING", "EXPECTED") for c in concluded):
                    checks = "pending"
                else:
                    checks = "passing" if concluded else "none"
                found.setdefault(marker.group(1), {**pull, "checks": pull.get("checks") or checks})
        return found

    def observe_pulls(self, record, pulls):
        changed = False
        label = self.config["publication"].get("ci_gpu_label")
        for batch in record["batches"]:
            for campaign in batch["campaigns"]:
                pull = pulls.get(campaign["id"])
                if pull is None:
                    asked = campaign.get("proposed_at")
                    if asked and not campaign.get("outcome"):
                        if now() > datetime.fromisoformat(asked) + timedelta(hours=1):
                            # The batch's files went with its workload: the request cannot be made again.
                            campaign.update(outcome="infra-failed", summary="its pull request never appeared")
                            changed = True
                    continue
                if campaign.get("pr") != pull["number"]:
                    campaign.update(pr=pull["number"], pr_url=pull["url"])
                    campaign["outcome"] = campaign.get("proposed") or "delivered"
                    if label:
                        # The labels' own endpoint: `gh pr edit` first reads fields GitHub no longer has.
                        gh(
                            "api",
                            f"repos/{self.repository}/issues/{pull['number']}/labels",
                            "-f",
                            f"labels[]={label}",
                        )
                    changed = True
                if campaign.get("pr_state") != pull["state"]:
                    # Recorded and shown; the agent reads it with its next inbox, and is not started for it.
                    campaign["pr_state"] = pull["state"]
                    changed = True
                # Shown, never decided on: not a change the agent must have seen.
                campaign.update(pr_draft=pull["isDraft"], pr_checks=pull["checks"])
        return changed

    def observe(self, main_sha, issue=None):
        records = [record for record in self.records() if not record.get("closed_at")]
        pulls = self.pull_requests() if any(record["batches"] for record in records) else {}
        for record in records:
            changed = False
            for batch in self.live(record):
                if now() > self.deadline(batch):
                    # Its job would have ended it: the job was lost, and SaFE's own limit has ended the workload.
                    self.ended(
                        record, batch, "the job that waited for the batch ended without its result", None
                    )
                    changed = True
            asked = record.get("asked")
            if asked and now() > datetime.fromisoformat(asked["at"]) + PASS:
                # Neither its run's batch job nor its last job ran.
                self.unasked(record)
                changed = True
            if (
                record.get("stopped_at")
                and not self.live(record)
                and not asked
                and "stopping" not in record["todo"]
            ):
                # Once no batch of a stopped request is left, the agent closes it.
                self.due(record, "stopping")
                changed = True
            changed |= self.observe_pulls(record, pulls)
            self.refresh(record)
            # An agent that has the request answers the `rev` it was handed: what a gate finds meanwhile is
            # recorded and stays to do, and does not void its answer.
            self.save(record, bump=changed and not self.flying(record))
        if issue is None:
            due = [record for record in records if record["todo"]]
        else:
            # A playbook's gate: its request, unless all that is to do is the foreman's.
            due = [
                record
                for record in records
                if record["issue"] == int(issue) and set(record["todo"]) - {"stopped"}
            ]
        self.write_inbox(main_sha, due)
        # What `record` checks this run's answers against: the commit and the requests the agent was given,
        # not ones it names.
        passes = self.state / "passes"
        passes.mkdir(exist_ok=True)
        (passes / f"{self.run}.json").write_text(
            json.dumps({"main_sha": main_sha, "issues": [record["issue"] for record in due]})
        )
        oldest = (datetime.now(timezone.utc) - KEPT).timestamp()
        for kept in (passes, self.work / "inbox", self.work / "batches"):
            for old in kept.iterdir() if kept.is_dir() else ():
                if old.stat().st_mtime < oldest:
                    shutil.rmtree(old) if old.is_dir() else old.unlink()
        return {"due": bool(due), "requests": {record["issue"]: record["todo"] for record in due}}

    def unasked(self, record):
        asked = record.pop("asked")
        self.ask_owner(
            record,
            f"Batch `{asked['batch']}` was not created: the job that creates it did not run (workflow run "
            f"{asked['run']}). Label the issue `shepherd` again to retry.",
        )

    def refresh(self, record):
        """The status the facts force; the rest of it is the agent's proposal or a breaker's."""
        busy = self.live(record) or record.get("asked")
        if record.get("closed_at"):
            record["status"] = "done"
        elif busy and record["status"] in ("queued", "idle"):
            record["status"] = "running"
        elif not busy and record["status"] == "running":
            record["status"] = "queued"

    def attempts(self):
        """What every request's campaigns came to, for the agent to leave settled targets alone."""
        return [
            {
                "issue": record["issue"],
                "schema": campaign["spec"]["target"]["schema"],
                "points": campaign["spec"]["target"].get("points"),
                "outcome": campaign.get("outcome"),
                "worker": batch.get("worker_sha256"),
                "pr_state": campaign.get("pr_state"),
            }
            for record in self.records()
            for batch in record["batches"]
            for campaign in batch["campaigns"]
        ]

    def request(self, record):
        """A request as an inbox shows it."""
        batches = []
        for batch in record["batches"]:
            returned = bool(batch.get("ended_at")) and not batch.get("harvested_at")
            state = "returned" if returned else "ended" if batch.get("ended_at") else "live"
            batches.append(
                {
                    "name": batch["name"],
                    "batch": batch["batch"],
                    "state": state,
                    "phase": batch.get("phase"),
                    "ended": batch.get("ended"),
                    "stage": batch.get("stage"),
                    # Its files, in a folder of this name beside the inbox.
                    "files": batch["batch"]
                    if returned and (self.work / "batches" / batch["batch"]).is_dir()
                    else None,
                    "campaigns": [
                        {
                            key: campaign.get(key)
                            for key in ("id", "stage", "outcome", "proposed", "pr", "pr_state")
                        }
                        | {"target": campaign["spec"]["target"]}
                        for campaign in batch["campaigns"]
                    ],
                }
            )
        busy = self.live(record) or record.get("asked")
        return {
            "issue": record["issue"],
            "rev": record["rev"],
            "why": record["todo"],
            "status": record["status"],
            # Why the script stopped the request for its owner, when it did.
            "alert": record.get("alert"),
            # The workflow whose agent last had the request.
            "playbook": record.get("playbook"),
            "stopped": bool(record.get("stopped_at")),
            "text": record["frozen"]["text"],
            "limits": record["limits"],
            "plan": record["plan"],
            # What the last answer asked for and did not get, or why it could not be read.
            "refused": record.get("refused") or [],
            "batches": batches,
            "batches_left": 0 if busy else self.batches_left(record),
            # The request's next batch, should the agent ask for one.
            "next_batch": f"{record['issue']}-b{len(record['batches']) + 1}",
        }

    def write_inbox(self, main_sha, due):
        inbox = {
            "main_sha": main_sha,
            # The workflow's own commit: what a batch's pod runs is fetched at it.
            "commit": os.environ["GITHUB_SHA"],
            "mode": self.config["mode"],
            "limits": {**self.limits, "request": self.ranges},
            "running_batches": self.running(),
            "attempts": self.attempts(),
            "requests": [self.request(record) for record in due],
        }
        # One folder the workflow hands to the agent whole.
        box = self.work / "inbox" / self.run
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir(parents=True)
        (box / "inbox.json").write_text(json.dumps(inbox, indent=1))

    def handover(self, to, playbook=None):
        """What of this run's inbox the agent gets: as the requests are now, since no later run comes for them.

        `playbook` names the workflow whose agent takes the request; without it the agent is the foreman's.
        """
        to = Path(to)
        to.mkdir(parents=True, exist_ok=True)
        inbox = json.loads((self.work / "inbox" / self.run / "inbox.json").read_text())
        handed = []
        for request in inbox["requests"]:
            record = self.load(request["issue"])
            if record is None or record.get("closed_at") or not record["todo"]:
                continue
            # Another run has it: two would each start its playbook, or each ask for its batch. A playbook's
            # run takes the request from the foreman that started it.
            held = self.flying(record)
            if held and held["run"] != self.run and (playbook is None or held["by"] == "playbook"):
                continue
            if playbook and not set(record["todo"]) - {"stopped"}:
                continue
            if playbook and record.get("unanswered", 0) >= UNANSWERED:
                record.update(todo=[], unanswered=0)
                record.pop("pass", None)
                self.ask_owner(
                    record,
                    f"The agent left this request unanswered {UNANSWERED} times; see the workflow's "
                    "runs. Label the issue `shepherd` again to retry.",
                )
                self.save(record)
                continue
            handed.append(self.request(record))
            by = "playbook" if playbook else "foreman"
            record["pass"] = {"run": self.run, "at": stamp(), "by": by, "todo": list(record["todo"])}
            if playbook:
                record["unanswered"] = record.get("unanswered", 0) + 1
                record["playbook"] = playbook
                for batch in handed[-1]["batches"]:
                    if batch["files"]:
                        shutil.copytree(
                            self.work / "batches" / batch["files"], to / batch["files"], dirs_exist_ok=True
                        )
            else:
                # Told once: the foreman starts the doctor for it or does not.
                record["todo"] = [why for why in record["todo"] if why != "stopped"]
                if not record["todo"]:
                    # The doctor works beside the request: nothing of it is left for this run to hold.
                    del record["pass"]
            self.save(record, bump=False)
        inbox["requests"] = handed
        (to / "inbox.json").write_text(json.dumps(inbox, indent=1))
        return {"requests": [request["issue"] for request in handed]}

    # The agent's answer.

    def spec(self, given, record, main_sha):
        """The campaign's spec as the batch gets it: only known fields, each within the request's ranges."""
        if not isinstance(given, dict) or given.keys() - SPEC_FIELDS:
            raise ValueError(f"a spec holds only {sorted(SPEC_FIELDS)}")
        target = given.get("target")
        if not isinstance(target, dict) or target.keys() - {"schema", "points"}:
            raise ValueError("a spec's target is {schema, points}")
        schema, points = target.get("schema"), target.get("points")
        if not isinstance(schema, str) or not SCHEMA_PATH.fullmatch(schema):
            raise ValueError(f"not a schema path: {schema!r}")
        if points is not None and not (
            isinstance(points, list) and points and all(isinstance(p, dict) for p in points)
        ):
            raise ValueError("target.points is null or a list of workload axes")
        try:
            gh("api", f"repos/{self.repository}/contents/{schema}?ref={main_sha}", "--jq", ".sha")
        except subprocess.CalledProcessError:
            raise ValueError(f"{schema} is not on main at {main_sha[:12]}") from None
        mode = given.get("mode")
        if mode not in ("new", "reoptimize"):
            raise ValueError("a spec's mode is new or reoptimize")
        backend = given.get("backend", schema.split("/")[-3])
        if backend not in self.ranges["backends"]:
            raise ValueError(f"backend {backend!r} is not one of {self.ranges['backends']}")
        model = given.get("model", self.ranges["models"][0])
        if model not in self.ranges["models"]:
            raise ValueError(f"model {model!r} is not one of {self.ranges['models']}")
        default = record["limits"].get("loop_hours", self.ranges["loop_hours"]["default"])
        hours = given.get("loop_hours", default)
        if (
            isinstance(hours, bool)
            or not isinstance(hours, int | float)
            or not 0 < hours <= self.ranges["loop_hours"]["max"]
        ):
            raise ValueError(f"loop_hours is above 0 and at most {self.ranges['loop_hours']['max']}")
        goal = given.get("goal", {"kind": "entry_bar"})
        if not isinstance(goal, dict) or goal.get("kind") not in GOALS or goal.keys() - {"kind", "value"}:
            raise ValueError(f"a goal's kind is one of {sorted(GOALS)}")
        value = goal.get("value")
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int | float) or value <= 0
        ):
            raise ValueError("a goal's value is a positive number")
        if goal["kind"] == "speedup" and value is None:
            raise ValueError("a speedup goal has a value")
        brief = given.get("brief", "")
        if not isinstance(brief, str) or len(brief) > 2000:
            raise ValueError("a brief is at most 2000 characters of text")
        used = [
            attempt
            for attempt in self.attempts()
            if attempt["schema"] == schema and attempt["points"] == points and attempt["outcome"] in COUNTED
            and attempt["issue"] == record["issue"]
        ]  # fmt: skip
        if len(used) >= self.limits["attempts_per_target"]:
            raise ValueError(f"{schema} has used its {self.limits['attempts_per_target']} attempts")
        return {
            "target": {"schema": schema, "points": points},
            "mode": mode,
            "backend": backend,
            "loop_hours": hours,
            "model": model,
            "goal": goal,
            "brief": brief,
        }

    def ask(self, record, asked, main_sha):
        """Takes the specs as the request's next batch, for this run's batch job to create; raises ValueError with why not."""
        if asked.keys() - {"campaigns"}:
            raise ValueError("a batch holds only its campaigns' specs: its machine is the script's")
        why = self.held(record)
        if why:
            raise ValueError(why)
        campaigns = asked.get("campaigns")
        if not isinstance(campaigns, list) or not 0 < len(campaigns) <= self.limits["campaigns_per_batch"]:
            raise ValueError(f"a batch holds 1 to {self.limits['campaigns_per_batch']} campaigns")
        opened = sum(
            campaign.get("pr_state") == "OPEN"
            for other in self.records()
            for batch in other["batches"]
            for campaign in batch["campaigns"]
        )
        if opened + len(campaigns) > self.limits["max_open_prs"]:
            raise ValueError(
                f"{opened} shepherd pull requests are open; the limit is {self.limits['max_open_prs']}"
            )
        specs = [self.spec(given, record, main_sha) for given in campaigns]
        if len({json.dumps(spec["target"], sort_keys=True) for spec in specs}) != len(specs):
            raise ValueError("a batch runs a target once")
        name = f"{record['issue']}-b{len(record['batches']) + 1}"
        # The worker's own limit: its longest loop and what a batch takes beside it.
        minutes = max(spec["loop_hours"] for spec in specs) * 60 + self.workload["overhead_minutes"]
        record["asked"] = {
            "run": self.run,
            "at": stamp(),
            "batch": name,
            "main_sha": main_sha,
            "timeout_minutes": int(min(minutes, self.limits["batch_hours"] * 60)),
            # As the pod names them (scripts/campaign-runner/campaign_io.py): a campaign's place in the batch.
            "campaigns": [
                {"id": f"{name}-c{card}", "spec": {"id": f"{name}-c{card}", "card": card, **spec}}
                for card, spec in enumerate(specs)
            ],
        }

    def answer(self, record, given, main_sha):
        """Records what the agent answered for the request; returns what was refused."""
        if given.get("rev") != record["rev"]:
            raise ValueError(
                f"the answer is to rev {given.get('rev')}; the request is at rev {record['rev']}"
            )
        refused = []
        record["message"] = clipped(given.get("message"), 4000)
        plan = given.get("plan")
        if plan is not None:
            items = plan.get("items") if isinstance(plan, dict) else None
            if (
                not isinstance(items, list)
                or len(items) > 200
                or not all(isinstance(item, dict) for item in items)
            ):
                raise ValueError("a plan is an object whose items is a list of at most 200 objects")
            record["plan"] = plan
        limits = given.get("limits") or {}
        for name in ("max_batches", "loop_hours"):
            value = limits.get(name)
            if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
                record["limits"][name] = min(value, self.ranges[name]["max"])
        campaigns = {c["id"]: c for batch in record["batches"] for c in batch["campaigns"]}
        for outcome in given.get("outcomes") or []:
            campaign = campaigns.get(outcome.get("campaign"))
            verdict = outcome.get("outcome")
            if campaign is None or campaign.get("outcome") or campaign.get("stage") not in RAN:
                refused.append(f"outcome for {outcome.get('campaign')}: not a campaign awaiting one")
            elif verdict == "no-gain":
                campaign.update(outcome="no-gain", summary=clipped(outcome.get("summary"), 300))
            elif verdict in DELIVERED and campaign["stage"] == "validated":
                # It is delivered once its pull request is seen (observe).
                campaign.update(
                    proposed=verdict, proposed_at=stamp(), summary=clipped(outcome.get("summary"), 300)
                )
            else:
                refused.append(
                    f"outcome for {campaign['id']}: {verdict!r} does not fit stage {campaign['stage']}"
                )
        for batch in record["batches"]:
            if not batch.get("ended_at") or batch.get("harvested_at"):
                continue
            # The agent had the batch's files this pass: what it did not judge now is not judged later.
            batch["harvested_at"] = stamp()
            for campaign in batch["campaigns"]:
                if (
                    campaign.get("stage") in RAN
                    and not campaign.get("outcome")
                    and not campaign.get("proposed")
                ):
                    campaign.update(outcome="infra-failed", summary="harvested and left without a verdict")
        status = given.get("status")
        if status in ("idle", "needs-owner", "queued"):
            record["status"] = status
        elif status == "done" or record.get("stopped_at"):
            if self.live(record):
                refused.append("done: a batch is still running")
            else:
                record.update(status="done", closed_at=stamp())
        elif status is not None:
            refused.append(f"status {status!r} is not the agent's to set")
        # Two batches in a row that delivered nothing: more of the same is not worth a node unasked.
        recent = [batch for batch in record["batches"][record["batches_base"] :] if batch.get("ended_at")][
            -2:
        ]
        if len(recent) == 2 and not self.live(record) and record["status"] == "queued":
            if not any(
                c.get("outcome") in DELIVERED or c.get("proposed") for b in recent for c in b["campaigns"]
            ):
                self.ask_owner(
                    record,
                    "The last two batches delivered nothing. Label the issue `shepherd` again to go on.",
                )
        asked = given.get("batch")
        if asked is not None:
            try:
                if record.get("alert") and record["status"] == "needs-owner":
                    raise ValueError(record["alert"])
                self.ask(record, asked, main_sha)
            except ValueError as error:
                refused.append(f"batch: {error}")
        record["refused"] = refused
        # What a gate found after the agent was handed the request is still to do.
        seen = (record.pop("pass", None) or {}).get("todo")
        record["todo"] = [] if seen is None else [why for why in record["todo"] if why not in seen]
        record["unanswered"] = 0
        self.refresh(record)
        if record["status"] == "queued" and not record["todo"]:
            # Nothing of it runs and it waits for nobody: no event would come for the request again.
            taken = next((entry for entry in refused if entry.startswith("batch: ")), None)
            self.ask_owner(
                record,
                (
                    f"The next batch was not taken ({taken[7:]})."
                    if taken
                    else "The agent's answer left nothing running."
                )
                + " Label the issue `shepherd` again to go on.",
            )
        self.save(record)
        return refused

    def record(self, answers):
        """Records every `answer_request` of gh-aw's agent output; one that fails leaves the others to count."""
        made = json.loads((self.state / "passes" / f"{self.run}.json").read_text())
        answered = []
        for item in json.loads(Path(answers).read_text()).get("items") or []:
            if not isinstance(item, dict) or item.get("type") != ANSWER:
                continue
            record = None
            try:
                issue = int(item["issue"])
                if issue not in made["issues"]:
                    raise ValueError("not a request of this pass")
                record = self.load(issue)
                if record is None or record.get("closed_at"):
                    raise ValueError("no open request")
                held = record.get("pass") or {}
                if held.get("run") != self.run:
                    raise ValueError("another run has the request, or this run's agent was not handed it")
                if held["by"] == "foreman" and record.get("playbook"):
                    # What its batches returned is that workflow's agent's to judge.
                    raise ValueError(f"the request is {record['playbook']}'s to answer, not the foreman's")
                # The tool's inputs are strings: the numbers and what is structured are read back here.
                given = {"issue": issue, "rev": int(item["rev"])}
                given.update({name: item[name] for name in ("message", "status") if item.get(name)})
                for name in STRUCTURED:
                    if item.get(name):
                        try:
                            given[name] = json.loads(item[name])
                        except ValueError as error:
                            raise ValueError(f"`{name}` is not JSON as it arrived ({error})") from None
                        kind = SHAPES[name]
                        if not isinstance(given[name], kind) or (
                            kind is list and not all(isinstance(entry, dict) for entry in given[name])
                        ):
                            what = "a JSON list of objects" if kind is list else "a JSON object"
                            raise ValueError(f"`{name}` is {what}")
                answered.append({"issue": issue, "refused": self.answer(record, given, made["main_sha"])})
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                why = f"{type(error).__name__}: {error}"
                answered.append({"issue": item.get("issue"), "error": why})
                # Nothing of the answer counts: the record is read again, as it was before the answer.
                record = record and self.load(record["issue"])
                if record and not record.get("closed_at") and record["todo"]:
                    # The request stays due: its owner and the next pass read why. One already answered
                    # this pass is left alone.
                    said = clipped(f"an answer was not read: {why}", 600)
                    record["refused"] = [*(record.get("refused") or []), said][-5:]
                    self.save(record, bump=False)
        return answered

    # What the owner sees.

    def report(self, record):
        frozen, status = record["frozen"], record["status"]
        lines = [
            f"**shepherd: {status}.** Frozen from this issue as `{frozen['by']}` labeled it at {frozen['at']} "
            f"(text `{frozen['sha256'][:12]}`). Later edits and comments have no effect until a member labels "
            "the issue `shepherd` again; closing the issue stops the request.",
        ]
        if record.get("alert") and status == "needs-owner":
            lines += [
                "",
                f"> [!WARNING]\n> {record['alert'].splitlines()[0]}",
                "",
                *record["alert"].splitlines()[1:],
            ]
        if record["message"]:
            lines += ["", record["message"].replace("@", "@\u200b")]
        if record.get("refused"):
            lines += ["", "Refused by the limits: " + "; ".join(record["refused"]) + "."]
        rows, seen = [], set()
        for batch in record["batches"]:
            for campaign in batch["campaigns"]:
                target = campaign["spec"]["target"]
                points = target.get("points")
                name = target["schema"].split("/")[-2] + (f" ({len(points)} Points)" if points else "")
                seen.add(target["schema"].split("/")[-2])
                if campaign.get("outcome"):
                    state = campaign["outcome"]
                elif campaign.get("proposed"):
                    state = "pull request requested"
                elif campaign.get("stage"):
                    state = f"returned ({campaign['stage']})"
                else:
                    state = "running" if batch.get("started_at") else "waiting for a node"
                pull = ""
                if campaign.get("pr"):
                    draft = ", draft" if campaign.get("pr_draft") else ""
                    pull = f"#{campaign['pr']} ({str(campaign.get('pr_state', '')).lower()}{draft}, CI {campaign.get('pr_checks', '?')})"
                summary = clipped(campaign.get("summary"), 300).replace("|", "\\|").replace("\n", " ")
                rows.append(f"| `{name}` | {campaign['id']} | {state} | {pull} | {summary} |")
        for item in (record["plan"] or {}).get("items", []):
            target = clipped(str(item.get("target", "")), 200)
            # A target that has a campaign is its row already, however the plan words it.
            if target and not any(name in target for name in seen):
                note = clipped(str(item.get("note", "")), 300).replace("|", "\\|").replace("\n", " ")
                rows.append(
                    f"| `{target.split('/')[-2] if '/' in target else target}` | | {clipped(str(item.get('state', '')), 40)} | | {note} |"
                )
        if rows:
            lines += ["", "| Target | Campaign | State | PR | Result |", "|---|---|---|---|---|", *rows]
        minutes = 0
        for batch in record["batches"]:
            if not batch.get("started_at") and not batch.get("ended_at") and batch.get("phase"):
                lines += ["", f"`{batch['name']}` waits for a node. SaFE says: {batch['phase']}"]
            if batch.get("started_at"):
                end = datetime.fromisoformat(batch["ended_at"]) if batch.get("ended_at") else now()
                minutes += (end - datetime.fromisoformat(batch["started_at"])).total_seconds() / 60
        if record.get("asked"):
            lines += ["", f"Batch `{record['asked']['batch']}` is about to be created."]
        if record["batches"]:
            lines += [
                "",
                f"Batches: {len(record['batches'])} submitted, {self.batches_left(record)} left; node time used: {minutes / 60:.1f} h.",
            ]
        text = frozen["text"].replace("@", "@\u200b").replace("~~~~", "~~~")
        lines += [
            "",
            "<details><summary>The request as frozen</summary>",
            "",
            "~~~~text",
            text,
            "~~~~",
            "",
            "</details>",
        ]
        return "\n".join(lines)

    def progress(self):
        """As the run ends: its passes are over, and so is what it left undone. Then what the owner sees."""
        for record in self.records():
            held, asked = record.get("pass") or {}, record.get("asked") or {}
            if held.get("run") == self.run:
                # This run's agent is done with the request, answered or not. A foreman's run leaves it to the
                # workflow it started: one started twice meanwhile is handed the request once.
                del record["pass"]
                self.save(record, bump=False)
            if asked.get("run") == self.run:
                # The batch job comes before the run's last job: it never took the specs.
                self.unasked(record)
                self.refresh(record)
                self.save(record)
        return self.publish()

    def publish(self):
        """Rewrites each request's one comment and status label, where they changed. Never fails its caller."""
        try:
            return self.published()
        except subprocess.CalledProcessError as error:
            # A batch's job outlives its token; the run's last job writes again.
            print(f"the progress comment was not written: {(error.stderr or '')[:300]}", file=sys.stderr)
            return {}

    def published(self):
        published = {}
        for record in self.records():
            body = self.report(record)
            digest = hashlib.sha256((body + record["status"]).encode()).hexdigest()
            if record.get("published") == digest:
                continue
            issue = record["issue"]
            if record.get("comment"):
                gh(
                    "api",
                    "-X",
                    "PATCH",
                    f"repos/{self.repository}/issues/comments/{record['comment']}",
                    "-f",
                    f"body={body}",
                )
            else:
                created = gh(
                    "api",
                    f"repos/{self.repository}/issues/{issue}/comments",
                    "-f",
                    f"body={body}",
                    "--jq",
                    ".id",
                )
                record["comment"] = int(created)
                self.save(record, bump=False)
            label, others = (
                f"shepherd:{record['status']}",
                [f"shepherd:{s}" for s in STATUSES if s != record["status"]],
            )
            edit = (
                "issue",
                "edit",
                str(issue),
                "--repo",
                self.repository,
                "--add-label",
                label,
                "--remove-label",
                ",".join(others),
            )
            try:
                gh(*edit)
            except subprocess.CalledProcessError:
                # The repository lacks the labels: made once.
                for status in STATUSES:
                    gh(
                        "label",
                        "create",
                        f"shepherd:{status}",
                        "--repo",
                        self.repository,
                        "--force",
                        "--color",
                        "5319e7",
                    )
                gh(*edit)
            record["published"] = digest
            self.save(record, bump=False)
            published[issue] = record["status"]
        return published


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("enter", "observe", "handover", "record", "batch", "release", "progress"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "enter":
            command.add_argument("--event", help="the event's payload ($GITHUB_EVENT_PATH)")
            command.add_argument("--event-name", required=True)
            command.add_argument("--actor", required=True, help="who started the run")
            command.add_argument("--members", required=True, help="the members' logins, a JSON list")
        if name in ("enter", "observe"):
            command.add_argument("--main-sha", required=True, help="the base branch's commit of this pass")
            command.add_argument(
                "--issue", help="enter: the issue a dispatch takes; observe: a playbook's request"
            )
        if name in ("batch", "release"):
            command.add_argument("--issue", required=True, help="the request of this run")
        if name == "handover":
            command.add_argument("--to", required=True, help="the folder the agent reads its inbox from")
            command.add_argument("--playbook", help="the workflow whose agent takes the request")
        if name == "record":
            command.add_argument(
                "--answers", required=True, help="gh-aw's agent output ($GH_AW_AGENT_OUTPUT)"
            )
    args = parser.parse_args(argv)
    try:
        import yaml

        # The manual's front matter: the YAML between its first two `---` lines.
        manual = Path(args.config).read_text(encoding="utf-8")
        if not manual.startswith("---\n") or "\n---\n" not in manual:
            raise ValueError(f"{args.config} has no front matter")
        shepherd = Shepherd(yaml.safe_load(manual.split("\n---\n")[0]))
        if args.command in ("enter", "observe") and not re.fullmatch(r"[0-9a-f]{40}", args.main_sha):
            raise ValueError("the base branch's commit is not a SHA")
        if getattr(args, "issue", None) and not re.fullmatch(r"[0-9]+", args.issue):
            raise ValueError("--issue is an issue's number")
        if args.command == "enter":
            try:
                members = json.loads(args.members)
            except ValueError:
                members = None
            # Unset, empty or anything else is nobody allowed.
            if (
                not isinstance(members, list)
                or not members
                or not all(isinstance(m, str) and m for m in members)
            ):
                raise ValueError("the variable SHEPHERD_ALLOWED_USERS is not a JSON list of logins")
            event = json.loads(Path(args.event).read_text()) if args.event else {}
        if args.command in ("batch", "release"):
            # They hold the records only while they write them: a batch's job waits for hours.
            result = getattr(shepherd, args.command)(args.issue)
        else:
            with shepherd.locked():
                if args.command == "enter":
                    result = shepherd.enter(
                        args.event_name, event, args.actor, members, args.issue, args.main_sha
                    )
                elif args.command == "observe":
                    result = shepherd.observe(args.main_sha, args.issue)
                elif args.command == "handover":
                    result = shepherd.handover(args.to, args.playbook)
                elif args.command == "record":
                    result = shepherd.record(args.answers)
                else:
                    result = shepherd.progress()
        print(json.dumps(result))
    except Exception as exc:  # Whatever fails, the caller reads one line.
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
