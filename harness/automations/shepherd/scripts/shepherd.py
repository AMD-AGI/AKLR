"""The shepherd's deterministic side: requests, batches, limits, the progress comment and the status label.

A request is an issue a member labeled `shepherd`, frozen as the event carried it. Its record is
`<execution.state_dir>/requests/<issue>.json`; only this script writes it. Two workflows' agents read it, each
as an inbox the workflow hands over: the foreman's (workflows/foreman.md), which starts the workflow a request
needs and does itself a request no workflow does, and a playbook's (workflows/optimize-and-deliver-kernels.md).
Both answer through the `answer_request` safe output (INTERFACE.md has the formats). A request holds one node
of a spur cluster, a spur job, and its batches run on it one after another; the cluster is this script's
alone, in the job of the node's workflow (.github/workflows/shepherd-node.yml): it queues the batches the agent
asked for, has the node submitted, waits, keeps what a batch returned and gives the node up. Every command
takes `--config <RESOURCES.md>`, whose front matter is the configuration.

`shepherd.py enter --event-name <name> --actor <login> --members <JSON list of logins> [--event <payload>]
[--issue <n>] --main-sha <sha>` is the foreman's gate. A member's `shepherd` label freezes the issue's text:
the same text again resumes a request that waits for its doctor or owner or is idle, a changed text replaces
the request. Closing the issue stops its request. A member's dispatch with `--issue` takes that issue as if
labeled now. Whoever is not a member changes nothing (`refused`). Any other event is nobody's.
Then it observes, as below.
`shepherd.py observe --main-sha <sha> [--issue <n>]` looks at every open request: the pull requests by the
marker `shepherd-campaign: <id>` in their body, batches nothing watches any more. It writes the run's inbox
and prints `{"due": <whether the agent has anything to do>}`. With `--issue`, a playbook's gate: only that
request.
`shepherd.py handover --to <dir> [--playbook <name>]` runs as the agent's job starts: it writes there the
requests of this run's inbox as they are now, less the ones another run's agent has, with what their batches
returned, and marks each as that run's pass. It prints `{"requests": [<issue>, ...]}`; an empty list means
the agent has nothing to do.
`shepherd.py record --answers <gh-aw's agent output>` checks each `answer_request` item against its request
and the limits and records it: its verdicts on what a batch returned, the specs of the next batches. An answer
counts only for a request that run's agent was handed, and the foreman's only for one no playbook has.
`shepherd.py node --issue <n>` is the node's job: it queues the batches the request's agent asked for at
spur's gate and has the request's node submitted, then looks at them until one is over (its files go to
`<execution.work_dir>/batches/<batch>/`), a pull request of the request's closed or failed its CI, the
request needs its doctor or owner, or the run's own time is up. A node whose time limit ended it is asked
for again, and the batch it left goes on from what it wrote; a node lost any other way stops the request for
the doctor. A request with nothing queued that is idle, stopped or done gives its node up.
`shepherd.py after --issue <n> --node [--failed]` runs after it whatever happened, and prints what the run starts
next: `{"node": <the node's job again>, "doctor": <the doctor, for this request>, "foreman": <the foreman>}`.
A playbook's run ends with it too, without `--node`: it starts the node's job when none looks at the request.
`shepherd.py verdict --issue <n> --verdict retry|needs-owner|default [--message <text>]` is the doctor's word
on a request at `needs-doctor`: `retry` lets it go on, `needs-owner` hands it to its owner, and `default`
(the doctor's run ended) hands over one the doctor left as it was.
`shepherd.py logs [--issue <n>] [--run <id>] --to <folder>` writes the end of each failed job's log, of that run
and of the run the request's stop names, for the doctor: its own GitHub tools are not given a job's log.
`shepherd.py progress` rewrites each request's one comment and sets its `shepherd:<status>` label, and ends
this run's passes.

Environment: `GITHUB_REPOSITORY`, `GITHUB_RUN_ID` (a pass is its run's), `GITHUB_SHA` (observe, node),
`GITHUB_RUN_ATTEMPT` (node); `SHEPHERD_SPUR_HOST`, `SHEPHERD_SPUR_SSH_KEY`, `SHEPHERD_SPUR_KNOWN_HOSTS` (node);
`gh` needs a token that may write issues and pull requests.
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
# What a batch's container runs, and the files that ride along with it.
WORKER = HERE / "campaign-runner"
sys.path[:0] = [str(HERE), str(WORKER)]  # -I imports no sibling module otherwise
import campaign_io  # noqa: E402
from spur import Spur, Unreached  # noqa: E402

# The workflow whose agent asks for batches: its `allowed-files` are the paths a campaign may change.
WORKFLOW = ROOT / "workflows/optimize-and-deliver-kernels.md"
# The safe output the agent answers with, and its inputs that carry JSON.
ANSWER, STRUCTURED = "answer_request", ("plan", "limits", "outcomes", "batch")
# How long a pass, its inbox and what a batch returned are kept: far longer than a run lasts.
KEPT = timedelta(days=3)
# What each structured input of an answer is, once read back from its string.
SHAPES = {"plan": dict, "limits": dict, "outcomes": list, "batch": (dict, list)}
SCHEMA_PATH = re.compile(r"aklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json")
MARKER = re.compile(r"shepherd-campaign:\s*(\d+-b\d+-c\d+)")
STATUSES = ("queued", "running", "needs-doctor", "needs-owner", "idle", "done")
# A request a script stopped: for the doctor first (diagnose-stops.md), then for its owner.
STOPPED = ("needs-doctor", "needs-owner")
# The records' format. One of another format is not read: its request starts anew when a member labels its issue.
VERSION = 3
# The stages a campaign's result may name (scripts/campaign-runner/campaign_io.py), before `RAN`.
STAGES = ("started", "prepare", "no-time", "loop", "finalize", "validated")
# A campaign's stages that mean its loop ran (scripts/campaign-runner/campaign_io.py).
RAN = ("loop", "finalize", "validated")
# Outcomes that use up one of a target's attempts.
COUNTED = ("delivered", "delivered-below-goal", "no-gain", "rejected")
DELIVERED = ("delivered", "delivered-below-goal")
SPEC_FIELDS = {"target", "mode", "backend", "loop_hours", "max_rounds", "model", "goal", "brief"}
GOALS = {"entry_bar": False, "speedup": True, "roofline": True}
# Passes a playbook's agent may leave a request unanswered before its owner is asked.
UNANSWERED = 3
# How long a run holds a request, when it never ends its pass: longer than its agent, detection and answer take.
PASS = timedelta(minutes=120)
# What the container prints last (scripts/campaign-runner/entrypoint.sh).
DONE, ERROR = re.compile(r"SHEPHERD_DONE (\d+) (\d+) ([0-9a-f]{64})"), re.compile(r"SHEPHERD_ERROR (.*)")
# The phases of a batch whose container is over (scripts/spur_gate.py).
OVER = ("Failed", "Stopped", "Succeeded")
# How a node ends that the request's next node follows without a word: its time limit, its leaving idle as a
# batch was queued, or no node yet. Any other end is a fault, and the doctor's to look at first.
EXPECTED = ("TIMEOUT", "COMPLETED", "no node")
# A request's live batches nobody looked at for this long have lost the job that waits for them.
UNWATCHED = timedelta(minutes=90)
# How long the node's job goes on looking while ssh does not reach the login node, before it fails.
UNREACHED = timedelta(minutes=15)
# How much of a failed job's log the doctor is handed: its end, where the first error of the failed step is.
LOG_LINES = 400
# A job of the node's that looked this short a while ago is taken to still look.
LOOKING = timedelta(minutes=5)
# What the container runs: the batch's worker from this repository at the workflow's commit.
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
        self.job = config["job"]
        self.queue_minutes = int(self.job["queue_minutes"])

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
        """A stop that is the owner's to lift: nothing more runs until a member labels the issue again."""
        record.update(status="needs-owner", alert=alert)

    def ask_doctor(self, record, alert):
        """A stop nobody asked for. The doctor looks first (diagnose-stops.md) and says whether the request
        goes on (`verdict`); what it cannot lift, and a request it already lifted `doctor_retries` times
        since its owner last labeled the issue, is the owner's."""
        if record.get("doctored", 0) >= self.limits["doctor_retries"]:
            return self.ask_owner(
                record, alert + f" The doctor already retried this request {record['doctored']} times."
            )
        record.update(status="needs-doctor", alert=alert)
        # Once: the job that sees it starts the doctor (`after`), or the foreman does.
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
            "doctored": 0,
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
        elif record["status"] in (*STOPPED, "idle"):
            # The owner's answer to a question, and to "nothing is left", is to label the issue again.
            record.update(
                status="queued", alert=None, unanswered=0, doctored=0, batches_base=len(record["batches"])
            )
            record["todo"] = sorted({*record["todo"], "resumed"} - {"stopped"})
            self.lift(record)
        else:
            return {"issue": number, "frozen": False, "why": "the request is already frozen from this text"}
        self.save(record)
        return {"issue": number, "frozen": True, "why": record["todo"]}

    def lift(self, record):
        """The request goes on after a stop: a node it lost is asked for again, and its batches are watched from now."""
        node = record.get("node")
        if node and node.get("lost"):
            node.update(lost=None, retry=True)
        record["watched_at"] = stamp()
        self.refresh(record)

    def stop(self, event):
        record = self.load(event["issue"]["number"])
        if record is None or record.get("stopped_at") or record.get("closed_at"):
            return {"stopped": False}
        # The job that waits for its batches reads this and ends them; the agent closes the request after.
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
        elif name in ("workflow_dispatch", "push", "pull_request"):
            # With no issue it is nobody's, as the one a playbook's run sends when it ends: only what members
            # froze is looked at.
            change, who = None, ()
            if issue:
                # As an issues event of now: dispatching it approves its text as it stands.
                fetched = json.loads(gh("api", f"repos/{self.repository}/issues/{int(issue)}"))
                if "pull_request" in fetched:
                    raise ValueError(f"#{issue} is not an issue")
                event, change = {"issue": fetched, "sender": {"login": actor}}, self.freeze
                who = (("started this run", actor), ("wrote the issue", fetched["user"]["login"]))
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

    def queued(self, record):
        """The request's batches that hold or are about to hold a place in its node's queue."""
        return len(self.live(record)) + len((record.get("asked") or {}).get("batches") or [])

    def running(self, but=None):
        """Requests that hold or are about to hold a node, but the request `but`."""
        return sum(bool(self.queued(record)) for record in self.records() if record["issue"] != but)

    def batches_left(self, record):
        asked = record["limits"].get("max_batches", self.ranges["max_batches"]["default"])
        # A batch that ended before any loop started spent nothing of the request: it is not one of its batches.
        used = [
            batch
            for batch in record["batches"][record["batches_base"] :]
            if not batch.get("ended_at") or any(c.get("stage") in RAN for c in batch["campaigns"])
        ]
        return max(0, int(asked) - len(used) - len((record.get("asked") or {}).get("batches") or []))

    def held(self, record):
        """Why the request gets no batch now, if so."""
        if self.config["mode"] != "run":
            return f"the mode is {self.config['mode']}: no batch is created"
        if record.get("stopped_at"):
            return "the request is stopped"
        if record["status"] in (*STOPPED, "done"):
            return f"the request is {record['status']}"
        # Its node runs one batch at a time: one more waits behind it, so the node goes on while the last is judged.
        if self.queued(record) >= self.limits["queued_batches"]:
            return f"the request has {self.queued(record)} batches queued already"
        if self.batches_left(record) < 1:
            return "the request has used its batches"
        if not self.queued(record) and self.running(record["issue"]) >= self.limits["max_nodes"]:
            return f"{self.limits['max_nodes']} requests hold a node already"
        if not self.job.get("model_secret"):
            return "job.model_secret is empty: a batch has no model access"
        return None

    def can_queue(self, record):
        """How many batches the request may ask for now."""
        if self.held(record):
            return 0
        return min(self.batches_left(record), self.limits["queued_batches"] - self.queued(record))

    def ended(self, record, batch, why, returned, quiet=False):
        """The batch is over: what its campaigns came to, from the files it returned (or none). `quiet`: it
        was taken from the queue before it ran, and says nothing of the environment."""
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
        if record.get("stopped_at") or quiet:
            return
        if not any(campaign.get("stage") in RAN for campaign in batch["campaigns"]):
            # Nothing reached its loop: the environment, not the targets. Another batch would fail alike.
            where = " in its bootstrap" if batch["stage"] == "bootstrap" else ""
            self.ask_doctor(
                record,
                f"Batch `{batch['name']}` started no optimization loop ({batch['ended']}{where}). Nothing "
                "more is created until the doctor or a member lets the request go on.",
            )
        else:
            # The next run's agent judges what returned, and asks for the next batch or closes.
            self.due(record, "harvest")

    @staticmethod
    def key(record):
        """The request's name at spur's gate."""
        return f"shp-r{int(record['issue'])}"

    def payload(self, record, batch):
        """The batch, as spur's gate takes it (RESOURCES.md says where each value is from)."""
        job, runtime = self.job, self.config["runtime"]
        # The image AKLR's GPU CI tests the batch's main commit in, pinned by digest.
        stack = gh(
            "api", "-H", "Accept: application/vnd.github.raw",
            f"repos/{self.repository}/contents/stack.json?ref={batch['main_sha']}",
        )  # fmt: skip
        image = json.loads(stack).get(job["image_key"])
        if not isinstance(image, str) or "@sha256:" not in image:
            raise ValueError(f"stack.json's {job['image_key']} is not an image pinned by digest")
        specs = [
            {name: value for name, value in campaign["spec"].items() if name not in ("id", "card")}
            for campaign in batch["campaigns"]
        ]
        return {
            "name": batch["name"],
            "request": self.key(record),
            "image": image,
            "entry": ENTRY.format(repository=self.repository, commit=os.environ["GITHUB_SHA"]),
            # The model's access is the cluster's to mount: the batch carries no key.
            "model_secret": job["model_secret"],
            "env": {
                "MAIN_SHA": batch["main_sha"],
                "REPOSITORY": self.repository,
                "SHEPHERD_BATCH": batch["batch"],
                "SHEPHERD_SPECS": base64.b64encode(json.dumps(specs).encode()).decode(),
                "SHEPHERD_MODEL_SECRET": job["model_secret"],
                "SHEPHERD_IMAGE": image,
                # The container limits its worker, and returns its output after.
                "TIMEOUT_MINUTES": str(batch["timeout_minutes"]),
                "HYPERLOOM_SHA": str(runtime["hyperloom_sha"]),
                "CLAUDE_VERSION": str(runtime["claude_version"]),
                "EFFORT": str(runtime["effort"]),
            },
        }

    def node_payload(self):
        """The request's node, as spur's gate takes it."""
        job = self.job
        return {
            "account": job["account"],
            "qos": job["qos"],
            "partition": job["partition"],
            "resources": dict(job["resources"]),
            # spur's own limit of the job: a batch it ends is run again by the request's next node.
            "minutes": int(job["node_minutes"]),
            # Past this wait nobody counts on the job: spur cancels one still pending then.
            "pending_minutes": self.queue_minutes + 15,
            "idle_minutes": int(job["idle_minutes"]),
        }

    def spur(self):
        return Spur()

    def node(self, issue):
        """The job that holds the request's node: it queues what the agent asked for, looks at the batches until
        one is over or the request needs someone, and says what comes next (`after` reads it from the record)."""
        spur, until = self.spur(), now() + timedelta(minutes=int(self.job["watch_minutes"]))
        before = {
            batch["name"]
            for batch in (self.load(issue) or {"batches": []})["batches"]
            if batch.get("ended_at")
        }

        def result(over):
            record = self.load(issue) or {"batches": []}
            return {
                "over": over,
                # The batches that ended in this run.
                "batches": [
                    {"batch": batch["batch"], "ended": batch["ended"], "stage": batch.get("stage")}
                    for batch in record["batches"]
                    if batch.get("ended_at") and batch["name"] not in before
                ],
            }

        unreached = None
        while True:
            # A look holds the records for its few calls to spur, never for the wait between two.
            with self.locked():
                record = self.load(issue)
                if record is None:
                    return result("no request")
                try:
                    over = self.look(record, spur)
                except Unreached as error:
                    # The batches run on without the login node: nothing of this look is kept, and the next
                    # one finds them. One gone for long fails the job, whose run starts the doctor.
                    unreached = unreached or now()
                    if now() > unreached + UNREACHED:
                        raise
                    print(f"the login node was not reached: {error}", file=sys.stderr)
                    over = None
                else:
                    unreached = None
                    record["watched_at"] = stamp()
                    self.refresh(record)
                    # An agent that has the request answers the `rev` it was handed: what ended meanwhile stays to do.
                    self.save(record, bump=bool(over) and not self.flying(record))
                    self.publish()
            if over:
                return result(over)
            if now() > until:
                # The run's own time: the next run goes on waiting.
                return result(None)
            pause(int(self.job["poll_seconds"]))

    def look(self, record, spur):
        """One look at the request's node and batches. Returns why the job's wait is over, if it is."""
        key, over = self.key(record), None
        asked = record.pop("asked", None)
        for wanted in (asked or {}).get("batches") or []:
            if record.get("stopped_at"):
                # Asked for before the request was stopped: never queued.
                continue
            attempt = os.environ["GITHUB_RUN_ATTEMPT"]
            if not re.fullmatch(r"[0-9]+", attempt):
                raise ValueError("GITHUB_RUN_ATTEMPT is not a number")
            digest = hashlib.sha256()
            for path in sorted(path for path in WORKER.iterdir() if path.is_file()):
                digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
            batch = {
                # The gate refuses a name it has, and a request whose record is gone counts its batches
                # from one again: the run and its attempt make the name a new one.
                "name": f"shp-{wanted['batch']}-{self.run}-{attempt}",
                "batch": wanted["batch"],
                "run": self.run,
                "worker_sha256": digest.hexdigest(),
                "main_sha": wanted["main_sha"],
                "submitted_at": stamp(),
                "timeout_minutes": wanted["timeout_minutes"],
                "campaigns": wanted["campaigns"],
            }
            record["batches"].append(batch)
            # Recorded before it exists: a job lost right after the create leaves no batch nobody knows of.
            self.save(record, bump=not self.flying(record))
            try:
                spur.create(self.payload(record, batch))
            except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as error:
                self.ended(record, batch, f"its job was not submitted: {error}", None)
                over = "a batch was not submitted"
            self.save(record, bump=not self.flying(record))
        live = self.live(record)
        if record.get("stopped_at") or (
            record["status"] in STOPPED and not (record.get("node") or {}).get("lost")
        ):
            # A stopped request runs nothing more; one that waits for its doctor or owner starts nothing more.
            for batch in live:
                if record.get("stopped_at") or not batch.get("started_at"):
                    why = (
                        "the request was stopped"
                        if record.get("stopped_at")
                        else "not run: the request stopped"
                    )
                    try:
                        spur.delete(batch["name"])
                    except RuntimeError as error:
                        why = f"{why}; {error}"
                    self.ended(record, batch, why, None, quiet=True)
                    over = why
            live = self.live(record)
        node, lost, wanted = record.get("node"), None, False
        for batch in live:
            name = batch["name"]
            state = spur.state(name)
            phase = " ".join(filter(None, [state.get("phase"), state.get("message")])) if state else "absent"
            if state and state.get("phase") == "Running" and not batch.get("started_at"):
                batch["started_at"] = stamp()
            if state and state.get("phase") == "Running" and state.get("host") and node:
                node["host"] = state["host"]
            # Shown in the progress comment: why a batch still waits is spur's to say.
            batch["phase"] = clipped(phase, 200)
            if state is None:
                self.ended(record, batch, "spur has no such batch", None)
                over = "a batch is over"
                continue
            if state["phase"] == "Lost":
                lost = state.get("message") or "no node"
                continue
            if state["phase"] == "Pending":
                continue
            tail = spur.log(name, state, 50)
            done = [found for line in tail if (found := DONE.search(line))]
            error = [found for line in tail if (found := ERROR.search(line))]
            why, returned = None, None
            if done:
                why = "the worker ended"
                try:
                    returned = self.collect(spur, name, batch["batch"], int(done[-1].group(2)) + 4000)
                except (ValueError, OSError) as failure:
                    why = f"its output could not be read: {failure}"
            elif error:
                why = error[-1].group(1)
            elif state["phase"] in OVER:
                why = f"its container ended without its output: {phase}"
            if why:
                try:
                    spur.delete(name)
                except RuntimeError as failure:
                    why = f"{why}; {failure}"
                self.ended(record, batch, why, returned)
                over = "a batch is over"
        live = self.live(record)
        if lost and live and not (record.get("node") or {}).get("lost"):
            node = record.setdefault("node", {"jobs": 0, "since": stamp(), "host": None, "lost": None})
            used = now() - datetime.fromisoformat(node["since"])
            if lost in EXPECTED or node.pop("retry", None):
                if used > timedelta(hours=self.limits["node_hours"]):
                    for batch in live:
                        try:
                            spur.delete(batch["name"])
                        except RuntimeError:
                            pass
                        self.ended(record, batch, "the request's node time is used up", None, quiet=True)
                    self.ask_owner(
                        record,
                        f"The request held a node for {self.limits['node_hours']} hours (`limits.node_hours`), "
                        "and its batches were ended. Label the issue `shepherd` again to go on.",
                    )
                    over = "the request's node time is used up"
                else:
                    try:
                        taken = spur.node(key, self.node_payload())
                    except Unreached:
                        # Nothing was asked of spur: the next look asks.
                        raise
                    except (ValueError, RuntimeError, OSError) as error:
                        node["lost"] = clipped(f"spur did not take its node: {error}", 300)
                        self.ask_doctor(
                            record,
                            f"The request's node was not submitted ({node['lost']}). Its batches stay queued.",
                        )
                        over = "the node was not submitted"
                    else:
                        if taken.get("new"):
                            # The agent reads how many nodes the request has had: a batch that went on from another's files.
                            node.update(jobs=node["jobs"] + 1, at=stamp(), job=taken.get("job"), host=None)
                            for batch in live:
                                # Why the node waits is spur's to say, and the owner's to read.
                                state = spur.state(batch["name"]) or {}
                                batch["phase"] = clipped(
                                    " ".join(filter(None, [state.get("phase"), state.get("message")])), 200
                                )
                            self.save(record, bump=not self.flying(record))
            else:
                node["lost"] = lost
                self.ask_doctor(
                    record,
                    f"The request's node was lost (spur: {lost}) with {len(live)} of its batches unfinished. "
                    "They stay queued, and go on from what they wrote once the doctor or a member lets "
                    "the request go on.",
                )
                over = "the node was lost"
        if not live and not record.get("asked"):
            over = over or "nothing is queued"
            over_for_good = record.get("closed_at") or record.get("stopped_at")
            if record.get("node") and (over_for_good or record["status"] in (*STOPPED, "idle", "done")):
                # The request gives its node up; one that is closed or stopped also what its batches wrote there.
                try:
                    spur.drop(key) if over_for_good else spur.release(key)
                except (ValueError, RuntimeError, OSError) as error:
                    print(f"the node was not given up: {error}", file=sys.stderr)
                else:
                    if over_for_good:
                        del record["node"]
        elif not over and record["batches"]:
            # While the node runs: a pull request of the request's that closed, or whose CI failed, is the agent's to see.
            due = "pulls" in record["todo"]
            self.observe_pulls(record, self.pull_requests())
            if not due and "pulls" in record["todo"]:
                over = "a pull request changed"
        return over

    def after(self, issue, failed, node=True):
        """What a run starts as it ends, from the record: `{"node", "doctor", "foreman"}`. `node`: the run is the
        node's job's. A playbook's run starts that job only when none looks at the request: one that does
        queues what the agent asked for at its next look."""
        record = self.load(issue)
        if record is None:
            return {"node": False, "doctor": False, "foreman": False}
        if failed and record["status"] not in STOPPED and self.queued(record):
            # The job itself failed: starting it again would fail alike.
            self.ask_doctor(
                record,
                f"The job that waits for the request's batches failed (workflow run {self.run}). The batches "
                "stay queued on their node.",
            )
        doctor = record["status"] == "needs-doctor" and "stopped" in record["todo"]
        if doctor:
            # Started here, once: the foreman is not asked to.
            record["todo"] = [why for why in record["todo"] if why != "stopped"]
        self.save(record, bump=False)
        self.publish()
        lost = bool((record.get("node") or {}).get("lost"))
        seen = record.get("watched_at")
        looked = not node and seen and now() < datetime.fromisoformat(seen) + LOOKING
        left = not node and self.left(record)
        if left:
            record["watched_at"] = stamp()
            self.save(record, bump=False)
        return {
            # Batches that still run or wait, on a node the request has or is given next. Or what a request
            # that is over left on the cluster, for the node's job to drop.
            "node": left
            or bool(self.queued(record))
            and not (lost or failed or looked)
            and record["status"] not in STOPPED,
            "doctor": doctor,
            "foreman": bool(record["todo"]),
        }

    def left(self, record):
        """The request is over and its node or folder is still on the cluster, with no job looking at it."""
        seen = record.get("watched_at")
        return bool(
            (record.get("closed_at") or record.get("stopped_at"))
            and record.get("node")
            and not self.queued(record)
            and not (seen and now() < datetime.fromisoformat(seen) + LOOKING)
        )

    def leftovers(self):
        """The requests whose node's job the foreman's run starts once more, to give up what they left."""
        nodes = []
        for record in self.records():
            if self.left(record):
                record["watched_at"] = stamp()
                self.save(record, bump=False)
                nodes.append(record["issue"])
        return {"nodes": nodes}

    def logs(self, issue, run, to):
        """The end of the log of each job that failed, for the doctor: of the run it is started for, and of the
        run its request's stop names. gh-aw withholds a job's log from an agent whose GitHub tools read approved
        content only, so a step of the doctor's job writes them where the agent reads."""
        record = self.load(issue) if issue else None
        runs = {run} if run else set()
        runs.update(re.findall(r"workflow run ([0-9]+)", (record or {}).get("alert") or ""))
        folder, written = Path(to), []
        folder.mkdir(parents=True, exist_ok=True)
        for failed in sorted(runs):
            jobs = json.loads(gh("api", f"repos/{self.repository}/actions/runs/{failed}/jobs?per_page=100"))
            for job in jobs["jobs"]:
                if job.get("conclusion") != "failure":
                    continue
                path = f"repos/{self.repository}/actions/jobs/{job['id']}/logs"
                try:
                    log = gh("api", path)
                except subprocess.CalledProcessError as exc:
                    # A newer gh prints a log's colours only when told to; an older one does not know the flag.
                    if "--allow-escape-sequences" not in (exc.stderr or ""):
                        raise
                    log = gh("api", "--allow-escape-sequences", path)
                log = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log)
                name = f"{failed}-{re.sub(r'[^A-Za-z0-9]+', '-', job['name']).strip('-')}.log"
                (folder / name).write_text("\n".join(log.splitlines()[-LOG_LINES:]), encoding="utf-8")
                written.append(name)
        return {"logs": written}

    def verdict(self, issue, verdict, message):
        """The doctor's word on a request stopped for it: `retry` lets it go on, `needs-owner` hands it to its
        owner. `default`: the doctor's run ended; a request it left at needs-doctor is its owner's."""
        record = self.load(issue)
        if record is None or record["status"] != "needs-doctor" or record.get("closed_at"):
            return {"issue": int(issue), "verdict": None}
        said = clipped(message, 1000)
        if verdict == "retry":
            record["doctored"] = record.get("doctored", 0) + 1
            record.update(status="queued", alert=None, doctor=said)
            self.lift(record)
            if not self.live(record):
                # Nothing of it is queued: the playbook's agent asks again.
                self.due(record, "resumed")
        else:
            if verdict == "default":
                said = "The doctor's run ended without a verdict; see its run."
            record["status"] = "needs-owner"
            record["alert"] = f"{record.get('alert') or 'The request was stopped.'}\nThe doctor: {said}"
        record["todo"] = [why for why in record["todo"] if why != "stopped"]
        # An agent that reviews an earlier batch meanwhile answers the `rev` it was handed.
        self.save(record, bump=not self.flying(record))
        self.publish()
        return {
            "issue": int(issue),
            "verdict": verdict,
            "status": record["status"],
            "node": bool(self.live(record)) and record["status"] not in STOPPED,
            "foreman": bool(record["todo"]),
        }

    def collect(self, spur, name, batch, lines):
        """What the worker left in `$OUTPUT`, from the job's log to `<work_dir>/batches/<batch>/`."""
        target = self.work / "batches" / batch
        shutil.rmtree(target, ignore_errors=True)
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            log.write("\n".join(spur.log(name, spur.state(name) or {}, lines)))
            log.flush()
            campaign_io.unpack(log.name, target)
        return target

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
                            # The batch's files went with its job: the request cannot be made again.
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
                    if campaign.get("pr_state") == "OPEN":
                        # Merged or closed: its owner's verdict, which the agent plans by.
                        self.due(record, "pulls")
                    campaign["pr_state"] = pull["state"]
                    changed = True
                if (
                    pull["checks"] == "failing"
                    and campaign.get("pr_checks") != "failing"
                    and pull["state"] == "OPEN"
                ):
                    # What was delivered does not pass CI: the agent's to see while the request still runs.
                    self.due(record, "pulls")
                    changed = True
                campaign.update(pr_draft=pull["isDraft"], pr_checks=pull["checks"])
        return changed

    def observe(self, main_sha, issue=None):
        records = [record for record in self.records() if not record.get("closed_at")]
        # A request its agent closed in the answer that asked for a pull request: the pull request appears after.
        awaited = [
            record
            for record in self.records()
            if record.get("closed_at")
            and any(
                campaign.get("proposed") and not campaign.get("outcome")
                for batch in record["batches"]
                for campaign in batch["campaigns"]
            )
        ]
        pulls = self.pull_requests() if any(record["batches"] for record in records + awaited) else {}
        for record in awaited:
            todo = record["todo"]
            if self.observe_pulls(record, pulls):
                # Recorded, labeled and shown; nothing of a closed request is anybody's to do.
                record["todo"] = todo
                self.save(record, bump=False)
        for record in records:
            changed = False
            asked = record.get("asked")
            seen = max(filter(None, [record.get("watched_at"), (asked or {}).get("at")]), default=None)
            if (
                self.queued(record)
                and record["status"] not in STOPPED
                and not record.get("stopped_at")
                and seen
                and now() > datetime.fromisoformat(seen) + UNWATCHED
            ):
                # The job that waits for the batches starts itself again as it ends: it was lost with its runner.
                self.ask_doctor(
                    record,
                    f"Nothing has looked at the request's batches since {seen}: the job that waits for them "
                    "was lost. They stay queued on their node.",
                )
                changed = True
            if record.get("stopped_at") and not self.queued(record) and "stopping" not in record["todo"]:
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

    def refresh(self, record):
        """The status the facts force; the rest of it is the agent's proposal or a breaker's."""
        busy = self.queued(record)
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
                    # The commit it started on: what it returns is delivered on it, wherever `main` is by then.
                    "main_sha": batch["main_sha"],
                    # Its files, in a folder of this name beside the inbox.
                    "files": batch["batch"]
                    if returned and (self.work / "batches" / batch["batch"]).is_dir()
                    else None,
                    "campaigns": [
                        {
                            key: campaign.get(key)
                            for key in ("id", "stage", "outcome", "proposed", "pr", "pr_state", "pr_checks")
                        }
                        | {"target": campaign["spec"]["target"]}
                        for campaign in batch["campaigns"]
                    ],
                }
            )
        node = record.get("node") or {}
        return {
            "issue": record["issue"],
            "rev": record["rev"],
            "why": record["todo"],
            "status": record["status"],
            # Why the script stopped the request for its doctor or owner, when it did.
            "alert": record.get("alert"),
            # What the doctor said when it let the request go on.
            "doctor": record.get("doctor"),
            # The node the request holds for its batches: how many it has had, and why it is gone when it is.
            "node": {"jobs": node.get("jobs", 0), "host": node.get("host"), "lost": node.get("lost")},
            # The workflow whose agent last had the request.
            "playbook": record.get("playbook"),
            "stopped": bool(record.get("stopped_at")),
            "text": record["frozen"]["text"],
            "limits": record["limits"],
            "plan": record["plan"],
            # What the last answer asked for and did not get, or why it could not be read.
            "refused": record.get("refused") or [],
            "batches": batches,
            # How many batches the agent may ask for now: the request's own count, and its queue's.
            "batches_left": self.can_queue(record),
            # The request's next batch, should the agent ask for one.
            "next_batch": f"{record['issue']}-b{len(record['batches']) + self.queued(record) - len(self.live(record)) + 1}",
        }

    def write_inbox(self, main_sha, due):
        inbox = {
            "main_sha": main_sha,
            # The workflow's own commit: what a batch's container runs is fetched at it.
            "commit": os.environ["GITHUB_SHA"],
            "mode": self.config["mode"],
            "limits": {**self.limits, "request": self.ranges},
            "requests_with_a_node": self.running(),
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
                self.ask_doctor(
                    record,
                    f"The agent left this request unanswered {UNANSWERED} times; see the workflow's runs.",
                )
                self.save(record)
                continue
            handed.append(self.request(record))
            by = "playbook" if playbook else "foreman"
            record["pass"] = {"run": self.run, "at": stamp(), "by": by, "todo": list(record["todo"])}
            # The batches whose files this agent gets: one that ends while it works is the next agent's.
            record["pass"]["returned"] = [
                b["batch"] for b in handed[-1]["batches"] if b["state"] == "returned"
            ]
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
            or not self.ranges["loop_hours"]["min"] <= hours <= self.ranges["loop_hours"]["max"]
        ):
            raise ValueError(
                f"loop_hours is at least {self.ranges['loop_hours']['min']} and at most {self.ranges['loop_hours']['max']}"
            )
        # The loop is over after this many rounds though it has hours left: only a request that says so has one.
        rounds = given.get("max_rounds")
        if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1):
            raise ValueError("max_rounds is a whole number of rounds, 1 or more")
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
            **({"max_rounds": rounds} if rounds is not None else {}),
            "model": model,
            "goal": goal,
            "brief": brief,
        }

    def ask(self, record, asked, main_sha):
        """Takes the specs as the request's next batch, for the node's job to queue; raises ValueError with why not."""
        if asked.keys() - {"campaigns"}:
            raise ValueError("a batch holds only its campaigns' specs: its machine is the script's")
        why = self.held(record)
        if why:
            raise ValueError(why)
        campaigns = asked.get("campaigns")
        if not isinstance(campaigns, list) or not 0 < len(campaigns) <= self.limits["campaigns_per_batch"]:
            raise ValueError(f"a batch holds 1 to {self.limits['campaigns_per_batch']} campaigns")
        waiting = (record.get("asked") or {}).get("batches") or []
        opened = sum(
            campaign.get("pr_state") == "OPEN"
            for other in self.records()
            for batch in other["batches"]
            for campaign in batch["campaigns"]
        )
        if (
            opened + len(campaigns) + sum(len(batch["campaigns"]) for batch in waiting)
            > self.limits["max_open_prs"]
        ):
            raise ValueError(
                f"{opened} shepherd pull requests are open; the limit is {self.limits['max_open_prs']}"
            )
        specs = [self.spec(given, record, main_sha) for given in campaigns]
        if len({json.dumps(spec["target"], sort_keys=True) for spec in specs}) != len(specs):
            raise ValueError("a batch runs a target once")
        name = f"{record['issue']}-b{len(record['batches']) + len(waiting) + 1}"
        # The worker's own limit: its longest loop and what a batch takes beside it.
        minutes = max(spec["loop_hours"] for spec in specs) * 60 + self.job["overhead_minutes"]
        record.setdefault("asked", {"run": self.run, "at": stamp(), "batches": []})["batches"].append(
            {
                "batch": name,
                "main_sha": main_sha,
                "timeout_minutes": int(min(minutes, self.limits["batch_hours"] * 60)),
                # As the container names them (scripts/campaign-runner/campaign_io.py): a campaign's place in the batch.
                "campaigns": [
                    {"id": f"{name}-c{card}", "spec": {"id": f"{name}-c{card}", "card": card, **spec}}
                    for card, spec in enumerate(specs)
                ],
            }
        )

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
                value = min(value, self.ranges[name]["max"])
                record["limits"][name] = max(value, self.ranges[name].get("min", value))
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
        handed = (record.get("pass") or {}).get("returned")
        for batch in record["batches"]:
            if not batch.get("ended_at") or batch.get("harvested_at"):
                continue
            if handed is not None and batch["batch"] not in handed:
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
        if status == "queued" and record["status"] in STOPPED:
            # A stop is lifted by the doctor's verdict or by a member, not by the agent that read it.
            refused.append("status 'queued': the request is stopped")
        elif status in ("idle", "needs-owner", "queued"):
            record["status"] = status
        elif status == "done" or record.get("stopped_at"):
            if self.queued(record):
                refused.append("done: a batch is still running")
            else:
                record.update(status="done", closed_at=stamp())
        elif status is not None:
            refused.append(f"status {status!r} is not the agent's to set")
        # Two batches in a row that delivered nothing: more of the same is not worth a node unasked.
        recent = [batch for batch in record["batches"][record["batches_base"] :] if batch.get("ended_at")][
            -2:
        ]
        if len(recent) == 2 and not self.queued(record) and record["status"] == "queued":
            if not any(
                c.get("outcome") in DELIVERED or c.get("proposed") for b in recent for c in b["campaigns"]
            ):
                self.ask_owner(
                    record,
                    "The last two batches delivered nothing. Label the issue `shepherd` again to go on.",
                )
        asked = given.get("batch")
        # One batch, or the next ones in order: the second waits on the node while the first runs.
        for wanted in [] if asked is None else asked if isinstance(asked, list) else [asked]:
            try:
                if record.get("alert") and record["status"] in STOPPED:
                    raise ValueError(record["alert"])
                self.ask(record, wanted, main_sha)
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
            self.ask_doctor(
                record,
                f"The next batch was not taken ({taken[7:]})."
                if taken
                else "The agent's answer left nothing running.",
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
                            isinstance(given[name], list)
                            and not all(isinstance(entry, dict) for entry in given[name])
                        ):
                            what = {list: "a JSON list of objects", dict: "a JSON object"}.get(
                                kind, "a JSON object or a list of them"
                            )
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
        if record.get("alert") and status in STOPPED:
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
                lines += ["", f"`{batch['name']}` waits. spur says: {batch['phase']}"]
            if batch.get("started_at"):
                end = datetime.fromisoformat(batch["ended_at"]) if batch.get("ended_at") else now()
                minutes += (end - datetime.fromisoformat(batch["started_at"])).total_seconds() / 60
        for wanted in (record.get("asked") or {}).get("batches") or []:
            lines += ["", f"Batch `{wanted['batch']}` is about to be queued."]
        node = record.get("node")
        if node and self.live(record):
            where = f"`{node['host']}`" if node.get("host") else "not started yet"
            lines += ["", f"Node: {where}, number {node['jobs']} of the request, held since {node['since']}."]
            if node.get("lost"):
                lines[-1] += f" Lost: {node['lost']}."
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
            held = record.get("pass") or {}
            if held.get("run") == self.run:
                # This run's agent is done with the request, answered or not. A foreman's run leaves it to the
                # workflow it started: one started twice meanwhile is handed the request once.
                del record["pass"]
                self.save(record, bump=False)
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
    for name in (
        "enter",
        "observe",
        "handover",
        "record",
        "node",
        "after",
        "verdict",
        "leftovers",
        "logs",
        "progress",
    ):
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
        if name in ("node", "after", "verdict"):
            command.add_argument("--issue", required=True, help="the request of this run")
        if name == "after":
            command.add_argument("--failed", action="store_true", help="the node's job of this run failed")
            command.add_argument("--node", action="store_true", help="the run is the node's job's")
        if name == "verdict":
            command.add_argument("--verdict", required=True, choices=["retry", "needs-owner", "default"])
            command.add_argument("--message", default="", help="the doctor's words for the owner")
        if name == "logs":
            command.add_argument("--issue", default="", help="the request the doctor is started for, if any")
            command.add_argument(
                "--run", default="", help="the run that failed, if the doctor is started for one"
            )
            command.add_argument("--to", required=True, help="the folder the doctor reads the logs from")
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
        if getattr(args, "run", None) and not re.fullmatch(r"[0-9]+", args.run):
            raise ValueError("--run is a run's number")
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
        if args.command == "node":
            # It holds the records only while it looks: the job waits for hours.
            result = shepherd.node(args.issue)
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
                elif args.command == "after":
                    result = shepherd.after(args.issue, args.failed, args.node)
                elif args.command == "verdict":
                    result = shepherd.verdict(args.issue, args.verdict, args.message)
                elif args.command == "logs":
                    result = shepherd.logs(args.issue, args.run, args.to)
                elif args.command == "leftovers":
                    result = shepherd.leftovers()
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
