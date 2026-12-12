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
ROOT = HERE.parent
WORKER = HERE / "campaign-runner"
sys.path[:0] = [str(HERE), str(WORKER)]
import campaign_io  # noqa: E402
from release import SHEPHERD_APP_LOGIN, UPGRADE_BRANCH_PATTERN, UPGRADE_LABEL  # noqa: E402
from spur import Spur, Unreached  # noqa: E402

WORKFLOW = ROOT / "workflows/optimize-and-deliver-kernels.md"
ANSWER, STRUCTURED = "answer_request", ("plan", "limits", "outcomes", "batch")
KEPT = timedelta(days=3)
SHAPES = {"plan": dict, "limits": dict, "outcomes": list, "batch": (dict, list)}
SCHEMA_PATH = re.compile(r"aklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json")
MARKER = re.compile(r"shepherd-campaign:\s*(\d+-b\d+-c\d+)")
AUTHOR = "app/aklr-shepherd"
STATUSES = ("queued", "running", "needs-doctor", "needs-owner", "idle", "done")
STOPPED = ("needs-doctor", "needs-owner")
VERSION = 3
STAGES = ("started", "prepare", "no-time", "loop", "finalize", "validated")
RAN = ("loop", "finalize", "validated")
COUNTED = ("delivered", "delivered-below-goal", "no-gain", "rejected")
DELIVERED = ("delivered", "delivered-below-goal")
SPEC_FIELDS = {"target", "mode", "backend", "loop_hours", "max_rounds", "model", "goal", "brief"}
GOALS = ("entry_bar", "speedup")
UNANSWERED = 3
PASS = timedelta(minutes=120)
DONE, ERROR = re.compile(r"SHEPHERD_DONE (\d+) (\d+) ([0-9a-f]{64})"), re.compile(r"SHEPHERD_ERROR (.*)")
OVER = ("Failed", "Stopped", "Succeeded")
EXPECTED = ("TIMEOUT", "COMPLETED", "no node")
UNWATCHED = timedelta(minutes=90)
UNREACHED = timedelta(minutes=15)
LOG_LINES = 400
LOOKING = timedelta(minutes=5)
OVERTIME = timedelta(minutes=30)
DOCTOR = timedelta(hours=1)
STARTS = 3
STARTED = re.compile(r"(.+) #([0-9]+)")
WAITS = "the request waits for a node"
MAINTENANCE_COMMAND = "@aklr-shepherd"
MAINTENANCE_MENTION = re.compile(
    rf"(?<![A-Za-z0-9_.@-]){re.escape(MAINTENANCE_COMMAND)}(?![A-Za-z0-9_-])", re.IGNORECASE
)
PR_NUMBER = re.compile(r"[1-9][0-9]*")
WORKFLOWS = {"node": "shepherd-spur.yml", "doctor": "diagnose-stops.lock.yml", "foreman": "foreman.lock.yml"}
ENTRY = (
    'd=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 '
    'https://github.com/{repository}.git {commit} && git -C "$d" checkout -q FETCH_HEAD && '
    'exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"'
)


def now():
    return datetime.now(timezone.utc)


def stamp(time=None):
    return (time or now()).isoformat(timespec="seconds")


def instant(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def pause(seconds):
    time.sleep(seconds)


def gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def clipped(value, limit):
    return value[:limit] if isinstance(value, str) else ""


def read_members(given):
    try:
        members = json.loads(given)
    except ValueError:
        return []
    if isinstance(members, list) and all(isinstance(login, str) and login for login in members):
        return members
    return []


class Shepherd:
    def __init__(self, config):
        self.config = config
        self.repository = os.environ["GITHUB_REPOSITORY"]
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
        self.state.mkdir(parents=True, exist_ok=True)
        with open(self.state / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def maintained_pull(self, pr):
        pull = json.loads(gh("api", f"repos/{self.repository}/pulls/{int(pr)}"))
        head_repository = (pull["head"].get("repo") or {}).get("full_name")
        if (
            pull["state"] == "open"
            and pull["user"]["login"] == SHEPHERD_APP_LOGIN
            and pull["base"]["ref"] == "main"
            and pull["base"]["repo"]["full_name"] == self.repository
            and head_repository == self.repository
            and UPGRADE_BRANCH_PATTERN.fullmatch(pull["head"]["ref"])
            and UPGRADE_LABEL in {label["name"] for label in pull["labels"]}
        ):
            return pull
        return None

    def comment_refusal(self, pull, comment_id, members):
        found = json.loads(gh("api", f"repos/{self.repository}/issues/comments/{int(comment_id)}"))
        author = found.get("user") or {}
        requested = (
            str(found.get("id")) == comment_id
            and found.get("issue_url") == pull["issue_url"]
            and author.get("type") == "User"
            and author.get("login") in members
            and not author["login"].endswith("[bot]")
            and MAINTENANCE_MENTION.search(found.get("body") or "")
            and found.get("created_at")
            and found["created_at"] == found.get("updated_at")
        )
        if not requested:
            return f"comment {comment_id} is not a member's unedited request on #{pull['number']}"
        return None

    def gate_pull_request(self, pr, actor, members, comment_id=None):
        refused = {"due": False, "pr": None, "head": None}
        if actor != SHEPHERD_APP_LOGIN and actor not in members:
            return {**refused, "reason": f"{actor} is neither {SHEPHERD_APP_LOGIN} nor a member"}
        if not PR_NUMBER.fullmatch(pr):
            return {**refused, "reason": f"{pr!r} is not a pull request number"}
        pull = self.maintained_pull(pr)
        if pull is None:
            reason = f"#{pr} is not an open stack upgrade pull request of {SHEPHERD_APP_LOGIN}"
            return {**refused, "reason": reason}
        reason = comment_id and self.comment_refusal(pull, comment_id, members)
        if reason:
            return {**refused, "reason": reason}
        head = pull["head"]["sha"]
        accepted = {"due": True, "pr": pull["number"], "head": head, "reason": f"#{pr} is eligible"}
        return accepted | ({"comment_id": comment_id} if comment_id else {})

    def check_head(self, pr, head, members, comment_id=None):
        pull = self.maintained_pull(pr)
        if pull is None:
            raise ValueError(f"#{pr} is no longer an open stack upgrade pull request of {SHEPHERD_APP_LOGIN}")
        if pull["head"]["sha"] != head:
            raise ValueError(f"#{pr} moved from {head} to {pull['head']['sha']}")
        reason = comment_id and self.comment_refusal(pull, comment_id, members)
        if reason:
            raise ValueError(reason)
        return {"pr": pull["number"], "head": head}

    def load(self, issue):
        path = self.state / "requests" / f"{int(issue)}.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        return record if record.get("version") == VERSION else None

    def records(self):
        paths = sorted((self.state / "requests").glob("*.json"), key=lambda path: int(path.stem))
        return [record for path in paths if (record := self.load(path.stem))]

    def save(self, record, bump=True):
        if bump:
            record["rev"] += 1
        directory = self.state / "requests"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{record['issue']}.tmp"
        temporary.write_text(json.dumps(record, indent=1))
        os.replace(temporary, directory / f"{record['issue']}.json")

    def flying(self, record):
        held = record.get("pass")
        if held and now() < datetime.fromisoformat(held["at"]) + PASS:
            return held
        return None

    @staticmethod
    def due(record, why):
        record["todo"] = sorted({*record["todo"], why})

    @staticmethod
    def doctor_due(record):
        if record["status"] != "needs-doctor" or "stopped" not in record["todo"]:
            return False
        started = record.get("doctor_at")
        return not started or now() > datetime.fromisoformat(started) + DOCTOR

    @staticmethod
    def tasks(record):
        return [why for why in record["todo"] if why != "stopped"]

    def ask_owner(self, record, alert):
        record.update(status="needs-owner", alert=alert)

    def ask_doctor(self, record, alert):
        if record.get("doctored", 0) >= self.limits["doctor_retries"]:
            return self.ask_owner(
                record, alert + f" The doctor already retried this request {record['doctored']} times."
            )
        record.update(status="needs-doctor", alert=alert)
        self.due(record, "stopped")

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
            record.update(fresh, batches_base=len(record["batches"]))
            record["todo"] = ["replaced"]
            self.renew(record)
        elif record["status"] in (*STOPPED, "idle"):
            record.update(
                status="queued", alert=None, unanswered=0, doctored=0, batches_base=len(record["batches"])
            )
            record["todo"] = sorted({*record["todo"], "resumed"} - {"stopped"})
            self.renew(record)
            self.lift(record)
        else:
            return {"issue": number, "frozen": False, "why": "the request is already frozen from this text"}
        self.save(record)
        return {"issue": number, "frozen": True, "why": record["todo"]}

    @staticmethod
    def renew(record):
        record.pop("doctor_at", None)
        if record.get("node"):
            record["node"].update(used_minutes=0, seen=None)

    def lift(self, record):
        node = record.get("node")
        if node and node.get("lost"):
            node.update(lost=None, retry=True)
        record["watched_at"] = stamp()
        self.refresh(record)

    def stop(self, event):
        record = self.load(event["issue"]["number"])
        if record is None or record.get("stopped_at") or record.get("closed_at"):
            return {"stopped": False}
        record["stopped_at"] = stamp()
        self.save(record)
        return {"stopped": True}

    def enter(self, name, event, actor, members, issue, main_sha, pr=None):
        if name == "issue_comment" or pr:
            return self.enter_pull_request(name, event, actor, members, pr)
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
            change, who = None, ()
            if issue:
                fetched = json.loads(gh("api", f"repos/{self.repository}/issues/{int(issue)}"))
                if "pull_request" in fetched:
                    raise ValueError(f"#{issue} is not an issue")
                event, change = {"issue": fetched, "sender": {"login": actor}}, self.freeze
                who = (("started this run", actor), ("wrote the issue", fetched["user"]["login"]))
        else:
            raise ValueError(f"the foreman has no entry for a {name} event")
        for role, login in who:
            if login not in members:
                refused = f"{login}, who {role}, is not a member"
                if name == "issues" and event.get("action") == "labeled":
                    try:
                        gh(
                            "api",
                            f"repos/{self.repository}/issues/{int(event['issue']['number'])}/comments",
                            "-f",
                            f"body=shepherd: the label was not taken: {refused} (`SHEPHERD_ALLOWED_USERS`).",
                        )
                    except subprocess.CalledProcessError as error:
                        print(f"the refusal was not written: {(error.stderr or '')[:300]}", file=sys.stderr)
                return {"due": False, "refused": refused}
        if change:
            change(event)
        return self.observe(main_sha)

    def enter_pull_request(self, name, event, actor, members, pr):
        if os.environ.get("GITHUB_REF") != "refs/heads/main":
            return {"due": False, "why": "a pull request is maintained only from main"}
        who = [("started this run", actor)]
        if name == "issue_comment":
            if event["repository"]["full_name"] != self.repository:
                raise ValueError(f"the event is of {event['repository']['full_name']}, not {self.repository}")
            command = (
                event.get("action") == "created"
                and (event.get("issue") or {}).get("pull_request")
                and MAINTENANCE_MENTION.search((event.get("comment") or {}).get("body") or "")
                and event["comment"]["user"].get("type") == "User"
                and not event["comment"]["user"]["login"].endswith("[bot]")
            )
            if not command:
                return {"due": False, "why": "not a pull request maintenance command"}
            pr = str(int(event["issue"]["number"]))
            who += [
                ("caused the event", event["sender"]["login"]),
                ("wrote the command", event["comment"]["user"]["login"]),
            ]
        elif name != "workflow_dispatch":
            raise ValueError(f"the foreman takes a pull request only by hand or by {MAINTENANCE_COMMAND}")
        for role, login in who:
            if login not in members:
                return {"due": False, "refused": f"{login}, who {role}, is not a member"}
        if self.maintained_pull(pr) is None:
            return {"due": False, "why": f"#{pr} is not a pull request the shepherd maintains"}
        if name == "issue_comment":
            return {"due": True, "pr": pr, "comment_id": str(int(event["comment"]["id"]))}
        return {"due": True, "pr": pr}

    @staticmethod
    def live(record):
        return [batch for batch in record["batches"] if not batch.get("ended_at")]

    def queued(self, record):
        return len(self.live(record)) + len((record.get("asked") or {}).get("batches") or [])

    def holds(self, record):
        node = record.get("node") or {}
        if node.get("retry") or node.get("waits"):
            return False
        life = timedelta(minutes=int(self.job["node_minutes"]) + self.queue_minutes + 15)
        gone = not node or node.get("lost") or (node.get("at") and now() - instant(node["at"]) > life)
        return bool(self.queued(record)) and not (record["status"] in STOPPED and gone)

    def waits(self, record):
        return bool(
            (record.get("node") or {}).get("waits")
            and self.queued(record)
            and record["status"] not in STOPPED
            and not record.get("stopped_at")
        )

    def wakes(self):
        return self.limits["max_nodes"] > self.running() and any(
            self.waits(record) and not self.looked(record) for record in self.records()
        )

    def running(self, but=None):
        return sum(self.holds(record) for record in self.records() if record["issue"] != but)

    def batches_left(self, record):
        asked = record["limits"].get("max_batches", self.ranges["max_batches"]["default"])
        used = [
            batch
            for batch in record["batches"][record["batches_base"] :]
            if not batch.get("ended_at") or any(c.get("stage") in RAN for c in batch["campaigns"])
        ]
        return max(0, int(asked) - len(used) - len((record.get("asked") or {}).get("batches") or []))

    def held(self, record):
        if self.config["mode"] != "run":
            return f"the mode is {self.config['mode']}: no batch is created"
        if record.get("stopped_at"):
            return "the request is stopped"
        if record["status"] in (*STOPPED, "done"):
            return f"the request is {record['status']}"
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
        if self.held(record):
            return 0
        return min(self.batches_left(record), self.limits["queued_batches"] - self.queued(record))

    def ended(self, record, batch, why, returned, quiet=False):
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
            where = " in its bootstrap" if batch["stage"] == "bootstrap" else ""
            self.ask_doctor(
                record,
                f"Batch `{batch['name']}` started no optimization loop ({batch['ended']}{where}). Nothing "
                "more is created until the doctor or a member lets the request go on.",
            )
        else:
            self.due(record, "harvest")

    @staticmethod
    def key(record):
        return f"shp-r{int(record['issue'])}"

    def payload(self, record, batch):
        job, runtime = self.job, self.config["runtime"]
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
            "model_secret": job["model_secret"],
            "env": {
                "MAIN_SHA": batch["main_sha"],
                "REPOSITORY": self.repository,
                "SHEPHERD_BATCH": batch["batch"],
                "SHEPHERD_SPECS": base64.b64encode(json.dumps(specs).encode()).decode(),
                "SHEPHERD_MODEL_SECRET": job["model_secret"],
                "SHEPHERD_IMAGE": image,
                "TIMEOUT_MINUTES": str(batch["timeout_minutes"]),
                "HYPERLOOM_SHA": str(runtime["hyperloom_sha"]),
                "CLAUDE_VERSION": str(runtime["claude_version"]),
                "EFFORT": str(runtime["effort"]),
            },
        }

    def node_payload(self):
        job = self.job
        return {
            "account": job["account"],
            "qos": job["qos"],
            "partition": job["partition"],
            "resources": dict(job["resources"]),
            "minutes": int(job["node_minutes"]),
            "pending_minutes": self.queue_minutes + 15,
            "idle_minutes": int(job["idle_minutes"]),
        }

    def spur(self):
        return Spur()

    def node(self, issue):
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
                "batches": [
                    {"batch": batch["batch"], "ended": batch["ended"], "stage": batch.get("stage")}
                    for batch in record["batches"]
                    if batch.get("ended_at") and batch["name"] not in before
                ],
            }

        unreached = None
        while True:
            with self.locked():
                record = self.load(issue)
                if record is None:
                    return result("no request")
                try:
                    over = self.look(record, spur)
                except Unreached as error:
                    unreached = unreached or now()
                    if now() > unreached + UNREACHED:
                        raise
                    print(f"the login node was not reached: {error}", file=sys.stderr)
                    kept = self.load(issue) or {"batches": []}
                    ended = [b for b in kept["batches"] if b.get("ended_at") and b["name"] not in before]
                    over = "a batch is over" if ended else None
                else:
                    unreached = None
                    record["watched_at"] = record["looking_at"] = stamp()
                    self.refresh(record)
                    self.save(record, bump=bool(over) and not self.flying(record))
                    self.publish()
            if over:
                return result(over)
            if now() > until:
                return result(None)
            pause(int(self.job["poll_seconds"]))

    def look(self, record, spur):
        key, over = self.key(record), None
        if record.get("stopped_at"):
            record.pop("asked", None)
        for batch in self.live(record):
            if batch.get("unsent") and record.get("stopped_at"):
                del batch["unsent"]
            elif batch.get("unsent"):
                over = self.submit(record, batch, spur) or over
        while record.get("asked"):
            wanted = record["asked"]["batches"].pop(0)
            if not record["asked"]["batches"]:
                del record["asked"]
            attempt = os.environ["GITHUB_RUN_ATTEMPT"]
            if not re.fullmatch(r"[0-9]+", attempt):
                raise ValueError("GITHUB_RUN_ATTEMPT is not a number")
            digest = hashlib.sha256()
            for path in sorted(path for path in WORKER.iterdir() if path.is_file()):
                digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
            batch = {
                "name": f"shp-{wanted['batch']}-{self.run}-{attempt}",
                "batch": wanted["batch"],
                "run": self.run,
                "worker_sha256": digest.hexdigest(),
                "main_sha": wanted["main_sha"],
                "submitted_at": stamp(),
                "timeout_minutes": wanted["timeout_minutes"],
                "campaigns": wanted["campaigns"],
                "unsent": True,
            }
            record["batches"].append(batch)
            self.save(record, bump=not self.flying(record))
            over = self.submit(record, batch, spur) or over
        live = self.live(record)
        if record.get("stopped_at") or (
            record["status"] in STOPPED and not (record.get("node") or {}).get("lost")
        ):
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
        node, lost, up = record.get("node"), None, False
        for batch in live:
            name = batch["name"]
            state = spur.state(name)
            phase = " ".join(filter(None, [state.get("phase"), state.get("message")])) if state else "absent"
            if state and state.get("phase") == "Running" and not batch.get("started_at"):
                batch["started_at"] = stamp()
            if state and state.get("phase") == "Running" and state.get("host") and node:
                node["host"] = state["host"]
            if state and state.get("phase") in ("Running", "Pending") and node:
                node.pop("retry", None)
                node.pop("waits", None)
            if state and state.get("phase") == "Running":
                up = True
                batch.setdefault("running_since", stamp())
            else:
                batch.pop("running_since", None)
            batch["phase"] = clipped(phase, 200)
            if state is None:
                self.ended(record, batch, "spur has no such batch", None)
                self.save(record, bump=not self.flying(record))
                over = "a batch is over"
                continue
            if state["phase"] == "Lost":
                lost = state.get("message") or "no node"
                continue
            if state["phase"] == "Pending":
                continue
            tail = spur.log(name, state, 50)
            done = [found for line in tail if (found := DONE.fullmatch(line.rstrip()))]
            error = [found for line in tail if (found := ERROR.fullmatch(line.rstrip()))]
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
            elif now() > datetime.fromisoformat(batch["running_since"]) + OVERTIME + timedelta(
                minutes=int(batch["timeout_minutes"])
            ):
                why = f"it ran past its time limit of {batch['timeout_minutes']} minutes"
            if why:
                self.ended(record, batch, why, returned)
                self.save(record, bump=not self.flying(record))
                try:
                    spur.delete(name)
                except RuntimeError as failure:
                    batch["ended"] = clipped(f"{why}; {failure}", 300)
                over = "a batch is over"
        if node:
            seen, node["seen"] = node.get("seen"), stamp() if up else None
            if up and seen:
                held = (now() - datetime.fromisoformat(seen)).total_seconds() / 60
                node["used_minutes"] = round(node.get("used_minutes", 0) + held, 2)
        live = self.live(record)
        if lost and live and not (record.get("node") or {}).get("lost"):
            node = record.setdefault(
                "node", {"jobs": 0, "since": stamp(), "host": None, "lost": None, "used_minutes": 0}
            )
            again = node.pop("retry", None)
            node.pop("waits", None)
            if (lost in EXPECTED or again) and self.running(record["issue"]) >= self.limits["max_nodes"]:
                node.update(retry=True, waits=True)
                over = WAITS
            elif lost in EXPECTED or again:
                if node.get("used_minutes", 0) > self.limits["node_hours"] * 60:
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
                            node.update(jobs=node["jobs"] + 1, at=stamp(), job=taken.get("job"), host=None)
                            for batch in live:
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
                try:
                    spur.drop(key) if over_for_good else spur.release(key)
                except (ValueError, RuntimeError, OSError) as error:
                    print(f"the node was not given up: {error}", file=sys.stderr)
                else:
                    if over_for_good:
                        del record["node"]
            if record.get("stopped_at") and not record.get("closed_at") and "stopping" not in record["todo"]:
                self.due(record, "stopping")
        elif not over and record["batches"]:
            due = "pulls" in record["todo"]
            try:
                self.observe_pulls(record, self.pull_requests())
            except subprocess.CalledProcessError as error:
                print(f"the pull requests were not listed: {(error.stderr or '')[:300]}", file=sys.stderr)
            if not due and "pulls" in record["todo"]:
                over = "a pull request changed"
        return over

    def submit(self, record, batch, spur):
        over = None
        try:
            spur.create(self.payload(record, batch))
        except Unreached:
            raise
        except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as error:
            if not ("exists" in str(error) and spur.state(batch["name"])):
                self.ended(record, batch, f"its job was not submitted: {error}", None)
                over = "a batch was not submitted"
        del batch["unsent"]
        self.save(record, bump=not self.flying(record))
        return over

    @staticmethod
    def looked(record):
        seen = record.get("looking_at")
        return bool(seen and now() < datetime.fromisoformat(seen) + LOOKING)

    def after(self, issue, failed, node=True):
        record = self.load(issue)
        if record is None:
            return {"node": False, "doctor": False, "foreman": False}
        if failed and record["status"] not in STOPPED and self.queued(record):
            self.ask_doctor(
                record,
                f"The job that waits for the request's batches failed (workflow run {self.run}). The batches "
                "stay queued on their node.",
            )
        if record.get("stopped_at") and not record.get("closed_at") and not self.queued(record):
            self.due(record, "stopping")
        doctor = self.doctor_due(record)
        if doctor:
            record["doctor_at"] = stamp()
        self.save(record, bump=False)
        self.publish()
        held = record.get("node") or {}
        lost = bool(held.get("lost") or held.get("waits"))
        looked = not node and self.looked(record)
        left = self.left(record, since=record.get("looking_at")) if node else self.left(record)
        goes = left or (
            bool(self.queued(record)) and not (lost or failed or looked) and record["status"] not in STOPPED
        )
        if node or left:
            record["looking_at"] = stamp() if goes else None
            self.save(record, bump=False)
        return {
            "node": goes,
            "doctor": doctor,
            "foreman": bool(self.tasks(record)) or self.wakes(),
        }

    def start(self, nodes, doctor, doctor_run, foreman):
        wanted = [("node", f"issue={int(issue)}") for issue in nodes]
        wanted += [("doctor", f"issue={int(doctor)}")] if doctor else []
        wanted += [("doctor", f"run={int(doctor_run)}")] if doctor_run else []
        wanted += [("foreman", None)] if foreman else []
        failed = []
        for workflow, given in wanted:
            command = ["workflow", "run", WORKFLOWS[workflow], "--repo", self.repository, "--ref", "main"]
            command += ["-f", given] if given else []
            for attempt in range(STARTS):
                try:
                    gh(*command)
                    break
                except subprocess.CalledProcessError as error:
                    said = f"{WORKFLOWS[workflow]} {given or ''}: {(error.stderr or '').strip()[:200]}"
                    print(f"not started, attempt {attempt + 1}: {said}", file=sys.stderr)
                    if attempt + 1 < STARTS:
                        pause(5 * 2**attempt)
            else:
                failed.append(f"{WORKFLOWS[workflow]} {given or ''}".strip())
        if doctor and f"{WORKFLOWS['doctor']} issue={int(doctor)}" in failed:
            with self.locked():
                record = self.load(doctor)
                if record and record.pop("doctor_at", None):
                    self.save(record, bump=False)
        if failed:
            raise RuntimeError(f"not started: {'; '.join(failed)}")
        return {"started": len(wanted)}

    def left(self, record, since=None):
        ended = max(filter(None, [record.get("closed_at"), record.get("stopped_at")]), default=None)
        if not ended or not (record.get("node") or self.queued(record)):
            return False
        if since:
            return datetime.fromisoformat(ended) >= datetime.fromisoformat(since)
        return not self.looked(record)

    def leftovers(self):
        nodes = []
        free = self.limits["max_nodes"] - self.running()
        for record in self.records():
            waited = self.waits(record) and not self.looked(record) and free > 0
            if waited:
                free -= 1
            if waited or self.left(record):
                record["looking_at"] = stamp()
                self.save(record, bump=False)
                nodes.append(record["issue"])
        return {"nodes": nodes, "foreman": self.unheard()}

    def started(self):
        began = json.loads(gh("api", f"repos/{self.repository}/actions/runs/{self.run}"))
        since = instant(began.get("run_started_at") or began["created_at"])
        listed = gh(
            "run", "list", "--repo", self.repository, "--event", "workflow_dispatch", "--limit", "100",
            "--json", "displayTitle,createdAt,workflowName",
        )  # fmt: skip
        issues = set()
        for run in json.loads(listed):
            named = STARTED.fullmatch(run["displayTitle"])
            if named and named.group(1) == run["workflowName"] and instant(run["createdAt"]) >= since:
                issues.add(int(named.group(2)))
        return issues

    def unheard(self):
        made = self.state / "passes" / f"{self.run}.json"
        if not made.is_file():
            return False
        try:
            started = self.started()
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
            print(f"the started runs were not listed: {error}", file=sys.stderr)
            return False
        again = False
        for issue in json.loads(made.read_text())["issues"]:
            record = self.load(issue)
            held = (record or {}).get("pass") or {}
            if record is None or record.get("closed_at"):
                continue
            if held.get("run") != self.run or not self.tasks(record) or issue in started:
                continue
            del record["pass"]
            record["unanswered"] = record.get("unanswered", 0) + 1
            if record["unanswered"] >= UNANSWERED:
                record.update(todo=[], unanswered=0)
                self.ask_doctor(
                    record,
                    f"The agent left this request unanswered {UNANSWERED} times; see the workflow's runs.",
                )
            self.save(record)
            again = again or bool(self.tasks(record) or self.doctor_due(record))
        return again

    def logs(self, issue, run, to):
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
                    if "--allow-escape-sequences" not in (exc.stderr or ""):
                        raise
                    log = gh("api", "--allow-escape-sequences", path)
                log = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log)
                name = f"{failed}-{re.sub(r'[^A-Za-z0-9]+', '-', job['name']).strip('-')}.log"
                (folder / name).write_text("\n".join(log.splitlines()[-LOG_LINES:]), encoding="utf-8")
                written.append(name)
        return {"logs": written}

    def verdict(self, issue, verdict, message):
        record = self.load(issue)
        if record is None or record["status"] != "needs-doctor" or record.get("closed_at"):
            return {"issue": int(issue), "verdict": None}
        said = clipped(message, 1000)
        if verdict == "retry":
            record["doctored"] = record.get("doctored", 0) + 1
            record.update(status="queued", alert=None, doctor=said)
            self.lift(record)
            if not self.queued(record):
                self.due(record, "resumed")
        else:
            if verdict == "default":
                said = "The doctor's run ended without a verdict; see its run."
            record["status"] = "needs-owner"
            record["alert"] = f"{record.get('alert') or 'The request was stopped.'}\nThe doctor: {said}"
        self.refresh(record)
        self.save(record, bump=not self.flying(record))
        self.publish()
        return {
            "issue": int(issue),
            "verdict": verdict,
            "status": record["status"],
            "node": bool(self.queued(record)) and record["status"] not in STOPPED,
            "foreman": bool(record["todo"]) or self.wakes(),
        }

    def collect(self, spur, name, batch, lines):
        target = self.work / "batches" / batch
        shutil.rmtree(target, ignore_errors=True)
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            log.write("\n".join(spur.log(name, spur.state(name) or {}, lines)))
            log.flush()
            campaign_io.unpack(log.name, target)
        return target

    def pull_requests(self):
        search = ("pr", "list", "--repo", self.repository, "--state", "all", "--limit", "200")
        search += ("--author", AUTHOR, "--search", '"shepherd-campaign:" in:body', "--json")
        fields = "number,state,isDraft,body,url,author,isCrossRepository"
        try:
            listed = json.loads(gh(*search, f"{fields},statusCheckRollup"))
        except subprocess.CalledProcessError:
            listed = [{**pull, "checks": "?"} for pull in json.loads(gh(*search, fields))]
        found = {}
        for pull in listed:
            marker = MARKER.search(pull.get("body") or "")
            ours = (pull.get("author") or {}).get("login") == AUTHOR and pull.get(
                "isCrossRepository"
            ) is False
            if marker and ours:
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
                            campaign.update(outcome="infra-failed", summary="its pull request never appeared")
                            changed = True
                    continue
                if campaign.get("pr") != pull["number"]:
                    campaign.update(pr=pull["number"], pr_url=pull["url"])
                    campaign["outcome"] = campaign.get("proposed") or "delivered"
                    if label:
                        gh(
                            "api",
                            f"repos/{self.repository}/issues/{pull['number']}/labels",
                            "-f",
                            f"labels[]={label}",
                        )
                    changed = True
                if campaign.get("pr_state") != pull["state"]:
                    if campaign.get("pr_state") == "OPEN":
                        self.due(record, "pulls")
                    campaign["pr_state"] = pull["state"]
                    changed = True
                if (
                    pull["checks"] == "failing"
                    and campaign.get("pr_checks") != "failing"
                    and pull["state"] == "OPEN"
                ):
                    self.due(record, "pulls")
                    changed = True
                campaign.update(pr_draft=pull["isDraft"], pr_checks=pull["checks"])
        return changed

    def observe(self, main_sha, issue=None):
        records = [record for record in self.records() if not record.get("closed_at")]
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
                and not (record.get("node") or {}).get("waits")
                and seen
                and now() > datetime.fromisoformat(seen) + UNWATCHED
            ):
                self.ask_doctor(
                    record,
                    f"Nothing has looked at the request's batches since {seen}: the job that waits for them "
                    "was lost. They stay queued on their node.",
                )
                changed = True
            if record.get("stopped_at") and not self.queued(record) and "stopping" not in record["todo"]:
                self.due(record, "stopping")
                changed = True
            changed |= self.observe_pulls(record, pulls)
            self.refresh(record)
            self.save(record, bump=changed and not self.flying(record))
        if issue is None:
            due = [record for record in records if self.tasks(record) or self.doctor_due(record)]
        else:
            due = [
                record
                for record in records
                if record["issue"] == int(issue) and set(record["todo"]) - {"stopped"}
            ]
        self.write_inbox(main_sha, due)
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
        return {
            "due": bool(due),
            "requests": {record["issue"]: record["todo"] for record in due},
            "left": any(self.left(record) for record in self.records()),
        }

    def refresh(self, record):
        busy = self.queued(record)
        if record["status"] != "needs-doctor":
            record["todo"] = self.tasks(record)
            record.pop("doctor_at", None)
        if record.get("closed_at"):
            record["status"] = "done"
        elif busy and record["status"] in ("queued", "idle"):
            record["status"] = "running"
        elif not busy and record["status"] == "running":
            record["status"] = "queued"

    def attempts(self):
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
                    "main_sha": batch["main_sha"],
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
            "alert": record.get("alert"),
            "doctor": record.get("doctor"),
            "node": {"jobs": node.get("jobs", 0), "host": node.get("host"), "lost": node.get("lost")},
            "playbook": record.get("playbook"),
            "stopped": bool(record.get("stopped_at")),
            "text": record["frozen"]["text"],
            "limits": record["limits"],
            "plan": record["plan"],
            "refused": record.get("refused") or [],
            "batches": batches,
            "batches_left": self.can_queue(record),
            "next_batch": f"{record['issue']}-b{len(record['batches']) + self.queued(record) - len(self.live(record)) + 1}",
        }

    def write_inbox(self, main_sha, due):
        inbox = {
            "main_sha": main_sha,
            "commit": os.environ["GITHUB_SHA"],
            "mode": self.config["mode"],
            "limits": {**self.limits, "request": self.ranges},
            "requests_with_a_node": self.running(),
            "attempts": self.attempts(),
            "requests": [self.request(record) for record in due],
        }
        box = self.work / "inbox" / self.run
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir(parents=True)
        (box / "inbox.json").write_text(json.dumps(inbox, indent=1))

    def handover(self, to, playbook=None):
        to = Path(to)
        to.mkdir(parents=True, exist_ok=True)
        inbox = json.loads((self.work / "inbox" / self.run / "inbox.json").read_text())
        handed = []
        for request in inbox["requests"]:
            record = self.load(request["issue"])
            if record is None or record.get("closed_at"):
                continue
            doctor = not playbook and self.doctor_due(record)
            if not self.tasks(record) and not doctor:
                continue
            held = self.flying(record)
            if held and held["run"] != self.run and (playbook is None or held["by"] == "playbook"):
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
            handed[-1]["why"] = [*self.tasks(record), *(["stopped"] if doctor else [])]
            by = "playbook" if playbook else "foreman"
            record["pass"] = {"run": self.run, "at": stamp(), "by": by, "todo": self.tasks(record)}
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
                if doctor:
                    record["doctor_at"] = stamp()
                if not self.tasks(record):
                    del record["pass"]
            self.save(record, bump=False)
        inbox["requests"] = handed
        (to / "inbox.json").write_text(json.dumps(inbox, indent=1))
        return {"requests": [request["issue"] for request in handed]}

    def spec(self, given, record, main_sha):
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
        minutes = max(spec["loop_hours"] for spec in specs) * 60 + self.job["overhead_minutes"]
        record.setdefault("asked", {"run": self.run, "at": stamp(), "batches": []})["batches"].append(
            {
                "batch": name,
                "main_sha": main_sha,
                "timeout_minutes": int(min(minutes, self.limits["batch_hours"] * 60)),
                "campaigns": [
                    {"id": f"{name}-c{card}", "spec": {"id": f"{name}-c{card}", "card": card, **spec}}
                    for card, spec in enumerate(specs)
                ],
            }
        )

    def answer(self, record, given, main_sha):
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
            batch["harvested_at"] = stamp()
            for campaign in batch["campaigns"]:
                if (
                    campaign.get("stage") in RAN
                    and not campaign.get("outcome")
                    and not campaign.get("proposed")
                ):
                    campaign.update(outcome="infra-failed", summary="harvested and left without a verdict")
        status = given.get("status")
        if status == "done" or record.get("stopped_at"):
            if self.queued(record):
                refused.append("done: a batch is still running")
            else:
                record.update(status="done", closed_at=stamp())
        elif status == "queued" and record["status"] in STOPPED:
            refused.append("status 'queued': the request is stopped")
        elif status in ("idle", "needs-owner", "queued"):
            record["status"] = status
        elif status is not None:
            refused.append(f"status {status!r} is not the agent's to set")
        recent = [
            batch for batch in record["batches"][record["batches_base"] :] if batch.get("harvested_at")
        ][-2:]
        if len(recent) == 2 and not self.queued(record) and record["status"] == "queued":
            if not any(
                c.get("outcome") in DELIVERED or c.get("proposed") for b in recent for c in b["campaigns"]
            ):
                self.ask_owner(
                    record,
                    "The last two batches delivered nothing. Label the issue `shepherd` again to go on.",
                )
        asked = given.get("batch")
        for wanted in [] if asked is None else asked if isinstance(asked, list) else [asked]:
            try:
                if record.get("alert") and record["status"] in STOPPED:
                    raise ValueError(record["alert"])
                self.ask(record, wanted, main_sha)
            except ValueError as error:
                refused.append(f"batch: {error}")
        record["refused"] = refused
        seen = (record.pop("pass", None) or {}).get("todo")
        record["todo"] = [] if seen is None else [why for why in record["todo"] if why not in seen]
        if any(
            batch.get("ended_at")
            and not batch.get("harvested_at")
            and any(campaign.get("stage") in RAN for campaign in batch["campaigns"])
            for batch in record["batches"]
        ) and not record.get("stopped_at"):
            self.due(record, "harvest")
        record["unanswered"] = 0
        self.refresh(record)
        if record["status"] == "queued" and not record["todo"]:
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
                    raise ValueError(f"the request is {record['playbook']}'s to answer, not the foreman's")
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
                record = record and self.load(record["issue"])
                if record and not record.get("closed_at") and record["todo"]:
                    said = clipped(f"an answer was not read: {why}", 600)
                    record["refused"] = [*(record.get("refused") or []), said][-5:]
                    self.save(record, bump=False)
        return answered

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
        for record in self.records():
            held = record.get("pass") or {}
            if held.get("run") == self.run:
                del record["pass"]
                self.save(record, bump=False)
        return self.publish()

    def publish(self):
        try:
            return self.published()
        except subprocess.CalledProcessError as error:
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
    parser = argparse.ArgumentParser()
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
        "start",
        "logs",
        "progress",
        "gate-pr",
        "check-head",
    ):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "enter":
            command.add_argument("--event", help="the event's payload ($GITHUB_EVENT_PATH)")
            command.add_argument("--event-name", required=True)
        if name in ("enter", "gate-pr"):
            command.add_argument("--actor", required=True, help="who started the run")
        if name in ("enter", "gate-pr", "check-head"):
            command.add_argument(
                "--members",
                required=name != "check-head",
                default="[]",
                help="the members' logins, a JSON list",
            )
            command.add_argument("--pr", required=name != "enter", help="the pull request to maintain")
        if name in ("gate-pr", "check-head"):
            command.add_argument("--comment-id", help="the comment that asked for this maintenance")
        if name == "check-head":
            command.add_argument("--head", required=True, help="the head the run is bound to")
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
        if name == "start":
            command.add_argument(
                "--node", action="append", default=[], help="a request whose node job starts"
            )
            command.add_argument("--doctor", help="the request the doctor is started for")
            command.add_argument("--doctor-run", help="the failed run the doctor is started for")
            command.add_argument("--foreman", action="store_true", help="start a pass of the foreman")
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

        manual = Path(args.config).read_text(encoding="utf-8")
        if not manual.startswith("---\n") or "\n---\n" not in manual:
            raise ValueError(f"{args.config} has no front matter")
        shepherd = Shepherd(yaml.safe_load(manual.split("\n---\n")[0]))
        if args.command in ("enter", "observe") and not re.fullmatch(r"[0-9a-f]{40}", args.main_sha):
            raise ValueError("the base branch's commit is not a SHA")
        if getattr(args, "issue", None) and not re.fullmatch(r"[0-9]+", args.issue):
            raise ValueError("--issue is an issue's number")
        if args.command != "gate-pr" and getattr(args, "pr", None) and not PR_NUMBER.fullmatch(args.pr):
            raise ValueError("--pr is a pull request's number")
        if getattr(args, "pr", None) and getattr(args, "issue", None):
            raise ValueError("a run takes an issue or a pull request, not both")
        if getattr(args, "comment_id", None) and not PR_NUMBER.fullmatch(args.comment_id):
            raise ValueError("--comment-id is a comment's number")
        if args.command == "start":
            for number in (*args.node, args.doctor, args.doctor_run):
                if number and not re.fullmatch(r"[0-9]+", number):
                    raise ValueError("start takes issue and run numbers")
        if getattr(args, "run", None) and not re.fullmatch(r"[0-9]+", args.run):
            raise ValueError("--run is a run's number")
        if args.command in ("enter", "gate-pr", "check-head"):
            members = read_members(args.members)
        if args.command == "enter":
            if not members:
                raise ValueError("the variable SHEPHERD_ALLOWED_USERS is not a JSON list of logins")
            event = json.loads(Path(args.event).read_text()) if args.event else {}
        if args.command == "node":
            result = shepherd.node(args.issue)
        elif args.command == "gate-pr":
            result = shepherd.gate_pull_request(args.pr, args.actor, members, args.comment_id)
        elif args.command == "check-head":
            result = shepherd.check_head(args.pr, args.head, members, args.comment_id)
        elif args.command == "start":
            result = shepherd.start(args.node, args.doctor, args.doctor_run, args.foreman)
        else:
            with shepherd.locked():
                if args.command == "enter":
                    result = shepherd.enter(
                        args.event_name, event, args.actor, members, args.issue, args.main_sha, args.pr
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
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
