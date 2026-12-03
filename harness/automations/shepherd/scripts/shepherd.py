"""The shepherd's deterministic side: requests, batches, limits, the progress comment and the status label.

A request is an issue a member labeled `shepherd`, frozen as the event carried it. Its record is
`<execution.state_dir>/requests/<issue>.json`; only this script writes it. The agent reads the inbox,
`<execution.work_dir>/inbox/<run>/` as the workflow hands it over, and answers through the workflow's
`answer_request` safe output (INTERFACE.md has both formats). Every command takes `--config <policy.yaml>`.

`shepherd.py freeze --event <issues event JSON> --members <JSON list of logins>` freezes the labeled issue's
text. The same text again resumes a request that waits for its owner; a changed text replaces the request.
`shepherd.py stop --event <file> --members <file>` stops the closed issue's request.
Both exit 3, changing nothing, unless who caused the event and who wrote the issue are members.
`shepherd.py observe` looks at every open request's batches and pull requests: collects ended batches under
`<work_dir>/<issue>/<batch>/`, deletes them, records pull requests by the marker `shepherd-campaign: <id>`
in their body, writes the inbox and prints `{"due": <whether the agent has anything to do>}`.
`shepherd.py dispatch --answers <gh-aw's agent output>` checks each `answer_request` item against its request
and the policy, records it, and submits at most one batch per request: the worker (scripts/gpu-batch) with
the campaigns' specs as data, on the commit `observe` planned this run's pass against. An answer counts
only for a request of that pass.
`shepherd.py progress` rewrites each request's one comment and sets its `shepherd:<status>` label.

Environment: `GITHUB_REPOSITORY`, `GITHUB_RUN_ID` (a pass is its run's); `SHEPHERD_SAFE_API_KEY` (observe, dispatch); `SHEPHERD_LLM_API_KEY` and `SHEPHERD_LLM_BASE_URL`
(dispatch: a batch's model access); `gh` needs a token that may write issues and pull requests.
Exit 2: error.
"""

import argparse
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
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # harness/automations/shepherd
# The script a batch runs; the files beside it ride along.
WORKER = HERE / "gpu-batch/batch.sh"
# The workflow whose agent this script serves: its `allowed-files` are the paths a campaign may change.
WORKFLOW = ROOT / "workflows/optimize-and-deliver-kernels.md"
# The safe output the agent answers with, and its inputs that carry JSON.
ANSWER, STRUCTURED = "answer_request", ("plan", "limits", "outcomes", "batch")
# How long a pass and its inbox are kept: far longer than a run lasts, and a run reads only its own.
KEPT = timedelta(days=3)
# What each structured input of an answer is, once read back from its string.
SHAPES = {"plan": dict, "limits": dict, "outcomes": list, "batch": dict}
sys.path.insert(0, str(HERE))  # -I imports no sibling module otherwise
from safe_job import Safe  # noqa: E402

SCHEMA_PATH = re.compile(r"aklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json")
MARKER = re.compile(r"shepherd-campaign:\s*(\d+-b\d+-c\d+)")
STATUSES = ("queued", "running", "needs-owner", "idle", "done")
# A campaign's stages that mean its loop ran (scripts/gpu-batch/package.py).
RAN = ("loop", "finalize", "validated")
# Outcomes that use up one of a target's attempts.
COUNTED = ("delivered", "delivered-below-goal", "no-gain", "rejected")
DELIVERED = ("delivered", "delivered-below-goal")
SPEC_FIELDS = {"target", "mode", "backend", "loop_hours", "model", "goal", "brief"}
GOALS = {"entry_bar": False, "speedup": True, "roofline": True}
# Passes the agent may leave a request unanswered before its owner is asked.
UNANSWERED = 3


def now():
    return datetime.now(timezone.utc)


def stamp(time=None):
    return (time or now()).isoformat(timespec="seconds")


def gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def clipped(value, limit):
    return value[:limit] if isinstance(value, str) else ""


class Shepherd:
    def __init__(self, config):
        self.config = config
        self.repository = os.environ["GITHUB_REPOSITORY"]
        # A pass belongs to the workflow run whose gate made it: runs overlap on the one runner.
        self.run = os.environ["GITHUB_RUN_ID"]
        if not re.fullmatch(r"[0-9]+", self.run):
            raise ValueError("GITHUB_RUN_ID is not a run's number")
        self.state = Path(config["execution"]["state_dir"])
        self.work = Path(config["execution"]["work_dir"])
        self.limits = config["limits"]
        self.ranges = config["request"]
        self._safe = None

    # Records.

    def load(self, issue):
        path = self.state / "requests" / f"{int(issue)}.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def records(self):
        paths = sorted((self.state / "requests").glob("*.json"), key=lambda path: int(path.stem))
        return [json.loads(path.read_text()) for path in paths]

    def save(self, record, bump=True):
        """`bump`: the change is one the agent's answer must have seen (the answer's `rev`)."""
        if bump:
            record["rev"] += 1
        directory = self.state / "requests"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{record['issue']}.tmp"
        temporary.write_text(json.dumps(record, indent=1))
        os.replace(temporary, directory / f"{record['issue']}.json")

    @property
    def safe(self):
        if self._safe is None:
            self._safe = Safe(self.config)
        return self._safe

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
            record = {"issue": number, "rev": 0, **fresh, "batches": [], "batches_base": 0, "comment": None}
            record["todo"] = ["new"]
        elif record.get("closed_at") or sha != record["frozen"]["sha256"]:
            # A member labeled the edited issue again: its text is the request now, read anew. What ran
            # stays, as the targets' attempts; a batch still running is harvested under the new plan.
            record.update(fresh, batches_base=len(record["batches"]))
            record["todo"] = ["replaced"]
        elif record["status"] == "needs-owner":
            # The owner's answer to a question is to label the issue again: the request goes on.
            record.update(status="queued", alert=None, unanswered=0, batches_base=len(record["batches"]))
            record["todo"] = sorted({*record["todo"], "resumed"})
        else:
            return {"issue": number, "frozen": False, "why": "the request is already frozen from this text"}
        self.save(record)
        return {"issue": number, "frozen": True, "why": record["todo"]}

    def stop(self, event):
        record = self.load(event["issue"]["number"])
        if record is None or record.get("stopped_at") or record.get("closed_at"):
            return {"stopped": False}
        record["stopped_at"] = stamp()
        record["todo"] = sorted({*record["todo"], "stopping"})
        self.save(record)
        return {"stopped": True}

    # Batches.

    @staticmethod
    def live(record):
        return [batch for batch in record["batches"] if not batch.get("deleted_at")]

    def batches_left(self, record):
        asked = record["limits"].get("max_batches", self.ranges["max_batches"]["default"])
        return max(0, int(asked) - (len(record["batches"]) - record["batches_base"]))

    def end(self, record, batch, why):
        """The batch is over: its workload is deleted, and what did not return a result failed for `why`."""
        batch["ended_at"] = batch.get("ended_at") or stamp()
        try:
            self.safe.delete(batch["name"])
        except Exception as error:  # The next observe deletes it again: a workload left alive holds a node.
            batch["delete_error"] = clipped(str(error), 300)
            return
        batch.pop("delete_error", None)
        batch["deleted_at"] = stamp()
        for campaign in batch["campaigns"]:
            if not campaign.get("stage") and not campaign.get("outcome"):
                campaign.update(outcome="infra-failed", summary=why)

    def collect(self, record, batch):
        """What the ended batch returned, each campaign's stage, and the outcomes a script can tell."""
        directory = self.work / str(record["issue"]) / batch["name"]
        shutil.rmtree(directory, ignore_errors=True)
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            batch["sha256"] = self.safe.collect(batch["name"], directory)["sha256"]
        except Exception as error:
            return f"nothing was returned: {clipped(str(error), 200)}"
        stage = None
        if (directory / "batch.json").is_file():
            stage = json.loads((directory / "batch.json").read_text()).get("stage")
        batch["stage"] = stage
        if stage != "campaigns":
            return "the batch's bootstrap failed" if stage == "bootstrap" else "the batch started no campaign"
        import yaml

        front = yaml.safe_load(WORKFLOW.read_text().split("---")[1])
        allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
        for campaign in batch["campaigns"]:
            path = directory / campaign["id"] / "result.json"
            try:
                result = json.loads(path.read_text())
                campaign["stage"], files = str(result["stage"]), list(result.get("changed_files") or [])
            except (OSError, ValueError, KeyError):
                continue
            campaign["result"] = path.relative_to(self.work).as_posix()
            outside = [file for file in files if not any(fnmatch.fnmatch(file, glob) for glob in allowed)]
            if campaign["stage"] == "started":
                campaign.update(outcome="prepare-failed", summary="forge_task prepare failed")
            elif campaign["stage"] == "prepare":
                campaign.update(outcome="infra-failed", summary="the loop did not start")
            elif outside:
                campaign.update(
                    outcome="rejected", summary=f"changes {outside[0]}, outside the workflow's allowed-files"
                )
            elif campaign["stage"] == "finalize":
                campaign.update(outcome="rejected", summary="the batch's own checks failed")
        return "its result did not come back"

    def observe_batch(self, record, batch):
        """True when the batch changed."""
        if batch.get("ended_at"):  # Its delete failed last time.
            self.end(record, batch, "the batch ended")
            return bool(batch.get("deleted_at"))
        status, _ = self.safe.status(batch["name"])
        # Shown in the progress comment: why a batch still waits is SaFE's to say.
        batch["phase"] = clipped(" ".join(filter(None, [status["phase"], status.get("message")])), 200)
        deadline = datetime.fromisoformat(batch["submitted_at"]) + timedelta(
            minutes=batch["timeout_minutes"] + self.safe.queue_minutes + 15
        )
        if record.get("stopped_at"):
            why = "the request was stopped"
        elif status["phase"] == "absent":
            why = "the workload is gone"
        elif "exit_code" in status:
            why = self.collect(record, batch)
        elif "error" in status:
            why = f"the pod failed: {clipped(status['error'], 200)}"
        elif status["phase"] in ("Stopped", "Failed", "Succeeded"):  # Ended with no marker: waiting cannot help.
            why = f"SaFE ended the workload: {batch['phase']}"
        elif now() > deadline:
            why = "the workload outlived its time limit"
        else:
            if status["phase"] == "Running" and not batch.get("started_at"):
                batch["started_at"] = stamp()
                return True
            return False
        self.end(record, batch, why)
        if not batch.get("deleted_at"):
            return True
        if record.get("stopped_at"):
            return True
        if not any(campaign.get("stage") in RAN for campaign in batch["campaigns"]):
            # Nothing reached its loop: the environment, not the targets. Another batch would fail alike.
            record["status"] = "needs-owner"
            record["alert"] = (
                f"Batch `{batch['name']}` started no optimization loop ({why}). Nothing more is submitted "
                "until a member labels the issue `shepherd` again.\n\n" + self.failure_log(record, batch)
            )
        elif any(not campaign.get("outcome") for campaign in batch["campaigns"]):
            record["todo"] = sorted({*record["todo"], "results"})
        if record["status"] != "needs-owner" and "results" not in record["todo"]:
            record["todo"] = sorted({*record["todo"], "ready"})
        return True

    def failure_log(self, record, batch):
        directory = self.work / str(record["issue"]) / batch["name"]
        logs = [directory / "bootstrap.log_tail.txt", *sorted(directory.glob("*/log_tail.txt"))]
        for log in logs:
            if log.is_file():
                text = log.read_text(errors="replace")[-1500:].replace("```", "'''")
                return f"End of `{log.relative_to(directory)}`:\n```\n{text}\n```"
        return ""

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
                    if asked and not campaign.get("reasked") and not campaign.get("outcome"):
                        if now() > datetime.fromisoformat(asked) + timedelta(hours=1):
                            # The pull request the agent asked for never appeared: it is asked once more.
                            campaign["reasked"] = True
                            record["todo"] = sorted({*record["todo"], "results"})
                            changed = True
                    continue
                if campaign.get("pr") != pull["number"]:
                    campaign.update(pr=pull["number"], pr_url=pull["url"])
                    campaign["outcome"] = campaign.get("proposed") or "delivered"
                    if label:
                        gh("pr", "edit", str(pull["number"]), "--repo", self.repository, "--add-label", label)
                    changed = True
                before = campaign.get("pr_state")
                if before != pull["state"]:
                    campaign["pr_state"] = pull["state"]
                    if before and not record.get("closed_at"):
                        record["todo"] = sorted({*record["todo"], "pr-changed"})
                    changed = True
                # Shown, never decided on: not a change the agent must have seen.
                campaign.update(pr_draft=pull["isDraft"], pr_checks=pull["checks"])
        return changed

    def observe(self, main_sha):
        records = [record for record in self.records() if not record.get("closed_at")]
        pulls = self.pull_requests() if any(record["batches"] for record in records) else {}
        tree = None
        for record in records:
            changed = False
            for batch in self.live(record):
                changed |= self.observe_batch(record, batch)
            changed |= self.observe_pulls(record, pulls)
            if record["status"] == "idle" and not record["todo"]:
                # An idle request has nothing left to do on this main: it wakes when the schemas change.
                tree = tree or gh(
                    "api", f"repos/{self.repository}/contents/aklr/plugins/aiter?ref={main_sha}",
                    "--jq", '.[] | select(.name == "provider") | .sha',
                ).strip()  # fmt: skip
                if record.get("idle_tree") not in (None, tree):
                    record["todo"], changed = ["ready"], True
                record["idle_tree"] = tree
            if record["todo"]:
                record["unanswered"] = record.get("unanswered", 0) + 1
                if record["unanswered"] > UNANSWERED:
                    record.update(status="needs-owner", todo=[], unanswered=0)
                    record["alert"] = (
                        f"The agent left this request unanswered {UNANSWERED} times; see the workflow's "
                        "runs. Label the issue `shepherd` again to retry."
                    )
                    changed = True
            self.refresh(record)
            self.save(record, bump=changed)
        due = [record for record in records if record["todo"]]
        self.write_inbox(main_sha, due)
        # What `dispatch` checks this run's answers against: the commit and the requests the agent was given,
        # not ones it names.
        passes = self.state / "passes"
        passes.mkdir(exist_ok=True)
        (passes / f"{self.run}.json").write_text(
            json.dumps({"main_sha": main_sha, "issues": [record["issue"] for record in due]})
        )
        oldest = (datetime.now(timezone.utc) - KEPT).timestamp()
        for kept in (passes, self.work / "inbox"):
            for old in kept.iterdir():
                if old.stat().st_mtime < oldest:
                    shutil.rmtree(old) if old.is_dir() else old.unlink()
        phases = {batch["name"]: batch.get("phase") for record in records for batch in self.live(record)}
        return {
            "due": bool(due),
            "requests": {record["issue"]: record["todo"] for record in due},
            "live": phases,
        }

    def refresh(self, record):
        """The status the facts force; the rest of it is the agent's proposal or a breaker's."""
        if record.get("closed_at"):
            record["status"] = "done"
        elif self.live(record) and record["status"] in ("queued", "idle"):
            record["status"] = "running"
        elif not self.live(record) and record["status"] == "running":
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

    def write_inbox(self, main_sha, due):
        requests = []
        for record in due:
            batches = [
                {
                    "name": batch["name"],
                    "state": "ended" if batch.get("deleted_at") else "live",
                    "campaigns": [
                        {
                            key: campaign.get(key)
                            for key in ("id", "stage", "outcome", "proposed", "result", "pr", "pr_state")
                        }
                        | {"target": campaign["spec"]["target"]}
                        for campaign in batch["campaigns"]
                    ],
                }
                for batch in record["batches"]
            ]
            requests.append(
                {
                    "issue": record["issue"],
                    "rev": record["rev"],
                    "why": record["todo"],
                    "status": record["status"],
                    "stopped": bool(record.get("stopped_at")),
                    "text": record["frozen"]["text"],
                    "limits": record["limits"],
                    "plan": record["plan"],
                    # What the last answer asked for and did not get, or why it could not be read.
                    "refused": record.get("refused") or [],
                    "batches": batches,
                    "batches_left": 0 if self.live(record) else self.batches_left(record),
                }
            )
        inbox = {
            "main_sha": main_sha,
            "mode": self.config["mode"],
            "limits": {**self.limits, "request": self.ranges},
            "attempts": self.attempts(),
            "requests": requests,
        }
        # One folder the workflow hands to the agent whole: the inbox, and what the batches of the requests
        # in it returned, at the paths the inbox gives.
        box = self.work / "inbox" / self.run
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir(parents=True)
        for record in due:
            returned = self.work / str(record["issue"])
            if returned.is_dir():
                # As they are: a link is never followed here, in a job that holds a key.
                shutil.copytree(returned, box / returned.name, symlinks=True)
        (box / "inbox.json").write_text(json.dumps(inbox, indent=1))

    # The agent's answer.

    def spec(self, given, record, main_sha):
        """The campaign's spec as the batch gets it: only known fields, each within the policy."""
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

    def submit(self, record, asked, main_sha):
        """Submits the batch the answer asks for; raises ValueError with why not."""
        if self.config["mode"] != "run":
            raise ValueError(f"the policy's mode is {self.config['mode']}: no batch is submitted")
        if record.get("stopped_at") or record["status"] in ("needs-owner", "done"):
            raise ValueError(f"the request is {record['status']}")
        if self.live(record):
            raise ValueError("the request has a batch running")
        if self.batches_left(record) < 1:
            raise ValueError("the request has used its batches")
        records = self.records()
        if sum(len(self.live(other)) for other in records) >= self.limits["max_running_batches"]:
            raise ValueError(f"{self.limits['max_running_batches']} batches are running already")
        campaigns = asked.get("campaigns")
        if not isinstance(campaigns, list) or not 0 < len(campaigns) <= self.limits["campaigns_per_batch"]:
            raise ValueError(f"a batch holds 1 to {self.limits['campaigns_per_batch']} campaigns")
        opened = sum(
            campaign.get("pr_state") == "OPEN"
            for other in records
            for batch in other["batches"]
            for campaign in batch["campaigns"]
        )
        if opened + len(campaigns) > self.limits["max_open_prs"]:
            raise ValueError(
                f"{opened} shepherd pull requests are open; the limit is {self.limits['max_open_prs']}"
            )
        number = len(record["batches"]) + 1
        name = f"shp-{record['issue']}-b{number}"
        specs = [self.spec(given, record, main_sha) for given in campaigns]
        if len({json.dumps(spec["target"], sort_keys=True) for spec in specs}) != len(specs):
            raise ValueError("a batch runs a target once")
        specs = [
            {"id": f"{record['issue']}-b{number}-c{card}", "card": card, **spec}
            for card, spec in enumerate(specs)
        ]
        files = sorted(path for path in WORKER.parent.iterdir() if path.is_file())
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
        runtime, queue = self.config["execution"]["runtime"], self.safe.queue_minutes
        minutes = int(
            min(self.limits["batch_hours"] * 60, max(spec["loop_hours"] for spec in specs) * 60 + 240)
        )
        key, base_url, model = (
            os.environ["SHEPHERD_LLM_API_KEY"],
            os.environ["SHEPHERD_LLM_BASE_URL"],
            specs[0]["model"],
        )
        if not key.strip():
            raise ValueError("SHEPHERD_LLM_API_KEY is empty")
        env = {
            "MAIN_SHA": main_sha,
            "HYPERLOOM_SHA": runtime["hyperloom_sha"],
            "CLAUDE_VERSION": runtime["claude_version"],
            "EFFORT": runtime["effort"],
            "SAFE_DEADLINE": str(int(now().timestamp()) + (minutes + queue) * 60),
            "ANTHROPIC_API_KEY": key,
            "ANTHROPIC_BASE_URL": base_url,
            # The gateway reads its key from this header.
            "ANTHROPIC_CUSTOM_HEADERS": f"Ocp-Apim-Subscription-Key: {key}",
            "ANTHROPIC_SMALL_FAST_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        }
        batch = {
            "name": name,
            "worker_sha256": digest.hexdigest(),
            "main_sha": main_sha,
            "submitted_at": stamp(),
            "timeout_minutes": minutes,
            "campaigns": [{"id": spec["id"], "spec": spec} for spec in specs],
        }
        # The record first: a batch SaFE never got is observed as gone, one the record lacks would run unseen.
        record["batches"].append(batch)
        self.save(record)
        with tempfile.TemporaryDirectory() as inputs:
            for path in files:
                shutil.copy(path, inputs)
            (Path(inputs) / "specs.json").write_text(json.dumps(specs))
            try:
                self.safe.submit(name, WORKER.read_bytes(), minutes, env, inputs)
            except Exception as error:
                batch.update(ended_at=stamp(), deleted_at=stamp())
                for campaign in batch["campaigns"]:
                    campaign.update(outcome="infra-failed", summary="the batch was not submitted")
                why = f"SaFE did not take the batch: {clipped(str(error), 600)}"
                # Another submit would be refused alike: the owner fixes the cause, then labels again.
                record["status"] = "needs-owner"
                record["alert"] = (
                    f"Batch `{name}` was not submitted. {why}\n\nNothing more is submitted until a member "
                    "labels the issue `shepherd` again."
                )
                raise ValueError(why) from None
        return name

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
        status = given.get("status")
        if status in ("idle", "needs-owner", "queued"):
            record["status"] = status
            record["idle_tree"] = None
        elif status == "done" or record.get("stopped_at"):
            if self.live(record):
                refused.append("done: a batch is still running")
            else:
                record.update(status="done", closed_at=stamp())
        elif status is not None:
            refused.append(f"status {status!r} is not the agent's to set")
        asked = given.get("batch")
        if asked is not None:
            try:
                if not isinstance(asked, dict):
                    raise ValueError("a batch is an object")
                self.submit(record, asked, main_sha)
            except ValueError as error:
                refused.append(f"batch: {error}")
        # Two batches in a row that delivered nothing: more of the same is not worth a node unasked.
        recent = [batch for batch in record["batches"][record["batches_base"] :] if batch.get("deleted_at")][
            -2:
        ]
        settled = all(c.get("outcome") or c.get("proposed") for batch in recent for c in batch["campaigns"])
        if len(recent) == 2 and settled and not self.live(record) and record["status"] == "queued":
            if not any(
                c.get("outcome") in DELIVERED or c.get("proposed") for b in recent for c in b["campaigns"]
            ):
                record["status"] = "needs-owner"
                record["alert"] = (
                    "The last two batches delivered nothing. Label the issue `shepherd` again to go on."
                )
        record["refused"] = refused
        record["todo"], record["unanswered"] = [], 0
        self.refresh(record)
        self.save(record)
        return refused

    def dispatch(self, answers):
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
                end = datetime.fromisoformat(batch["deleted_at"]) if batch.get("deleted_at") else now()
                minutes += (end - datetime.fromisoformat(batch["started_at"])).total_seconds() / 60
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
    for name in ("freeze", "stop", "observe", "dispatch", "progress"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name in ("freeze", "stop"):
            command.add_argument("--event", required=True, help="the `issues` event payload")
            command.add_argument(
                "--members", required=True, help="file holding the members' logins as a JSON list"
            )
        if name == "observe":
            command.add_argument("--main-sha", required=True, help="the base branch's commit of this pass")
        if name == "dispatch":
            command.add_argument("--answers", required=True, help="gh-aw's agent output ($GH_AW_AGENT_OUTPUT)")
    args = parser.parse_args(argv)
    try:
        import yaml

        with open(args.config, encoding="utf-8") as stream:
            shepherd = Shepherd(yaml.safe_load(stream))
        if args.command in ("freeze", "stop"):
            event = json.loads(Path(args.event).read_text())
            if event["repository"]["full_name"] != shepherd.repository:
                raise ValueError(
                    f"the event is of {event['repository']['full_name']}, not {shepherd.repository}"
                )
            members = json.loads(Path(args.members).read_text())
            if not isinstance(members, list):
                raise ValueError("--members holds a JSON list of logins")
            for role, who in (
                ("caused the event", event["sender"]),
                ("wrote the issue", event["issue"]["user"]),
            ):
                if who["login"] not in members:
                    print(
                        json.dumps({"refused": f"{who['login']}, who {role}, is not a member"}),
                        file=sys.stderr,
                    )
                    return 3
        shepherd.state.mkdir(parents=True, exist_ok=True)
        with open(shepherd.state / ".lock", "w") as lock:
            # Gates of different issues overlap: one command at a time on the records.
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command in ("freeze", "stop"):
                result = getattr(shepherd, args.command)(event)
            elif args.command == "progress":
                result = shepherd.progress()
            elif args.command == "dispatch":
                result = shepherd.dispatch(args.answers)
            else:
                if not re.fullmatch(r"[0-9a-f]{40}", args.main_sha):
                    raise ValueError("the base branch's commit is not a SHA")
                result = shepherd.observe(args.main_sha)
        print(json.dumps(result))
    except Exception as exc:  # Whatever fails, the caller reads one line.
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
