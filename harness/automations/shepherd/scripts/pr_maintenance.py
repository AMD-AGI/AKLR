# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack_upgrade import SHEPHERD_APP_LOGIN, UPGRADE_BRANCH_PATTERN, UPGRADE_LABEL

MAINTENANCE_COMMAND = "@aklr-shepherd"
MAINTENANCE_MENTION_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9_.@-]){re.escape(MAINTENANCE_COMMAND)}(?![A-Za-z0-9_-])", re.IGNORECASE
)
POSITIVE_ID_PATTERN = re.compile(r"[1-9][0-9]*")


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def parse_allowed_members(members_json):
    try:
        members = json.loads(members_json)
    except ValueError:
        return []
    if isinstance(members, list) and all(isinstance(login, str) and login for login in members):
        return members
    return []


class PullRequestMaintenance:
    def __init__(self):
        self.repository = os.environ["GITHUB_REPOSITORY"]

    def fetch_eligible_pr(self, pr):
        pull = json.loads(run_gh("api", f"repos/{self.repository}/pulls/{int(pr)}"))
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

    def comment_rejection_reason(self, pull, comment_id, members):
        comment = json.loads(run_gh("api", f"repos/{self.repository}/issues/comments/{int(comment_id)}"))
        author = comment.get("user") or {}
        requested = (
            str(comment.get("id")) == comment_id
            and comment.get("issue_url") == pull["issue_url"]
            and author.get("type") == "User"
            and author.get("login") in members
            and not author["login"].endswith("[bot]")
            and MAINTENANCE_MENTION_PATTERN.search(comment.get("body") or "")
            and comment.get("created_at")
            and comment["created_at"] == comment.get("updated_at")
        )
        if not requested:
            return f"comment {comment_id} is not a member's unedited request on #{pull['number']}"
        return None

    def gate_pull_request(self, pr, actor, members, comment_id=None):
        refused = {"due": False, "pr": None, "head": None}
        if actor != SHEPHERD_APP_LOGIN and actor not in members:
            return {**refused, "reason": f"{actor} is neither {SHEPHERD_APP_LOGIN} nor a member"}
        if not POSITIVE_ID_PATTERN.fullmatch(pr):
            return {**refused, "reason": f"{pr!r} is not a pull request number"}
        pull = self.fetch_eligible_pr(pr)
        if pull is None:
            reason = f"#{pr} is not an open stack upgrade pull request of {SHEPHERD_APP_LOGIN}"
            return {**refused, "reason": reason}
        reason = comment_id and self.comment_rejection_reason(pull, comment_id, members)
        if reason:
            return {**refused, "reason": reason}
        head = pull["head"]["sha"]
        accepted = {"due": True, "pr": pull["number"], "head": head, "reason": f"#{pr} is eligible"}
        return accepted | ({"comment_id": comment_id} if comment_id else {})

    def verify_pr_head(self, pr, head, members, comment_id=None):
        pull = self.fetch_eligible_pr(pr)
        if pull is None:
            raise ValueError(f"#{pr} is no longer an open stack upgrade pull request of {SHEPHERD_APP_LOGIN}")
        if pull["head"]["sha"] != head:
            raise ValueError(f"#{pr} moved from {head} to {pull['head']['sha']}")
        reason = comment_id and self.comment_rejection_reason(pull, comment_id, members)
        if reason:
            raise ValueError(reason)
        return {"pr": pull["number"], "head": head}

    def evaluate_maintenance_request(self, name, event, actor, members, pr=None):
        if name not in ("issue_comment", "workflow_dispatch"):
            raise ValueError(f"the shepherd takes a pull request only by hand or by {MAINTENANCE_COMMAND}")
        if name == "workflow_dispatch" and not pr:
            raise ValueError("a run by hand takes a pull request")
        if os.environ.get("GITHUB_REF") != "refs/heads/main":
            return {"due": False, "why": "a pull request is maintained only from main"}
        actors_to_check = [("started this run", actor)]
        if name == "issue_comment":
            if event["repository"]["full_name"] != self.repository:
                raise ValueError(f"the event is of {event['repository']['full_name']}, not {self.repository}")
            command = (
                event.get("action") == "created"
                and (event.get("issue") or {}).get("pull_request")
                and MAINTENANCE_MENTION_PATTERN.search((event.get("comment") or {}).get("body") or "")
                and event["comment"]["user"].get("type") == "User"
                and not event["comment"]["user"]["login"].endswith("[bot]")
            )
            if not command:
                return {"due": False, "why": "not a pull request maintenance command"}
            pr = str(int(event["issue"]["number"]))
            actors_to_check += [
                ("caused the event", event["sender"]["login"]),
                ("wrote the command", event["comment"]["user"]["login"]),
            ]
        for role, login in actors_to_check:
            if login not in members:
                return {"due": False, "refused": f"{login}, who {role}, is not a member"}
        if self.fetch_eligible_pr(pr) is None:
            return {"due": False, "why": f"#{pr} is not a pull request the shepherd maintains"}
        if name == "issue_comment":
            return {"due": True, "pr": pr, "comment_id": str(int(event["comment"]["id"]))}
        return {"due": True, "pr": pr}


def main(argv=None):
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate-request", "gate-pr", "check-head"):
        command = subcommands.add_parser(name, aliases=["enter"] if name == "evaluate-request" else [])
        command.set_defaults(command=name)
        if name == "evaluate-request":
            command.add_argument("--event", help="the event's payload ($GITHUB_EVENT_PATH)")
            command.add_argument("--event-name", required=True)
        if name in ("evaluate-request", "gate-pr"):
            command.add_argument("--actor", required=True, help="who started the run")
        command.add_argument(
            "--members", required=name != "check-head", default="[]", help="the members' logins, a JSON list"
        )
        command.add_argument("--pr", required=name != "evaluate-request", help="the pull request to maintain")
        if name in ("gate-pr", "check-head"):
            command.add_argument("--comment-id", help="the comment that asked for this maintenance")
        if name == "check-head":
            command.add_argument("--head", required=True, help="the head the run is bound to")
    args = parser.parse_args(argv)
    try:
        maintenance = PullRequestMaintenance()
        if args.command != "gate-pr" and args.pr and not POSITIVE_ID_PATTERN.fullmatch(args.pr):
            raise ValueError("--pr is a pull request's number")
        if getattr(args, "comment_id", None) and not POSITIVE_ID_PATTERN.fullmatch(args.comment_id):
            raise ValueError("--comment-id is a comment's number")
        members = parse_allowed_members(args.members)
        if args.command == "evaluate-request":
            if not members:
                raise ValueError("the variable SHEPHERD_ALLOWED_USERS is not a JSON list of logins")
            event = json.loads(Path(args.event).read_text()) if args.event else {}
            result = maintenance.evaluate_maintenance_request(
                args.event_name, event, args.actor, members, args.pr
            )
        elif args.command == "gate-pr":
            result = maintenance.gate_pull_request(args.pr, args.actor, members, args.comment_id)
        else:
            result = maintenance.verify_pr_head(args.pr, args.head, members, args.comment_id)
        print(json.dumps(result))
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
