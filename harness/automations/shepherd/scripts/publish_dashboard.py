"""Serialize trusted playbook snapshots into one issue comment."""

import os
import re
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign import dashboard as kernels
from github.api import GitHubClient, fetch_paginated_items

KERNEL = "optimize-and-deliver-kernels"
RENDERERS = {KERNEL: kernels.snapshot}
MARKER = "<!-- shepherd-dashboard -->\n"
LEGACY_MARKER = "<!-- shepherd-kernel-dashboard -->\n"


def events(issue, task, since):
    history = fetch_paginated_items(
        "/actions/workflows/shepherd-dashboard.yml/runs",
        "workflow_runs",
        {"branch": "main", "event": "workflow_dispatch", "created": ">=" + since},
    )[0]
    for event in history:
        match = re.fullmatch(
            rf"dashboard #{issue} (\d+)-(\d+) (\d+) ([\w-]+)(?: ([\w-]+))?", event["display_title"]
        )
        if not match or event["actor"]["login"] != "github-actions[bot]":
            continue
        source, attempt, index = map(int, match.groups()[:3])
        if (match[5] or KERNEL) == task:
            yield source, attempt, index, match[4]


def publish(client, issue, body):
    page = 1
    while True:
        comments = client.request("GET", f"/issues/{issue}/comments?per_page=100&page={page}")
        for comment in comments:
            if comment["user"]["login"] == "github-actions[bot]" and comment["body"].startswith(
                (MARKER, LEGACY_MARKER)
            ):
                if comment["body"] != body:
                    client.request("PATCH", f"/issues/comments/{comment['id']}", {"body": body})
                return
        if len(comments) < 100:
            break
        page += 1
    client.request("POST", f"/issues/{issue}/comments", {"body": body})


def refresh(client, issue, task):
    body = RENDERERS[task](client, issue, partial(events, issue, task))
    if body:
        publish(client, issue, MARKER + body)


if __name__ == "__main__":
    refresh(GitHubClient(), int(os.environ["ISSUE"]), os.environ.get("TASK") or KERNEL)
