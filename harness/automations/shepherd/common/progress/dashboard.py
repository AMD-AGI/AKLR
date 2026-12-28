"""The one comment on an issue or pull request that shows how its request stands.

Three parts are independent of each other: facts.py reads GitHub, a template turns the facts into Markdown, and
`refresh_dashboard` keeps the comment. A scenario that wants to look different subclasses `Dashboard` in a dashboard.py of
its own, names the class `TEMPLATE` there, and overrides only the parts that differ.

Every refresh draws the whole comment anew, without a model, so a lost or repeated notification does no harm.
"""

import argparse
import os
from collections import Counter
from importlib import import_module
from pathlib import Path

from common.dispatch import Request
from common.github import BOT, Repository, as_text, table_lines
from common.progress.facts import read_request

MARKER = "<!-- aklr-shepherd-dashboard -->"
SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"
# GitHub allows 65,536 characters.
MAX_LENGTH = 60_000
# How many finished items a dashboard shows in detail: the most that fits.
DETAIL_LIMITS = (100, 50, 25, 10, 5, 2, 0)
LABELS = {
    "running": "🔄 running",
    "success": "✅ done",
    "unmet": "➖ target not met",
    "interrupted": "⏸️ interrupted",
    "cancelled": "⏹️ cancelled",
    "failure": "❌ failed",
    "refused": "🚫 not started",
}


class Dashboard:
    """The default template. Every part returns Markdown, or "" to be left out."""

    def __init__(self, facts):
        self.facts = facts
        # The newest run of each target, the newest first.
        newest = {}
        for target in reversed(facts.targets):
            newest.setdefault(target.id, target)
        self.targets = list(newest.values())

    def render(self):
        for limit in DETAIL_LIMITS:
            parts = [
                self.headline(),
                self.counts(),
                self.notice(),
                self.running(),
                self.history(limit),
                self.footer(),
            ]
            text = "\n\n".join(filter(None, parts))
            if len(text) <= MAX_LENGTH:
                break
        return text

    # The parts, from top to bottom.

    def headline(self):
        ended = len(self.targets) - len(self.active())
        return f"## {ended} of {len(self.targets)} tasks ended"

    def counts(self):
        labels = Counter(map(self.label, self.targets))
        cells = [(*label.split(" ", 1), count) for label, count in labels.items()]
        return "　".join(f"`{icon} {count}` {text}" for icon, text, count in cells)

    def notice(self):
        """Whether the person has to do something."""
        if self.facts.stop_reason:
            return f"> [!WARNING]\n> **Nothing new starts.** {self.facts.stop_reason}"
        if self.facts.questions:
            lines = [
                f"> **Decision needed: {as_text(question.text)}** [Details]({question.url})"
                for question in self.facts.questions
            ]
            return "\n>\n".join(["> [!IMPORTANT]", *lines, "> Begin your answer with `/shepherd`."])
        if self.facts.ending:
            ending = self.facts.ending
            return f"> [!NOTE]\n> **Request finished: {as_text(ending.text)}** [Conclusion]({ending.url})"
        return f"> [!NOTE]\n> **Nothing for you to do.** {self.next_step()}"

    def running(self):
        rows = [
            {
                "Task": f"{self.label(target).split()[0]} {link(target)}",
                "Why": as_text(target.why),
                "Progress": self.progress(target),
                **self.columns(target),
            }
            for target in self.active()
        ]
        return section("Running", rows)

    def history(self, limit):
        """What has ended, with at most `limit` items in detail."""
        active = self.active()
        return self.ended_targets(
            "Ended tasks", [target for target in self.targets if target not in active], limit
        )

    def footer(self):
        return f"<sub>Updated {self.facts.read_at} UTC</sub>"

    # What the parts are made of.

    def label(self, target):
        """An icon and the state of the target."""
        return LABELS[target.state]

    def active(self):
        """The targets under `running`."""
        return [target for target in self.targets if target.state == "running"]

    def progress(self, target):
        return as_text(target.stage) if target.stage else "queued or preparing"

    def columns(self, target):
        """More cells of the target, by heading: by default those that its script reported."""
        return {as_text(heading): as_text(value) for heading, value in target.columns.items()}

    def next_step(self):
        return (
            "Shepherd decides what follows when a task ends."
            if self.active()
            else "Shepherd decides what follows."
        )

    def ended_targets(self, title, targets, limit):
        rows = [
            {
                "Task": link(target),
                "Result": self.label(target),
                "Reason": as_text(target.reason),
                **self.columns(target),
            }
            for target in targets[:limit]
        ]
        return folded(f"{title} ({len(targets)})", rows, len(targets) - len(rows))


def link(target, text=""):
    return f"[{as_text(text or target.id)}]({target.url})"


def section(title, rows):
    return "\n".join([f"### {title}", "", *table_lines(rows)]) if rows else ""


def folded(title, rows, left_out=0):
    """A table that opens on a click. `title` is HTML."""
    if not rows and not left_out:
        return ""
    lines = table_lines(rows) if rows else []
    lines += ["", f"{left_out} earlier ones are not listed: see Actions."] if left_out else []
    return "\n".join([f"<details><summary><b>{title}</b></summary>", "", *lines, "", "</details>"])


def find_template(facts):
    """The template of the first Worker whose scenario has one. Requests often begin with a Worker of another scenario."""
    for target in facts.targets:
        for workflow in SCENARIOS.glob(f"*/{target.workflow}"):
            if (workflow.parent / "dashboard.py").is_file():
                return import_module(f"scenarios.{workflow.parent.name}.dashboard").TEMPLATE
    return Dashboard


def refresh_dashboard(repository, issue, cache):
    request = Request(repository, issue)
    if not request.runs:
        return
    facts = read_request(request, cache)
    body = f"{MARKER}\n{find_template(facts)(facts).render()}\n"
    for comment in request.comments:
        if comment["user"]["login"] == BOT and comment["body"].startswith(MARKER):
            repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})
            return
    repository.send("POST", f"issues/{issue}/comments", {"body": body})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--cache", required=True, type=Path, help="keeps the facts of finished runs")
    arguments = parser.parse_args()
    refresh_dashboard(Repository(os.environ["GITHUB_REPOSITORY"]), arguments.issue, arguments.cache)


if __name__ == "__main__":
    main()
