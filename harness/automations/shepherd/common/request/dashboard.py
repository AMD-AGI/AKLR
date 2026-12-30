"""The one comment on an issue or pull request that shows how its request stands.

Three parts are independent of each other: facts.py reads GitHub, a page turns the facts into Markdown, and
`refresh_dashboard` keeps the comment. `render` draws the default page. A scenario that wants to look different has a
dashboard.py of its own with a `render(facts)`, which puts its page together from the parts here.

Every refresh draws the whole comment anew, without a model, so a lost or repeated notification does no harm.
"""

import argparse
import os
from collections import Counter
from importlib import import_module
from pathlib import Path

from common.github import BOT, Repository, as_text, table_lines
from common.request.dispatch import Request
from common.request.facts import read_request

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


def render(facts):
    """The default page."""
    targets = newest_targets(facts)
    active = [target for target in targets if target.state == "running"]
    ended = [target for target in targets if target not in active]
    next_step = (
        "Shepherd decides what follows when a task ends." if active else "Shepherd decides what follows."
    )
    running = [
        running_row(target, LABELS[target.state], reported_progress(target), reported_columns(target))
        for target in active
    ]
    history = [ended_row(target, LABELS[target.state], reported_columns(target)) for target in ended]
    return fit(
        lambda limit: [
            f"## {len(ended)} of {len(targets)} tasks ended",
            counts(LABELS[target.state] for target in targets),
            notice(facts, next_step),
            section("Running", running),
            ended_targets("Ended tasks", history, limit),
            footer(facts),
        ]
    )


# What a page is made of. Each returns Markdown, or "" for a part to be left out.


def newest_targets(facts):
    """The newest run of each target, the newest first."""
    newest = {}
    for target in reversed(facts.targets):
        newest.setdefault(target.id, target)
    return list(newest.values())


def fit(draw):
    """The page whose parts `draw(limit)` returns from top to bottom, with as many ended items in detail as fit."""
    for limit in DETAIL_LIMITS:
        text = "\n\n".join(filter(None, draw(limit)))
        if len(text) <= MAX_LENGTH:
            break
    return text


def counts(labels):
    """How many targets have each label: an icon and a state."""
    cells = [(*label.split(" ", 1), count) for label, count in Counter(labels).items()]
    return "　".join(f"`{icon} {count}` {text}" for icon, text, count in cells)


def notice(facts, next_step):
    """Whether the person has to do something."""
    if facts.stop_reason:
        return f"> [!WARNING]\n> **Nothing new starts.** {facts.stop_reason}"
    if facts.questions:
        lines = [
            f"> **Decision needed: {as_text(question.text)}** [Details]({question.url})"
            for question in facts.questions
        ]
        return "\n>\n".join(["> [!IMPORTANT]", *lines, "> Begin your answer with `/shepherd`."])
    if facts.ending:
        ending = facts.ending
        return f"> [!NOTE]\n> **Request finished: {as_text(ending.text)}** [Conclusion]({ending.url})"
    return f"> [!NOTE]\n> **Nothing for you to do.** {next_step}"


def running_row(target, label, progress, columns):
    """The row of a target under `Running`. `columns` are more cells, by heading."""
    return {
        "Task": f"{label.split()[0]} {link(target)}",
        "Why": as_text(target.why),
        "Progress": progress,
        **columns,
    }


def ended_row(target, label, columns):
    return {"Task": link(target), "Result": label, "Reason": as_text(target.reason), **columns}


def reported_progress(target):
    return as_text(target.stage) if target.stage else "queued or preparing"


def reported_columns(target):
    """The cells that the target's script reported."""
    return {as_text(heading): as_text(value) for heading, value in target.columns.items()}


def ended_targets(title, rows, limit):
    """What has ended, with at most `limit` rows in detail."""
    shown = rows[:limit]
    return folded(f"{title} ({len(rows)})", shown, len(rows) - len(shown))


def footer(facts):
    return f"<sub>Updated {facts.read_at} UTC</sub>"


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


def find_page(facts):
    """The page of the first Worker whose scenario has one. Requests often begin with a Worker of another scenario."""
    for target in facts.targets:
        # The workflow <worker>-worker.yml runs the code in workers/<worker> of its scenario.
        for worker in SCENARIOS.glob(f"*/workers/{target.workflow.removesuffix('-worker.yml')}"):
            scenario = worker.parents[1]
            if (scenario / "dashboard.py").is_file():
                return import_module(f"scenarios.{scenario.name}.dashboard").render
    return render


def refresh_dashboard(repository, issue, cache):
    request = Request(repository, issue)
    if not request.runs:
        return
    facts = read_request(request, cache)
    body = f"{MARKER}\n{find_page(facts)(facts)}\n"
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
