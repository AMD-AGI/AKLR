"""A kernel optimization request frozen from a GitHub issue, at `<execution.state_dir>/requests/<issue>.json`.

The issue's text and the schema paths in it are read from the event a member caused,
on an issue a member wrote; the issue is never read again, so editing it changes nothing until a member
labels it again. `candidate.py list` admits what an open request names and selects. One comment on the
issue shows the request's campaigns and becomes its final report. `gh` needs a token that may comment on
issues.

`request.py freeze --config <file> --event <issues event JSON> --members <JSON list of the members' logins>`
freezes the labeled issue's request and prints it (`null` when the issue is empty). An issue that has an
open request keeps it while its text is the same; a changed text replaces the request's text and schemas
and drops its selection.
`request.py stop --config <file> --event <file> --members <file>` stops the closed issue's request:
nothing more is admitted.
Both exit 3, changing nothing, unless who caused the event and who wrote the issue are members.
`request.py select --config <file> --issue <n> --selection <JSON file>` records what the foreman read from
the request's text, in fixed fields: `strategies` (`kernel-less`, `roofline` with `min_gap_us`),
`target_models`, `allowed_ops`, `min_speedup` and `note`.
`request.py admit --config <file> --issue <n> --schema <path>...` adds schemas the foreman resolved from
the request's text, up to `policy.batch_size` in all.
`request.py list --config <file>` prints the open requests.
`request.py progress --config <file> --ledger <state.py show's output>` rewrites each open request's comment.
`request.py close --config <file> --issue <n> --ledger <file> [--listed <candidate.py list's output>]`
writes a stopped request's final report and closes the request.
Exit 2: error.
"""

import argparse
import hashlib
import json
import os
import pwd
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

# <op_dir>/impls/<language>/<name>/<file>.json, as `candidate.py` reads it; no `..` can match.
SCHEMA_PATH = re.compile(r"\baklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json\b")


@dataclass(frozen=True)
class Request:
    issue: int
    schemas: tuple
    by: str
    at: str
    body_sha256: str
    text: str = ""
    dropped: tuple = ()
    comment: int | None = None
    # What the foreman read from the text: see `selected`.
    selection: dict | None = None
    stopped_at: str | None = None
    closed_at: str | None = None

    @classmethod
    def frozen(cls, event, limit):
        """The request in an `issues` event's payload, None when the issue is empty."""
        body = event["issue"].get("body") or ""
        schemas = tuple(dict.fromkeys(SCHEMA_PATH.findall(body)))
        if not body.strip():
            return None
        return cls(
            issue=int(event["issue"]["number"]),
            schemas=schemas[:limit],
            by=event["sender"]["login"],
            at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            body_sha256=hashlib.sha256(body.encode()).hexdigest(),
            text=body,
            dropped=schemas[limit:],
        )

    @staticmethod
    def selected(value):
        """The selection, when it holds only what a request may choose."""

        def names(key):
            names = value.get(key, [])
            if not (isinstance(names, list) and all(isinstance(name, str) and name for name in names)):
                raise ValueError(f"selection {key} is a list of names")

        if not isinstance(value, dict):
            raise ValueError("a selection is an object")
        unknown = value.keys() - {"strategies", "target_models", "allowed_ops", "min_speedup", "note"}
        if unknown:
            raise ValueError(f"a request does not select {sorted(unknown)}")
        strategies = value.get("strategies", [])
        if not isinstance(strategies, list):
            raise ValueError("selection strategies is a list")
        for strategy in strategies:
            fields = {"kernel-less": {"type"}, "roofline": {"type", "min_gap_us"}}.get(
                strategy.get("type") if isinstance(strategy, dict) else None
            )
            if fields is None or strategy.keys() != fields:
                raise ValueError(
                    f"a request's strategy is kernel-less or roofline with min_gap_us, not {strategy}"
                )
            gap = strategy.get("min_gap_us", 1)
            if not isinstance(gap, int | float) or isinstance(gap, bool) or gap <= 0:
                raise ValueError("a roofline strategy's min_gap_us is a positive number")
        names("target_models")
        names("allowed_ops")
        speedup = value.get("min_speedup", 1)
        if not isinstance(speedup, int | float) or isinstance(speedup, bool) or speedup <= 0:
            raise ValueError("selection min_speedup is a positive number")
        if not (isinstance(value.get("note", ""), str) and len(value.get("note", "")) <= 2000):
            raise ValueError("selection note is at most 2000 characters of text")
        return value

    def report(self, campaigns, skipped):
        """The comment: the frozen request and its campaigns, read from the ledger.

        The schemas the issue names come first, then the ones its selection admitted.
        """
        campaigns = [c for c in campaigns if c.get("issue") == self.issue]
        selected = dict.fromkeys(
            c["schema_path"] for c in campaigns if c.get("schema_path") not in self.schemas
        )
        rows = []
        for schema in (*self.schemas, *selected):
            mine = [c for c in campaigns if c.get("schema_path") == schema]
            for campaign in mine:
                regime = campaign.get("regime")
                regime = regime.get("name", "") if isinstance(regime, dict) else regime or ""
                rows.append(
                    f"| `{schema}` {regime} | {campaign['id']} "
                    f"| {campaign.get('outcome') or campaign.get('phase')} "
                    f"| {campaign.get('pr_url', '')} | {campaign.get('summary', '')} |"
                )
            if not mine:
                rows.append(f"| `{schema}` | | {skipped.get(schema, 'no campaign yet')} | | |")
        title = "Final report" if self.closed_at else "Progress"
        notes = [
            f"**shepherd request: {title}.** Frozen from this issue as `{self.by}` labeled it at {self.at}"
        ]
        notes.append(
            f"(text `{self.body_sha256[:12]}`). Later edits have no effect until a member labels the "
            "issue again; closing the issue stops the request."
        )
        if self.selection:
            notes.append(f"Selected: `{json.dumps(self.selection, sort_keys=True)}`.")
        if self.dropped:
            notes.append(f"{len(self.dropped)} more schema paths were over the batch size and dropped.")
        if self.stopped_at:
            notes.append(f"Closed at {self.stopped_at}: stopped, nothing more is admitted.")
        table = ["| Schema | Campaign | State | PR | Result |", "|---|---|---|---|---|", *rows]
        return "\n".join([" ".join(notes), "", *table])


@dataclass(frozen=True)
class RequestBoard:
    """The requests of one repository in a state directory, and their comments on GitHub."""

    repository: str
    state_dir: Path

    def gh(self, *command):
        return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout

    def opened(self):
        """The requests not closed yet, by issue."""
        requests = {}
        for path in sorted(self.state_dir.glob("requests/*.json")):
            value = json.loads(path.read_text())
            if not value.get("closed_at"):
                requests[value["issue"]] = Request(**{**value, "schemas": tuple(value["schemas"])})
        return requests

    def save(self, request, **changes):
        request = Request(**{**asdict(request), **changes})
        directory = self.state_dir / "requests"
        # No parents: the state directory is setup's to make (`state.py init` refuses an existing one).
        directory.mkdir(mode=0o700, exist_ok=True)
        temporary = directory / f".{request.issue}.tmp"
        temporary.write_text(json.dumps(asdict(request)))
        os.replace(temporary, directory / f"{request.issue}.json")
        return request

    def freeze(self, event, limit):
        """The issue's open request, or the one frozen now from the event with its comment; None when it is empty."""
        issue = int(event["issue"]["number"])
        comments = f"repos/{self.repository}/issues/{issue}/comments"
        request, now = self.opened().get(issue), Request.frozen(event, limit)
        if request is None:
            if now is None:
                self.gh("api", comments, "-f", "body=shepherd: this issue is empty; nothing was requested.")
                return None
            # The file comes first: a lost comment only loses the progress display, until the next freeze.
            request = self.save(now)
        elif now is not None and now.body_sha256 != request.body_sha256 and not request.stopped_at:
            # A member labeled the edited issue again: its text is the request now, read anew.
            request = self.save(now, comment=request.comment)
            if request.comment:
                body = f"body={request.report([], {})}"
                self.gh(
                    "api",
                    "-X",
                    "PATCH",
                    f"repos/{self.repository}/issues/comments/{request.comment}",
                    "-f",
                    body,
                )
        if request.comment:
            return request
        created = self.gh("api", comments, "-f", f"body={request.report([], {})}", "--jq", ".id")
        return self.save(request, comment=int(created))

    def publish(self, request, ledger, listed=None):
        """Rewrite the request's comment from the ledger (a file holding `state.py show`'s output)."""
        if not request.comment:
            return
        # A finished campaign's ledger entry is cut down; its archive holds the rest of it.
        campaigns = [
            {**json.loads((self.state_dir / c["archive"]).read_text()), **c} if "archive" in c else c
            for c in json.loads(Path(ledger).read_text())["state"]["campaigns"]
        ]
        skipped = json.loads(Path(listed).read_text())["skipped"] if listed else ()
        reasons = {entry["path"]: entry["reason"] for entry in skipped}
        body = f"body={request.report(campaigns, reasons)}"
        self.gh(
            "api", "-X", "PATCH", f"repos/{self.repository}/issues/comments/{request.comment}", "-f", body
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "select", "admit", "stop", "list", "progress", "close"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name in ("freeze", "stop"):
            command.add_argument("--event", required=True, help="the `issues` event payload")
            command.add_argument(
                "--members", required=True, help="file holding the members' logins as a JSON list"
            )
        if name in ("progress", "close"):
            command.add_argument("--ledger", required=True, help="file holding `state.py show`'s output")
    for name in ("select", "admit", "close"):
        sub.choices[name].add_argument("--issue", required=True, type=int)
    sub.choices["admit"].add_argument("--schema", required=True, nargs="+")
    sub.choices["select"].add_argument("--selection", required=True, help="JSON file, see `request.py -h`")
    sub.choices["close"].add_argument("--listed", help="file holding `candidate.py list`'s output")
    args = parser.parse_args()
    try:
        import yaml

        with open(args.config) as stream:
            config = yaml.safe_load(stream)
        if "USER" not in os.environ:
            os.environ["USER"] = pwd.getpwuid(os.getuid()).pw_name
        board = RequestBoard(
            config["repository"], Path(os.path.expandvars(config["execution"]["state_dir"])).expanduser()
        )
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if args.command in ("freeze", "stop"):
            event = json.loads(Path(args.event).read_text())
            if event["repository"]["full_name"] != board.repository:
                raise ValueError(
                    f"the event is of {event['repository']['full_name']}, not {board.repository}"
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
        if args.command == "freeze":
            request = board.freeze(event, int(config["policy"]["batch_size"]))
            print(json.dumps(request and asdict(request)))
        elif args.command == "select":
            request = board.opened()[args.issue]
            if request.stopped_at:
                raise ValueError("the request is stopped")
            selection = Request.selected(json.loads(Path(args.selection).read_text()))
            print(json.dumps(asdict(board.save(request, selection=selection))))
        elif args.command == "admit":
            request = board.opened()[args.issue]
            wrong = [path for path in args.schema if not SCHEMA_PATH.fullmatch(path)]
            if wrong or request.stopped_at:
                raise ValueError(f"not a schema path: {wrong}" if wrong else "the request is stopped")
            schemas = tuple(dict.fromkeys([*request.schemas, *args.schema]))
            limit = int(config["policy"]["batch_size"])
            request = board.save(
                request,
                schemas=schemas[:limit],
                dropped=tuple(dict.fromkeys([*request.dropped, *schemas[limit:]])),
            )
            print(json.dumps(asdict(request)))
        elif args.command == "stop":
            request = board.opened().get(int(event["issue"]["number"]))
            if request and not request.stopped_at:
                board.save(request, stopped_at=now)
        elif args.command == "list":
            print(json.dumps([asdict(request) for request in board.opened().values()]))
        elif args.command == "progress":
            for request in board.opened().values():
                board.publish(request, args.ledger)
        else:
            # shortcut: a crash between the report and the file repeats both next time; they are idempotent.
            request = board.opened()[args.issue]
            if not request.stopped_at:
                raise ValueError("only a stopped request closes: a member closes its issue first")
            request = Request(**{**asdict(request), "closed_at": now})
            board.publish(request, args.ledger, args.listed)
            board.save(request)
    except Exception as exc:  # Whatever fails, the caller reads one line and treats the request as unknown.
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
