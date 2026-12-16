import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import http_transport
from campaign import manager
from github import api, run_on_safe
from github.run_on_safe import RUN_ATTEMPT_PATTERN, RUN_ID_PATTERN
from safe import config as safe_config

SHEPHERD_WORKFLOW_ID = "shepherd"
REACTION_MARKER = "<!-- gh-aw-comment-type: reaction -->"
ISSUE_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
APP_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
COMMENT_PAGE_SIZE = 100
MAX_COMMENT_LENGTH = 65536
TABLE_CELL_SEPARATOR_PATTERN = re.compile(r"(?<!\\)\|")
TABLE_DELIMITER_CELL_PATTERN = re.compile(r"\s*:?-+:?\s*")
CODE_SPAN_PATTERN = re.compile(r"`([^`]+)`")
EMPTY_TRACKS = ("", "—", "-")
RELAUNCHED_STATUSES = ("planned", "reworking")
LIVE_STATUSES = ("planned", "queued", "running")


class TrackError(Exception):
    pass


def require_env_vars(environ, *names):
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"needs {', '.join(missing)}")


def find_progress_comment(client, issue, bot_login):
    marker = f"<!-- gh-aw-workflow-call-id: {client.repository}/{SHEPHERD_WORKFLOW_ID} -->"
    progress_comment, page = None, 1
    while True:
        comments = client.request("GET", f"/issues/{issue}/comments?per_page={COMMENT_PAGE_SIZE}&page={page}")
        if not isinstance(comments, list) or not all(isinstance(comment, dict) for comment in comments):
            raise TrackError(f"GET /issues/{issue}/comments: not a list of comments")
        for comment in comments:
            body, user = comment.get("body"), comment.get("user")
            user = user if isinstance(user, dict) else {}
            if (
                isinstance(body, str)
                and marker in body
                and REACTION_MARKER not in body
                and user.get("login") == bot_login
                and user.get("type") == "Bot"
                and run_on_safe.is_strict_integer(comment.get("id"))
            ):
                progress_comment = comment
        if len(comments) < COMMENT_PAGE_SIZE:
            return progress_comment
        page += 1


def read_pod_record(client, run, attempt, config):
    name = f"safe-workload-{attempt}"
    listing = client.request("GET", f"/actions/runs/{run['id']}/artifacts?name={name}")
    artifacts = listing.get("artifacts") if isinstance(listing, dict) else None
    record = manager.read_workload_record(
        run, int(attempt), artifacts if isinstance(artifacts, list) else [], config["allowed_workspaces"]
    )
    if "schemas" not in record:
        raise TrackError(f"run {run['id']} attempt {attempt} has no valid record of its pod")
    return record


def parse_table_cells(line):
    stripped = line.strip()
    if len(stripped) < 2 or not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return TABLE_CELL_SEPARATOR_PATTERN.split(line[line.index("|") + 1 : line.rindex("|")])


def find_track_rows(lines):
    rows, header, columns = [], None, None
    for index, line in enumerate(lines):
        cells = parse_table_cells(line)
        if cells is None:
            header = columns = None
        elif columns is not None:
            if columns and len(cells) == len(header):
                rows.append((index, cells, *columns))
        elif (
            header is not None
            and len(cells) == len(header)
            and all(TABLE_DELIMITER_CELL_PATTERN.fullmatch(cell) for cell in cells)
        ):
            names = [cell.strip() for cell in header]
            status = names.index("Status") if "Status" in names else None
            columns = (names.index("Track"), status) if "Track" in names else ()
        else:
            header = cells
    return rows


def insert_track_links(body, slug, schemas, links, run_url, legacy_block, live):
    lines = body.split("\n")
    rows_by_schema = {schema: [] for schema in schemas}
    unique_schemas = list(rows_by_schema)
    for row in find_track_rows(lines):
        codes = CODE_SPAN_PATTERN.findall(row[1][0])
        path = codes[0] if codes else None
        tag = next((code for code in codes[1:] if code.startswith("run:")), None)
        named = [
            schema for schema in unique_schemas if path and (schema == path or schema.endswith(f"/{path}"))
        ]
        if len(named) > 1:
            raise TrackError(f"the row of `{path}` names {len(named)} targets of the campaign")
        for schema in named:
            rows_by_schema[schema].append((row, tag))
    edits = []
    for schema, rows in rows_by_schema.items():
        if len(rows) > 1 and any(tag is None for _, tag in rows):
            raise TrackError(f"{schema} begins {len(rows)} rows, some untagged by `run:<slug>`")
        own = [row for row, tag in rows if tag in (None, f"run:{slug}")]
        if len(own) != schemas.count(schema):
            raise TrackError(
                f"the progress comment has {len(own) or 'no'} rows for {schema}, not {schemas.count(schema)}"
            )
        edits.extend((schema, row) for row in own)
    for schema, (index, cells, track, status) in edits:
        state = cells[status].strip() if status is not None else ""
        current = cells[track].strip()
        if not (current in EMPTY_TRACKS or f"({run_url})" in current or state in RELAUNCHED_STATUSES):
            raise TrackError(f"the Track of {schema} is another run's: {current}")
        cells[track] = f" {links} "
        if state in LIVE_STATUSES and LIVE_STATUSES.index(state) < LIVE_STATUSES.index(live):
            cells[status] = cells[status].replace(state, live)
        line = lines[index]
        lines[index] = f"{line[: line.index('|')]}|{'|'.join(cells)}|{line[line.rindex('|') + 1 :]}"
    edited = "\n".join(lines)
    return edited.removesuffix(f"\n\n{legacy_block}")


def publish_track(config_path, environ):
    config = safe_config.read_config(config_path)
    require_env_vars(environ, "ISSUE", "CAMPAIGN_RUN_ID", "CAMPAIGN_ATTEMPT", "APP_SLUG")
    issue, run_id = environ["ISSUE"], environ["CAMPAIGN_RUN_ID"]
    attempt, slug = environ["CAMPAIGN_ATTEMPT"], environ["APP_SLUG"]
    if not ISSUE_PATTERN.fullmatch(issue):
        raise ValueError("ISSUE is not an issue's number")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("CAMPAIGN_RUN_ID or CAMPAIGN_ATTEMPT is not a whole number of at least 1")
    if not APP_SLUG_PATTERN.fullmatch(slug):
        raise ValueError("APP_SLUG is not a GitHub App's slug")
    client = api.GitHubClient(environ)
    run_url = run_on_safe.build_run_url(environ, run_id)
    try:
        comment = find_progress_comment(client, issue, f"{slug}[bot]")
        if comment is None:
            raise TrackError(f"issue {issue} has no progress comment of {slug}[bot]")
        body = comment["body"]
        live, stale, run = run_on_safe.resolve_campaign_state(client, run_id, attempt, issue, f"{slug}[bot]")
        if live is None:
            skipped = {"issue": int(issue), "comment_id": comment["id"], "track": "skipped", "reason": stale}
            print(json.dumps(skipped))
            return 0
        record = read_pod_record(client, run, attempt, config)
        pod_url = safe_config.build_pod_url(config["url"], record["workload_id"])
        links = run_on_safe.format_track_links(run_id, run_url, pod_url)
        line = run_on_safe.format_track_line(run_id, run_url, pod_url)
        legacy_block = f"<!-- aklr-shepherd-track: {run_id}-{attempt} -->\n{line}"
        edited = insert_track_links(
            body, record["slug"], record["schemas"], links, run_url, legacy_block, live
        )
        result = {"issue": int(issue), "comment_id": comment["id"], "track": "present", "execute": live}
        if edited != body:
            if len(edited) > MAX_COMMENT_LENGTH:
                raise TrackError(f"comment {comment['id']} would be longer than {MAX_COMMENT_LENGTH}")
            client.request("PATCH", f"/issues/comments/{comment['id']}", {"body": edited})
            result["track"] = "added"
    except (
        TrackError,
        run_on_safe.RunStateError,
        api.GitHubApiError,
        http_transport.MalformedJsonError,
    ) as error:
        print(client.redact(f"track.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


def signal_track(environ):
    require_env_vars(environ, "ISSUE", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")
    issue, run_id, attempt = environ["ISSUE"], environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"]
    if not ISSUE_PATTERN.fullmatch(issue):
        raise ValueError("ISSUE is not an issue's number")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    client = api.GitHubClient(environ)
    inputs = {"issue": issue, "run_id": run_id, "attempt": attempt}
    try:
        client.request(
            "POST",
            f"/actions/workflows/{run_on_safe.TRACK_WORKFLOW}/dispatches",
            {"ref": "main", "inputs": inputs},
        )
    except (api.GitHubApiError, http_transport.MalformedJsonError) as error:
        print(client.redact(f"track.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps({"dispatched": run_on_safe.TRACK_WORKFLOW, **inputs}))
    return 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(
        description=(
            "Ask run-on-safe-track for a run-on-safe attempt's Track (signal), or put that run's and its pod's"
            " links and state in its targets' rows of the request's comment (publish)."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("signal")
    commands.add_parser("publish").add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return signal_track(environ) if args.command == "signal" else publish_track(args.config, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        message = f"track.py: {type(error).__name__}: {error}"
        token = environ.get("GH_TOKEN")
        print(message.replace(token, "***") if token else message, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
