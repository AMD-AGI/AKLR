"""Read the issue status owned by Shepherd."""

import re

from github import run_on_safe

SHEPHERD_WORKFLOW_ID = "shepherd"
REACTION_MARKER = "<!-- gh-aw-comment-type: reaction -->"
COMMENT_PAGE_SIZE = 100
TABLE_CELL_SEPARATOR_PATTERN = re.compile(r"(?<!\\)\|")
TABLE_DELIMITER_CELL_PATTERN = re.compile(r"\s*:?-+:?\s*")
CODE_SPAN_PATTERN = re.compile(r"`([^`]+)`")


class TrackError(Exception):
    pass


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
