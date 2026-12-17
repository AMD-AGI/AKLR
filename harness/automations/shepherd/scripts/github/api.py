import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone

import http_transport

PER_PAGE = 100
FILTERED_PAGES = 10
JSON_ACCEPT = "application/vnd.github+json"
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


class GitHubApiError(RuntimeError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class GitHubClient:
    def __init__(self, environ=None):
        environ = os.environ if environ is None else environ
        missing = [name for name in ("GITHUB_REPOSITORY", "GH_TOKEN") if not environ.get(name)]
        if missing:
            raise ValueError(f"needs {', '.join(missing)}")
        if not REPOSITORY_PATTERN.fullmatch(environ["GITHUB_REPOSITORY"]):
            raise ValueError("GITHUB_REPOSITORY is not <owner>/<repo>")
        self.url = environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
        self.repository = environ["GITHUB_REPOSITORY"]
        self.token = environ["GH_TOKEN"]

    def redact(self, text):
        return text.replace(self.token, "***")

    def request(self, method, path, body=None, accept=JSON_ACCEPT, decode=True):
        url = f"{self.url}/repos/{self.repository}{path}"
        where = http_transport.describe(method, url)
        try:
            status, text = http_transport.send_json(method, url, self.token, body, accept)
        except OSError as error:
            raise GitHubApiError(self.redact(f"{where}: {error}"), None) from None
        if not 200 <= status < 300:
            preview = http_transport.error_preview(text, self.redact)
            raise GitHubApiError(self.redact(f"{where}: {status} {preview}"), status)
        return http_transport.decode_json(where, status, text) if decode else text


def get_github_json(path, accept=JSON_ACCEPT):
    return GitHubClient().request("GET", path, accept=accept)


def fetch_paginated_items(path, key, query=None, pages=None):
    client = GitHubClient()
    found, seen, total, page = [], set(), None, 1
    while pages is None or page <= pages:
        query_string = urllib.parse.urlencode({**(query or {}), "per_page": PER_PAGE, "page": page})
        response = client.request("GET", f"{path}?{query_string}")
        if key is None:
            items = response
        else:
            items, total = response[key], response.get("total_count", total)
        fresh = [item for item in items if item["id"] not in seen]
        seen.update(item["id"] for item in fresh)
        found += fresh
        if len(items) < PER_PAGE:
            return found, total, True
        if not fresh or (isinstance(total, int) and len(found) >= total):
            break
        page += 1
    return found, total, False


def format_github_time(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_items_created(path, key, start, end=None):
    start = start.replace(microsecond=0)
    created = (
        f">={format_github_time(start)}"
        if end is None
        else f"{format_github_time(start)}..{format_github_time(end)}"
    )
    items, total, ended = fetch_paginated_items(path, key, {"created": created}, FILTERED_PAGES)
    if isinstance(total, int) and total > FILTERED_PAGES * PER_PAGE:
        upper = end or datetime.now(timezone.utc).replace(microsecond=0)
        if upper <= start:
            raise RuntimeError(
                f"GitHub counts {total} of {path} created {created}, more than it lists for one second"
            )
        middle = start + (upper - start) // 2
        middle = middle.replace(microsecond=0)
        return fetch_items_created(path, key, start, middle) + fetch_items_created(
            path, key, middle + timedelta(seconds=1), end
        )
    if (len(items) < total) if isinstance(total, int) else not ended:
        raise RuntimeError(f"GitHub listed {len(items)} of the {total} of {path} created {created}")
    return items
