"""Read this repository's GitHub REST API with the standard library alone: GITHUB_API_URL (default
https://api.github.com), GITHUB_REPOSITORY and GH_TOKEN. The shepherd's scripts that run with `python3 -I`
import it from their own directory.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request

PER_PAGE = 100
FILTERED_PAGES = 10


class GitHubApiError(RuntimeError):
    """An HTTP call that was answered with an error code."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def get_github_json(path, accept="application/vnd.github+json"):
    """GET a path of this repository's API, whose response is JSON."""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api}/repos/{os.environ['GITHUB_REPOSITORY']}{path}"
    request = urllib.request.Request(url)
    request.add_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    request.add_header("Accept", accept)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        error_preview = error.read().decode(errors="replace")[:500]
        raise GitHubApiError(f"GET {url.split('?')[0]}: {error.code} {error_preview}", error.code) from None


def fetch_paginated_items(path, key, query=None, pages=None):
    """Every item of a paged listing, each once; the total_count GitHub gave with its last page; and
    whether the listing ended, with a short page. It stops there, at as many items as that count, at a
    page with no item not seen before, or after `pages` pages."""
    found, seen, total, page = [], set(), None, 1
    while pages is None or page <= pages:
        query_string = urllib.parse.urlencode({**(query or {}), "per_page": PER_PAGE, "page": page})
        response = get_github_json(f"{path}?{query_string}")
        items, total = response[key], response.get("total_count", total)
        # An item created while paging pushes an earlier one onto the next page.
        fresh = [item for item in items if item["id"] not in seen]
        seen.update(item["id"] for item in fresh)
        found += fresh
        if len(items) < PER_PAGE:
            return found, total, True
        if not fresh or (isinstance(total, int) and len(found) >= total):
            break
        page += 1
    return found, total, False
