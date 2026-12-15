"""The shepherd's Primus-SaFE configuration, read from
harness/automations/shepherd/workflows/shared/safe-mcp.md: the origin of SaFE's API, from the url its
frontmatter gives the primus-safe MCP server, and the pods' resources, the json block of its section
"Resource configuration".

The resources are read with the standard library alone; read_safe_origin imports PyYAML when it is called.
"""

import json
import math
import re
import urllib.parse
from pathlib import Path

JSON_BLOCK_PATTERN = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Resource configuration"
RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
HOST_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
URL_PATTERN = re.compile(r"[A-Za-z0-9._~:/%-]+")
WORKLOAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def workload_name(run_id, attempt):
    """The pod of one attempt of a run: the only name provision gives and cleanup deletes."""
    return f"shepherd-{run_id}-{attempt}"


def read_json_block(path, section=None):
    """The first json block of the page, or of its section."""
    page = Path(path).read_text(encoding="utf-8")
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    match = JSON_BLOCK_PATTERN.search(page)
    if not match:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(match.group(1))


def parse_integer(value):
    """A pod's size as an int, given as one or as a float or text that is a whole number; None for anything
    else: a bool, a fraction, NaN or an infinity, empty text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def read_frontmatter(path):
    """The page's frontmatter, between its first line `---` and the next."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        return None
    return "\n".join(lines[1 : lines.index("---", 1)])


def read_safe_origin(path):
    """The https origin of mcp-servers.primus-safe.url in the page's frontmatter."""
    import yaml

    class StrictFrontmatterLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            seen = set()
            for key, _ in node.value:
                name = self.construct_object(key, deep=True)
                if key.tag == "tag:yaml.org,2002:merge" or not isinstance(name, str) or name in seen:
                    raise ValueError(f"the key {name!r} is a merge, not a string or given twice")
                seen.add(name)
            return super().construct_mapping(node, deep)

    where = f"{path}: the frontmatter's mcp-servers.primus-safe.url"
    frontmatter_text = read_frontmatter(path)
    if frontmatter_text is None:
        raise ValueError(f"{where}: the page has no frontmatter")
    try:
        data = yaml.load(frontmatter_text, Loader=StrictFrontmatterLoader)  # noqa: S506 - a SafeLoader
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{where}: the frontmatter is not plain YAML: {type(exc).__name__}") from None
    servers = data.get("mcp-servers") if isinstance(data, dict) else None
    server = servers.get("primus-safe") if isinstance(servers, dict) else None
    url = server.get("url") if isinstance(server, dict) else None
    if not isinstance(url, str):
        raise ValueError(f"{where}: no such string")
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    plain = URL_PATTERN.fullmatch(url) and HOST_PATTERN.fullmatch(host)
    if not plain or parts.scheme != "https" or parts.netloc.lower() != host:
        raise ValueError(f"{where} is not a plain https://<host>/<path>")
    return f"https://{host}"


def read_resources(path):
    """The page's resource configuration, with `url` the origin of Primus-SaFE's API."""
    url = read_safe_origin(path)
    resources = read_json_block(path, SECTION)
    if not isinstance(resources, dict) or "url" in resources:
        raise ValueError(f"{path}: {SECTION} is not an object without a url")
    return {**resources, "url": url}
