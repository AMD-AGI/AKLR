"""The shepherd's Primus-SaFE configuration, read from
harness/automations/shepherd/workflows/shared/safe-mcp.md: the origin of SaFE's API, from the url its
frontmatter gives the primus-safe MCP server, and the pods' resources, the json block of its section
"Resource configuration".

The resources are read with the standard library alone; safe_origin imports PyYAML when it is called.
"""

import json
import re
import urllib.parse
from pathlib import Path

JSON_BLOCK_PATTERN = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Resource configuration"
RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
URL = re.compile(r"[A-Za-z0-9._~:/%-]+")


def json_block(path, section=None):
    """The first json block of the page, or of its section."""
    page = Path(path).read_text(encoding="utf-8")
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    found = JSON_BLOCK_PATTERN.search(page)
    if not found:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(found.group(1))


def frontmatter(path):
    """The page's frontmatter, between its first line `---` and the next."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        return None
    return "\n".join(lines[1 : lines.index("---", 1)])


def safe_origin(path):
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
    head = frontmatter(path)
    if head is None:
        raise ValueError(f"{where}: the page has no frontmatter")
    try:
        data = yaml.load(head, Loader=StrictFrontmatterLoader)  # noqa: S506 - a SafeLoader
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{where}: the frontmatter is not plain YAML: {type(exc).__name__}") from None
    servers = data.get("mcp-servers") if isinstance(data, dict) else None
    server = servers.get("primus-safe") if isinstance(servers, dict) else None
    url = server.get("url") if isinstance(server, dict) else None
    if not isinstance(url, str):
        raise ValueError(f"{where}: no such string")
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    plain = URL.fullmatch(url) and HOST.fullmatch(host)
    if not plain or parts.scheme != "https" or parts.netloc.lower() != host:
        raise ValueError(f"{where} is not a plain https://<host>/<path>")
    return f"https://{host}"


def read_resources(path):
    """The page's resource configuration, with `url` the origin of Primus-SaFE's API."""
    url = safe_origin(path)
    resources = json_block(path, SECTION)
    if not isinstance(resources, dict) or "url" in resources:
        raise ValueError(f"{path}: {SECTION} is not an object without a url")
    return {**resources, "url": url}
