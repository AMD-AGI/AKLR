import json
import math
import re
import urllib.parse
from pathlib import Path

JSON_BLOCK_PATTERN = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Resource configuration"
RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
SCALED_RESOURCE_FIELDS = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi")
RESOURCE_CONFIG_KEYS = ("max_concurrent", "allowed_workspaces", "defaults", "limits")
HOST_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
URL_PATTERN = re.compile(r"[A-Za-z0-9._~:/%-]+")
WORKLOAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
REPO_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")


class ResourceRequestError(Exception):
    pass


def workload_name(run_id, attempt):
    return f"shepherd-{run_id}-{attempt}"


def workload_id(repo_id, run_id, attempt):
    return f"shepherd-{repo_id}-{run_id}-{attempt}"


def build_pod_url(safe_origin, workload_id):
    return f"{safe_origin}/training/detail?id={workload_id}"


def is_strict_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def read_json_block(path, section=None):
    return parse_json_block(Path(path).read_text(encoding="utf-8"), section, path)


def parse_json_block(page, section, path="playbook"):
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    match = JSON_BLOCK_PATTERN.search(page)
    if not match:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(match.group(1))


def parse_integer(value):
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
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        return None
    return "\n".join(lines[1 : lines.index("---", 1)])


def read_safe_origin(path):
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
        data = yaml.load(frontmatter_text, Loader=StrictFrontmatterLoader)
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
    url = read_safe_origin(path)
    resources = read_json_block(path, SECTION)
    if not isinstance(resources, dict) or "url" in resources:
        raise ValueError(f"{path}: {SECTION} is not an object without a url")
    return {**resources, "url": url}


def read_config(path):
    resources = read_resources(path)
    wrong = []
    extra = sorted(set(resources) - {*RESOURCE_CONFIG_KEYS, "url"})
    if extra:
        wrong.append(f"{SECTION} has keys it should not: {', '.join(extra)}")
    max_concurrent = resources.get("max_concurrent")
    if not is_strict_integer(max_concurrent) or max_concurrent < 1:
        wrong.append("max_concurrent is not a whole number of at least 1")
    workspaces = resources.get("allowed_workspaces")
    if not isinstance(workspaces, list) or not workspaces:
        wrong.append("allowed_workspaces is not a list of workspaces")
    elif not all(isinstance(workspace, str) and workspace for workspace in workspaces):
        wrong.append("allowed_workspaces is not a list of workspaces")
    defaults, limits = resources.get("defaults"), resources.get("limits")
    if not isinstance(defaults, dict) or not isinstance(limits, dict):
        wrong.append("defaults or limits is not an object")
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    for section_name, section_values in (("defaults", defaults), ("limits", limits)):
        extra = sorted(set(section_values) - set(RESOURCE_FIELDS))
        if extra:
            wrong.append(f"{section_name} has keys it should not: {', '.join(extra)}")
    for field in RESOURCE_FIELDS:
        bounds = limits.get(field)
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else (None, None)
        if not (is_strict_integer(low) and is_strict_integer(high)) or low > high:
            wrong.append(f"limits.{field} is not {{min, max}} of whole numbers")
            continue
        value = defaults.get(field)
        if not is_strict_integer(value) or not low <= value <= high:
            wrong.append(f"defaults.{field} is not a whole number within limits.{field}")
    if wrong:
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    return resources


def parse_positive_gpu_count(value, label="gpus"):
    number = parse_integer(value)
    if number is None or number < 1:
        raise ResourceRequestError(f"{label} {value!r} is not a whole number of at least 1")
    return number


def resolve_resource_sizes(given_inputs, config, gpus=1):
    gpus = parse_positive_gpu_count(gpus, "gpus")
    sizes = {}
    for field in RESOURCE_FIELDS:
        scale = gpus if field in SCALED_RESOURCE_FIELDS else 1
        requested_size = given_inputs.get(field)
        if requested_size is None or requested_size == "":
            requested_size = config["defaults"][field] * scale
        value = parse_integer(requested_size)
        if value is None:
            raise ResourceRequestError(f"{field} {requested_size!r} is not a whole number")
        low, high = config["limits"][field]["min"], config["limits"][field]["max"] * scale
        if not low <= value <= high:
            raise ResourceRequestError(f"{field} {value} is outside limits.{field}, {low} to {high}")
        sizes[field] = value
    return sizes
