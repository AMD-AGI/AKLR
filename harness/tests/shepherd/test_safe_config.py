import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
RESOURCES = {"max_concurrent": 1}


@pytest.fixture
def safe_config():
    spec = importlib.util.spec_from_file_location("safe_config_yaml_under_test", SCRIPTS / "safe/config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def a_page(tmp_path, frontmatter):
    path = tmp_path / "safe-mcp.md"
    block = json.dumps(RESOURCES)
    path.write_text(f"{frontmatter}\nPrimus-SaFE.\n\n## Resource configuration\n\n```json\n{block}\n```\n")
    return path


def test_the_pods_sizes_are_the_five_the_configuration_bounds(safe_config):
    assert safe_config.RESOURCE_FIELDS == (
        "cpu",
        "memory_gi",
        "shared_memory_gi",
        "ephemeral_storage_gi",
        "timeout_minutes",
    )


@pytest.mark.parametrize(
    "frontmatter",
    [
        "---\nmcp-servers:\n  primus-safe:\n    type: http\n    url: https://Safe.Example/api/mcp\n---\n",
        "---\nmcp-servers:\n  primus-safe:\n    url: 'https://safe.example/api/mcp'\n---\n",
        '---\nmcp-servers:\n  "primus-safe":\n    url: "https://safe.example/api/mcp"  # the API\n---\n',
        "---\n# SaFE\nmcp-servers:\n  primus-safe:\n    allowed: [workload_list]\n    url: https://safe.example/\n---\n",
        "---\nmcp-servers: {primus-safe: {url: https://safe.example/mcp}}\n---\n",
        "---\nmcp-servers:\n  other:\n    url: https://other.example/\n  primus-safe:\n    url: https://safe.example/\n---\n",
    ],
    ids=["plain", "single-quoted", "double-quoted-comment", "reordered", "flow", "other-server"],
)
def test_origin_is_read_from_any_yaml_spelling(safe_config, tmp_path, frontmatter):
    assert safe_config.safe_origin(a_page(tmp_path, frontmatter)) == "https://safe.example"


SERVER = "mcp-servers:\n  primus-safe:\n    type: http\n"


@pytest.mark.parametrize(
    "frontmatter",
    [
        "",
        f"---\n{SERVER}    url: https://safe.example/mcp\n",
        f"---\n{SERVER}    url: http://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://user:pass@safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example:8443/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp?x=1\n---\n",
        f"---\n{SERVER}    url: https://safe.example\\@evil.example/\n---\n",
        f"---\n{SERVER}    url: 'https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n    url: https://evil.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n  primus-safe:\n    url: https://evil.example/\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\nmcp-servers:\n  primus-safe:\n    url: https://e.x/\n---\n",
        "---\nbase: &s {url: https://evil.example/}\nmcp-servers:\n  primus-safe:\n    <<: *s\n---\n",
        f"---\n{SERVER}    headers:\n      url: https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: ${{{{ secrets.SAFE_URL }}}}\n---\n",
        f"---\n{SERVER}\turl: https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: [https://safe.example/mcp]\n---\n",
        "---\nprimus-safe:\n  url: https://safe.example/mcp\n---\n",
        "---\n- mcp-servers\n---\n",
    ],
    ids=[
        "none",
        "unclosed",
        "http",
        "userinfo",
        "port",
        "query",
        "backslash",
        "open-quote",
        "two-urls",
        "two-servers",
        "two-maps",
        "merge-key",
        "nested-url",
        "expression",
        "tab",
        "list-url",
        "top-level",
        "not-a-map",
    ],
)
def test_frontmatter_without_one_plain_https_url_is_refused(safe_config, tmp_path, frontmatter):
    with pytest.raises(ValueError, match="primus-safe") as refused:
        safe_config.safe_origin(a_page(tmp_path, frontmatter))
    assert "user:pass" not in str(refused.value)


def test_the_resources_are_read_without_pyyaml(tmp_path):
    path = a_page(tmp_path, "")
    code = (
        "import sys; sys.modules['yaml'] = None; sys.path.insert(0, sys.argv[1]); import config as safe_config; "
        "print(safe_config.json_block(sys.argv[2], safe_config.SECTION))"
    )
    process_result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(SCRIPTS / "safe"), str(path)], capture_output=True, text=True
    )
    assert process_result.returncode == 0, process_result.stderr
    assert process_result.stdout.strip() == str(RESOURCES)
