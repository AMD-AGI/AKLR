# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Each lint under scripts/lint, run as pre-commit runs it: from a repository root, on a small tree."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LINT = Path(__file__).resolve().parents[1]
HEADER = "# SPDX-License-Identifier: MIT\n"
ENV = """
environment_variables = {
    "AKLR_DISABLE": lambda: os.environ.get("AKLR_DISABLE") or "0",
    "AKLR_TRACE": lambda: os.environ.get("AKLR_TRACE") or "",
}
"""


def lint(script: str, root: Path, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(LINT / script), *arguments],
        cwd=root,
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
    )


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return tree(tmp_path, {"aklr/core/platform/env.py": ENV, "tests/__init__.py": ""})


@pytest.mark.parametrize(
    "source",
    [
        'import os\nvalue = os.environ.get("AKLR_TRACE")\n',
        'import os\nvalue = os.getenv("AKLR_TRACE", "")\n',
        'import os\nvalue = os.environ["AKLR_TRACE"]\n',
        'import os\non = "AKLR_TRACE" in os.environ\n',
        'from os import environ\nvalue = environ.get("AKLR_TRACE")\n',
    ],
    ids=["environ.get", "getenv", "subscript", "in", "from os import environ"],
)
def test_a_declared_variable_read_past_env_is_an_error(repo, source):
    tree(repo, {"aklr/plugins/x.py": source})
    result = lint("check_env_access.py", repo)
    assert result.returncode == 1
    assert "aklr/plugins/x.py:2: AKLR_TRACE" in result.stderr and "env.AKLR_TRACE" in result.stderr


@pytest.mark.parametrize(
    "source",
    [
        'import os\nvalue = os.environ.get("AKLR_NEW_SWITCH")\n',
        '\nNAME = "AKLR_NEW_SWITCH"\n',
        "from aklr.core.platform import env\nvalue = env.AKLR_NEW_SWITCH\n",
    ],
    ids=["environ.get", "a constant", "env attribute"],
)
def test_an_undeclared_variable_is_an_error(repo, source):
    tree(repo, {"aklr/plugins/x.py": source})
    result = lint("check_env_access.py", repo)
    assert result.returncode == 1
    assert "aklr/plugins/x.py:2: AKLR_NEW_SWITCH" in result.stderr and "not declared" in result.stderr


def test_an_undeclared_env_attribute_in_a_test_is_an_error(repo):
    tree(repo, {"tests/test_x.py": "from aklr.core.platform import env\n\nassert env.AKLR_GONE\n"})
    result = lint("check_env_access.py", repo)
    assert result.returncode == 1 and "tests/test_x.py:3: AKLR_GONE" in result.stderr


def test_declared_variables_read_through_env_and_other_projects_variables_pass(repo):
    source = (
        "import os\nfrom aklr.core.platform import env\n"
        'value = env.AKLR_TRACE or os.environ.get("SGLANG_X") or os.environ["HOME"]\n'
        'env.set_env("AKLR_DISABLE", "1")\nmessage = "set AKLR_DISABLE=1 to turn it off"\n'
    )
    tree(repo, {"aklr/plugins/x.py": source, "tests/test_x.py": 'monkeypatch.setenv("AKLR_TRACE", "1")\n'})
    result = lint("check_env_access.py", repo)
    assert (result.returncode, result.stderr) == (0, "")


def test_a_change_to_a_protected_path_is_an_error_naming_the_file_and_the_owners(tmp_path):
    result = lint(
        "check_protected_paths.py", tmp_path, "aklr/core/runtime/dispatch.py", PROTECTED_PATHS_APPROVED=""
    )
    assert result.returncode == 1
    assert "aklr/core/runtime/dispatch.py" in result.stderr and ".github/CODEOWNERS" in result.stderr


def test_an_approved_change_to_a_protected_path_passes(tmp_path):
    result = lint(
        "check_protected_paths.py", tmp_path, "aklr/core/runtime/dispatch.py", PROTECTED_PATHS_APPROVED="1"
    )
    assert (result.returncode, result.stderr) == (0, "")


def test_no_protected_file_passes(tmp_path):
    assert lint("check_protected_paths.py", tmp_path, PROTECTED_PATHS_APPROVED="").returncode == 0


@pytest.mark.parametrize(
    ("files", "error"),
    [
        (
            {"tests/conftest.py": "def helper():\n    return 1\n"},
            "tests/conftest.py:1: helper: a conftest.py holds fixtures and hooks only",
        ),
        (
            {"tests/test_x.py": "import unittest\n\n\nclass TestX(unittest.TestCase):\n    pass\n"},
            "tests/test_x.py:4: TestX: a unittest.TestCase",
        ),
        (
            {"tests/test_x.py": "from unittest import TestCase\n\n\nclass TestX(TestCase):\n    pass\n"},
            "tests/test_x.py:4: TestX: a unittest.TestCase",
        ),
    ],
    ids=["a helper in conftest.py", "unittest.TestCase", "TestCase"],
)
def test_a_layout_rule_broken_is_an_error(tmp_path, files, error):
    repo = tree(tmp_path, {"tests/__init__.py": "", "aklr/__init__.py": "", **files})
    result = lint("check_tests_layout.py", repo)
    assert result.returncode == 1 and error in result.stderr


def test_fixtures_hooks_and_plain_tests_pass_the_layout(tmp_path):
    conftest = (
        "import pytest\n\n\n@pytest.fixture\ndef thing():\n    return 1\n\n\n"
        "def pytest_configure(config):\n    pass\n\n\nclass Fake:\n    pass\n"
    )
    files = {"tests/conftest.py": conftest, "tests/test_x.py": "def test_x(thing):\n    assert thing\n"}
    repo = tree(tmp_path, {"tests/__init__.py": "", "aklr/__init__.py": "", **files})
    result = lint("check_tests_layout.py", repo)
    assert (result.returncode, result.stderr) == (0, "")


SKILL = "---\nname: {name}\ndescription: Use when testing.\n---\n\n# A skill\n\nRead [the notes]({link}).\n"


@pytest.mark.parametrize(
    ("files", "error"),
    [
        (
            {"harness/skills/one/SKILL.md": SKILL.format(name="one", link="notes.md")},
            "harness/skills/one/SKILL.md:8: notes.md: no such file",
        ),
        (
            {"harness/skills/one/SKILL.md": SKILL.format(name="two", link="SKILL.md")},
            "harness/skills/one/SKILL.md: name: two is not its directory, one",
        ),
        (
            {"harness/skills/one/SKILL.md": "# A skill\n"},
            "harness/skills/one/SKILL.md: no frontmatter with a name and a description",
        ),
        ({"harness/skills/one/notes.md": "notes\n"}, "harness/skills/one: no SKILL.md"),
    ],
    ids=["a dead link", "another name", "no frontmatter", "no SKILL.md"],
)
def test_a_broken_skill_is_an_error(tmp_path, files, error):
    result = lint("check_skills.py", tree(tmp_path, files))
    assert result.returncode == 1 and error in result.stderr


def test_a_skill_whose_links_resolve_passes(tmp_path):
    files = {
        "harness/skills/one/SKILL.md": SKILL.format(name="one", link="references/notes.md#part"),
        "harness/skills/one/references/notes.md": "See [the skill](../SKILL.md), <https://example.com> and\n"
        "[a page](https://example.com/a.md), [a section](#part).\n```\n[not a link](gone.md)\n```\n",
    }
    result = lint("check_skills.py", tree(tmp_path, files))
    assert (result.returncode, result.stderr) == (0, "")
