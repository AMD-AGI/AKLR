"""flydsl/flydsl_repo_tests.md, section "1. Environment", line 57 (unmarked, no evidence):
"pytest reads `tests/pytest.ini` (markers, `python_files = test_*.py`, `-v --tb=short`) only when the paths
you pass are under `tests/`, or with `-c tests/pytest.ini`. A bare `pytest` at the repository root takes
`pyproject.toml` as its config instead."

No FlyDSL checkout is on this machine (only the flydsl wheel), so the relation is measured on the installed pytest
with a synthetic tree of FlyDSL's layout: <root>/pyproject.toml, <root>/tests/pytest.ini (markers, python_files,
addopts = -v --tb=short), tests/kernels/test_a.py, tests/unit/test_b.py, scripts/test_c.py. The tree is built
twice: pyproject.toml with a [tool.pytest.ini_options] table, and without any pytest table (FlyDSL v0.3.2's content
is not on this machine). Each invocation is run with `python -m pytest --co` in a subprocess and the config file
pytest names in its header ("configfile: ...") is read, and whether the ini's marker is registered (`--markers`).

Value encoding of "config file": 1 = tests/pytest.ini, 2 = pyproject.toml, 3 = none. No GPU is used.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__01_1_environment", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [57]}

INI = """[pytest]
markers =
    l2_device: needs a GPU
python_files = test_*.py
addopts = -v --tb=short
"""
CODES = {"tests/pytest.ini": 1.0, "pyproject.toml": 2.0, None: 3.0}

# (name, cwd relative to root, args, the config the statement says pytest takes; None = the statement says nothing)
INVOCATIONS = [
    ("file under tests/", ".", ["tests/kernels/test_a.py"], "tests/pytest.ini"),
    ("node id under tests/", ".", ["tests/kernels/test_a.py::test_a"], "tests/pytest.ini"),
    ("dir tests/", ".", ["tests"], "tests/pytest.ini"),
    ("two files under tests/", ".", ["tests/unit/test_b.py", "tests/kernels/test_a.py"], "tests/pytest.ini"),
    ("absolute path under tests/", ".", ["{root}/tests/kernels"], "tests/pytest.ini"),
    ("-c tests/pytest.ini, no path", ".", ["-c", "tests/pytest.ini"], "tests/pytest.ini"),
    ("bare pytest at root", ".", [], "pyproject.toml"),
    ("path . at root", ".", ["."], "pyproject.toml"),
    ("tests/ file plus scripts/ file", ".", ["tests/kernels/test_a.py", "scripts/test_c.py"], "pyproject.toml"),
    ("bare pytest with cwd tests/", "tests", [], None),
    ("--rootdir=. with file under tests/", ".", ["--rootdir=.", "tests/kernels/test_a.py"], None),
]


def build(root: Path, section: bool) -> None:
    (root / "tests" / "kernels").mkdir(parents=True)
    (root / "tests" / "unit").mkdir(parents=True)
    (root / "scripts").mkdir()
    toml = '[project]\nname = "flydsl"\nversion = "0.3.2"\n'
    if section:
        toml += '\n[tool.pytest.ini_options]\nmarkers = ["pyproject_marker: from pyproject.toml"]\n'
    (root / "pyproject.toml").write_text(toml)
    (root / "tests" / "pytest.ini").write_text(INI)
    (root / "tests" / "kernels" / "test_a.py").write_text("def test_a():\n    pass\n")
    (root / "tests" / "unit" / "test_b.py").write_text("def test_b():\n    pass\n")
    (root / "scripts" / "test_c.py").write_text("def test_c():\n    pass\n")


def pytest(root: Path, cwd: str, args: list[str], extra: list[str]) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    args = [a.format(root=root) for a in args]
    done = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *extra, *args],
                          cwd=root / cwd, env=env, capture_output=True, text=True, timeout=120)
    return done.stdout + done.stderr


def configfile(root: Path, out: str):
    found = re.search(r"configfile: (\S+)", out)
    if not found:
        return None
    text = found.group(1).rstrip(",")
    for name in ("tests/pytest.ini", "pytest.ini", "pyproject.toml"):
        if text.endswith(name):
            # pytest prints the path relative to rootdir: "pytest.ini" when rootdir is tests/
            return "tests/pytest.ini" if name.endswith("pytest.ini") else "pyproject.toml"
    return text


def run():
    import pytest as _pytest
    points, seen = [], []
    for section in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "FlyDSL"
            build(root, section)
            for name, cwd, args, said in INVOCATIONS:
                out = pytest(root, cwd, args, ["--co"])
                got = configfile(root, out)
                rootdir = re.search(r"rootdir: (\S+)", out)
                rootdir = rootdir.group(1).rstrip(",").replace(str(root), "<root>") if rootdir else None
                markers = pytest(root, cwd, args, ["--markers"])
                marker = "l2_device" in markers
                pmarker = "pyproject_marker" in markers
                place = {"op": "pytest_config", "pytest": _pytest.__version__,
                         "pyproject_pytest_table": section, "invocation": name, "cwd": cwd,
                         "args": " ".join(args).replace("{root}", "<root>")}
                points.append(kb.value(place, [CODES.get(got, 9.0)],
                                       what=f"config file (1 tests/pytest.ini, 2 pyproject.toml, 3 none); "
                                            f"read: {got}, rootdir {rootdir}, ini marker registered {marker}, "
                                            f"pyproject marker registered {pmarker}",
                                       claimed=None if said is None else CODES[said], unit="code",
                                       tolerance_pct=1.0, original=name in ("file under tests/", "bare pytest at root"),
                                       line=57))
                seen.append(f"{'with' if section else 'no'} table | {name}: {got}")
    return {"points": points,
            "finding": "; ".join(seen)}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"]["pyproject_pytest_table"], p["place"]["invocation"], p["median"], p["claimed"], p["what"])
