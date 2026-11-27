"""flydsl/flydsl_repo_tests.md, section "2. Where each category lives", line 72 (unmarked, no evidence):
"`tests/python/examples/aot_example.py` ... Its tests run only when the file is named explicitly: the name does not
match `test_*.py`, so the directory `run_tests.sh` passes collects nothing from it"

No FlyDSL checkout is on this machine (only the flydsl 0.5.0 wheel, which carries no tests/), so the content of
aot_example.py (presets, COMPILE_ONLY, --run_kernel) and of the tests/kernels GEMM harnesses (line 75) cannot be read.
The collection relation of line 72 is measured on the installed pytest with a synthetic tree of FlyDSL's layout:
<root>/pyproject.toml, <root>/tests/pytest.ini (python_files = test_*.py, marker large_shape),
tests/python/examples/aot_example.py with a `test_aot_compile` function, tests/kernels/test_k.py with one test.
Each invocation runs `python -m pytest --co -q` from <root> in a subprocess; the value is 1 + the number of tests
collected from aot_example.py (1 = nothing collected; offset so the verdict's percent is defined). No GPU is used.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__02_2_where_each_category_lives", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [72]}

INI = """[pytest]
markers =
    large_shape: big shapes
python_files = test_*.py
addopts = -v --tb=short
"""
RUN_TESTS_DIRS = ["tests/kernels/", "tests/python/examples/"]

# (name, args, number of aot_example tests the statement says are collected)
INVOCATIONS = [
    ("run_tests.sh step 1 dirs, -m not large_shape", [*RUN_TESTS_DIRS, "-m", "not large_shape"], 0),
    ("run_tests.sh step 1 dirs, RUN_TESTS_FULL=1", RUN_TESTS_DIRS, 0),
    ("dir tests/python/examples/", ["tests/python/examples/"], 0),
    ("dir tests/", ["tests/"], 0),
    ("file named explicitly", ["tests/python/examples/aot_example.py"], 1),
    ("node id named explicitly", ["tests/python/examples/aot_example.py::test_aot_compile"], 1),
    ("file named explicitly with -m not large_shape",
     ["tests/python/examples/aot_example.py", "-m", "not large_shape"], 1),
]


def build(root: Path) -> None:
    (root / "tests" / "kernels").mkdir(parents=True)
    (root / "tests" / "python" / "examples").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "flydsl"\nversion = "0.5.0"\n')
    (root / "tests" / "pytest.ini").write_text(INI)
    (root / "tests" / "kernels" / "test_k.py").write_text("def test_k():\n    pass\n")
    (root / "tests" / "python" / "examples" / "aot_example.py").write_text(
        "def test_aot_compile():\n    pass\n\n\nif __name__ == '__main__':\n    test_aot_compile()\n")


def collect(root: Path, args: list[str]) -> tuple[int, int, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    done = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--co", *args],
                          cwd=root, env=env, capture_output=True, text=True, timeout=120)
    out = done.stdout + done.stderr
    aot = len(re.findall(r"aot_example\.py::test_aot_compile|<Function test_aot_compile>", out))
    other = len(re.findall(r"test_k\.py::test_k|<Function test_k>", out))
    cfg = re.search(r"configfile: (\S+)", out)
    return aot, other, cfg.group(1).rstrip(",") if cfg else "none"


def run():
    import pytest as _pytest
    points, seen = [], []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "FlyDSL"
        build(root)
        for name, args, said in INVOCATIONS:
            aot, other, cfg = collect(root, args)
            place = {"op": "pytest_collect", "pytest": _pytest.__version__, "invocation": name,
                     "args": " ".join(args)}
            points.append(kb.value(place, [1.0 + aot],
                                   what=f"1 + tests collected from aot_example.py (test_k.py: {other}, config {cfg})",
                                   claimed=1.0 + said, unit="1+tests", tolerance_pct=1.0,
                                   original=name.startswith("run_tests.sh step 1 dirs, -m"), line=72))
            seen.append(f"{name}: aot {aot}, test_k {other}")
    return {"points": points, "finding": "; ".join(seen)}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p["place"]["invocation"], p.get("median"), p.get("claimed"), p["what"])
