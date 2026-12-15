"""validation_job.sh: the commands of each AKLR-CI validation job (a prepare job, a static-validation shard, a GPU
job), in order, with the stand-ins for python3, the CI scripts and AKLR's artifact module recording what ran and
the caches it saw."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
BASE = "b" * 40
BASELINE_AITER = "a" * 40
TESTS = {
    "aiter": "tests/core tests/plugins/aiter",
    "sglang": "tests/plugins/sglang",
    "vllm": "tests/plugins/vllm",
}

# python3 on PATH: records each call, answers the probes and stands in for pip, coverage, aklr validate and
# python -m aklr.core.validation._artifacts.
FAKE_PYTHON = """#!{python}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
recorded = {{name: os.environ.get(name) for name in json.loads(os.environ["FAKE_RECORDED"])}}
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(json.dumps({{"argv": args, "env": recorded}}) + "\\n")

def option(name):
    return args[args.index(name) + 1]

def report(out, code):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conclusion = "passed" if code == 0 else "failed"
    (out / "report.md").write_text(f"## AKLR validation: {{conclusion}}\\n")
    (out / "report.json").write_text(json.dumps({{"head_sha": "c" * 40, "validators": []}}))
    sys.exit(code)

if args[0] == "-m" and args[1] == "coverage" and args[2] == "run":
    junit = next(arg for arg in args if arg.startswith("--junitxml="))
    Path(junit.split("=", 1)[1]).write_text("<testsuite/>")
    sys.exit(int(os.environ.get("FAKE_TESTS_EXIT", "0")))
if args[0] == "-m" and args[1] == "coverage" and args[2] == "combine":
    Path(os.environ["COVERAGE_FILE"]).write_text("coverage")
    sys.exit()
if args[0] == "-m" and args[1] == "aklr":
    report(option("--out"), int(os.environ.get("FAKE_VALIDATE_EXIT", "0")))
if args[:2] == ["-m", "aklr.core.validation._artifacts"]:
    sys.exit(int(os.environ.get("FAKE_" + args[2].upper() + "_EXIT", "0")))
if args[0] == "-m":
    sys.exit()
if args[0] == "-c":
    if "gcnArchName" in args[1]:
        print("gfx950")
    elif "sysconfig" in args[1]:
        print(os.environ["FAKE_SITE"])
    elif "triton.__version__" in args[1]:
        print("3.8.0")
    sys.exit()
if args == ["-"]:
    sys.stdin.read()
    sys.exit()
os.execv({python!r}, [{python!r}, *args])
"""
ARTIFACTS = ("-m", "aklr.core.validation._artifacts")
RECORDED = [
    "TRITON_CACHE_DIR",
    "TILELANG_CACHE_DIR",
    "AKLR_KERNEL_CACHE_DIR",
    "TVM_FFI_CACHE_DIR",
    "AITER_ROOT_DIR",
    "AITER_JIT_DIR",
    "GPU_ARCHS",
    "TMPDIR",
]


@pytest.fixture
def job(tmp_path):
    """A committed checkout with validation_job.sh, its CI scripts' stand-ins and python3 on PATH; the job's
    environment as ci.yaml passes it. /dev/kfd becomes a path of this test's, as the host may have a GPU."""
    checkout = tmp_path / "checkout"
    scripts = checkout / ".github/scripts"
    scripts.mkdir(parents=True)
    body = (REPOSITORY / ".github/scripts/validation_job.sh").read_text()
    assert "/dev/kfd" in body
    (scripts / "validation_job.sh").write_text(body.replace("/dev/kfd", str(tmp_path / "kfd")))
    (scripts / "install_validation_deps.sh").write_text('mkdir -p "$1/bin"\n')
    (checkout / "requirements").mkdir()
    (checkout / "requirements/test.txt").write_text("")
    (checkout / "pyproject.toml").write_text("")
    for command in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", "-C", str(checkout), *command], check=True)
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    (bin_directory / "python3").write_text(FAKE_PYTHON.format(python=sys.executable))
    (bin_directory / "python3").chmod(0o755)
    (tmp_path / "site").mkdir()
    (tmp_path / "runner").mkdir()
    env = {
        "PATH": f"{bin_directory}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "FAKE_CALLS": str(tmp_path / "calls.jsonl"),
        "FAKE_RECORDED": json.dumps(RECORDED),
        "FAKE_SITE": str(tmp_path / "site"),
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "BENCH_CACHE_DIR": str(tmp_path / "cache"),
        "IMAGE": "example/sglang:v1@sha256:" + "1" * 64,
        "BASE": BASE,
    }
    return checkout, env


def stack_env(env, stack):
    env = env | {"STACK": stack, "VALIDATE": "true"}
    if stack == "aiter":
        env["AKLR_BASELINE_AITER"] = BASELINE_AITER
    else:
        env["PLUGINS"] = f"--under aklr/plugins/{stack}"
    return env


def prepare_env(env, stack, tmp_path):
    """<stack>-prepare's step: a CPU job without a shard."""
    return stack_env(env, stack) | {
        "JOB_DEVICE": "cpu",
        "TESTS": TESTS[stack],
        "PRECOMPILE_DIR": str(tmp_path / "runner/precompile"),
    }


def shard_env(env, stack):
    """A static-validation shard's step: a CPU job with its shard."""
    return stack_env(env, stack) | {"JOB_DEVICE": "cpu", "SHARD": "1/3", "VALIDATION_WORKERS": "6"}


def gpu_env(env, stack, tmp_path):
    """<stack>-test's bench step."""
    return stack_env(env, stack) | {
        "JOB_DEVICE": "gpu",
        "PRECOMPILE_DIR": str(tmp_path / "runner/precompile"),
    }


def run(checkout, env):
    done = subprocess.run(
        ["bash", ".github/scripts/validation_job.sh"], cwd=checkout, env=env, capture_output=True, text=True
    )
    calls_file = Path(env["FAKE_CALLS"])
    calls = [json.loads(line) for line in calls_file.read_text().splitlines()] if calls_file.exists() else []
    return done, calls


def index(calls, *prefix):
    """The position of the first call whose arguments start with prefix."""
    return next(
        position for position, call in enumerate(calls) if call["argv"][: len(prefix)] == list(prefix)
    )


def matching(calls, *prefix):
    return [call for call in calls if call["argv"][: len(prefix)] == list(prefix)]


@pytest.mark.parametrize("stack", ["aiter", "sglang", "vllm"])
def test_prepare_compiles_for_the_gpu_job_then_runs_the_unit_tests(tmp_path, job, stack):
    checkout, env = job
    done, calls = run(checkout, prepare_env(env, stack, tmp_path))
    assert done.returncode == 0, done.stdout + done.stderr
    cache = tmp_path / "cache"
    (precompile,) = matching(calls, *ARTIFACTS, "prepare")
    assert precompile["argv"][3:7] == [
        "--cache-dir",
        str(cache),
        "--artifact-dir",
        str(tmp_path / "runner/precompile"),
    ]
    assert precompile["env"]["TRITON_CACHE_DIR"] == str(cache / "triton")
    assert precompile["env"]["TILELANG_CACHE_DIR"] == str(cache / "tilelang")
    assert precompile["env"]["AKLR_KERNEL_CACHE_DIR"] == str(cache / "aklr-kernels")
    assert precompile["env"]["TVM_FFI_CACHE_DIR"] == str(cache / "tvm-ffi")
    assert precompile["env"]["AITER_ROOT_DIR"] == str(cache / "aiter-root")
    assert precompile["env"]["GPU_ARCHS"] == "gfx950"
    assert precompile["env"]["AITER_JIT_DIR"] == (str(cache / "aiter-jit") if stack == "aiter" else None)
    assert (
        index(calls, "-m", "pip", "install", "-e", ".")
        < calls.index(precompile)
        < index(calls, "-m", "coverage", "run")
    )
    (tests,) = matching(calls, "-m", "coverage", "run")
    assert TESTS[stack].split() == tests["argv"][6 : 6 + len(TESTS[stack].split())]
    reports = tmp_path / "runner/gpu-reports"
    assert (reports / f"coverage_data_{stack}").read_text() == "coverage"
    assert (reports / "test-reports/aklr.xml").exists()
    assert not matching(calls, "-m", "aklr")


@pytest.mark.parametrize(
    ("precompile", "tests", "exit_code"),
    [(1, 0, 1), (0, 3, 3), (1, 3, 3)],
    ids=["precompile failed", "tests failed", "both failed"],
)
def test_a_prepare_runs_both_its_parts_and_fails_with_either(tmp_path, job, precompile, tests, exit_code):
    checkout, env = job
    env = prepare_env(env, "sglang", tmp_path) | {
        "FAKE_PREPARE_EXIT": str(precompile),
        "FAKE_TESTS_EXIT": str(tests),
    }
    done, calls = run(checkout, env)
    assert done.returncode == exit_code
    assert matching(calls, *ARTIFACTS, "prepare") and matching(calls, "-m", "coverage", "run")
    assert (tmp_path / "runner/gpu-reports/coverage_data_sglang").exists()


def test_a_prepare_for_a_stack_with_nothing_to_bench_runs_the_unit_tests_only(tmp_path, job):
    checkout, env = job
    done, calls = run(checkout, prepare_env(env, "vllm", tmp_path) | {"VALIDATE": "false"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert not matching(calls, *ARTIFACTS)
    assert matching(calls, "-m", "coverage", "run")


@pytest.mark.parametrize("stack", ["aiter", "sglang", "vllm"])
def test_a_static_shard_validates_its_share_of_the_plugins_and_the_aiter_check(tmp_path, job, stack):
    checkout, env = job
    env = shard_env(env, stack) | {
        # The audit's flag alone: code-lint audits, a shard only sanitizes and verifies.
        "MEASURED_BY_BOT": "true",
        "REPORT_ARTIFACT": f"validation-check-cpu-{stack}-1of3-1",
        "CHECK_ARTIFACT": "" if stack == "aiter" else f"validation-check-cpu-aiter-{stack}-1of3-1",
    }
    done, calls = run(checkout, env)
    assert done.returncode == 0, done.stdout + done.stderr
    validations = [call["argv"] for call in matching(calls, "-m", "aklr", "validate")]
    reports = tmp_path / "runner/gpu-reports"
    shared = ["--validators", "sanitize,verify", "--workers", "6", "--shard", "1/3", "--base", BASE]
    expected = [["--under", f"aklr/plugins/{stack}", "--out", str(reports / "report")]]
    if stack != "aiter":
        expected.append(["--under", "aklr/plugins/aiter", "--out", str(reports / "check")])
    assert [sorted(argv[3:]) for argv in validations] == [sorted(shared + rest) for rest in expected]
    assert not [call for call in calls if any("validation_shards" in arg for arg in call["argv"])]
    assert not matching(calls, "-m", "coverage") and not matching(calls, *ARTIFACTS)
    summary = (reports / "summary.md").read_text()
    assert f"artifact `validation-check-cpu-{stack}-1of3-1`" in summary
    assert (stack != "aiter") == (f"artifact `validation-check-cpu-aiter-{stack}-1of3-1`" in summary)


@pytest.mark.parametrize("stack", ["aiter", "sglang"])
def test_a_bench_restores_the_cpu_precompile_before_it_benches(tmp_path, job, stack):
    checkout, env = job
    done, calls = run(checkout, gpu_env(env, stack, tmp_path) | {"MEASURED_BY_BOT": "true"})
    assert done.returncode == 0, done.stdout + done.stderr
    (restore,) = matching(calls, *ARTIFACTS, "restore")
    assert restore["argv"][3:7] == [
        "--cache-dir",
        str(tmp_path / "cache"),
        "--artifact-dir",
        str(tmp_path / "runner/precompile"),
    ]
    assert restore["env"]["GPU_ARCHS"] == "gfx950"
    assert restore["env"]["TVM_FFI_CACHE_DIR"] == str(tmp_path / "cache/tvm-ffi")
    assert restore["env"]["AITER_ROOT_DIR"] == str(tmp_path / "cache/aiter-root")
    benches = matching(calls, "-m", "aklr", "validate")
    assert calls.index(restore) < calls.index(benches[0])
    if stack == "aiter":
        # Importing AITER builds its core module into AITER_JIT_DIR, which restore wants empty.
        assert calls.index(restore) < index(calls, "-")
    assert all(call["argv"][call["argv"].index("--validators") + 1] == "bench" for call in benches)
    assert not [
        arg for call in benches for arg in call["argv"] if arg in ("--allow-measured-edits", "--shard")
    ]
    assert ["--no-timing" in call["argv"] for call in benches] == (
        [False] if stack == "aiter" else [False, True]
    )


def test_a_bench_whose_precompile_does_not_restore_fails_before_it_benches(tmp_path, job):
    checkout, env = job
    done, calls = run(checkout, gpu_env(env, "vllm", tmp_path) | {"FAKE_RESTORE_EXIT": "1"})
    assert done.returncode == 1
    assert "::error::" in done.stdout
    assert not matching(calls, "-m", "aklr")


@pytest.mark.parametrize(
    "case",
    [
        "a shard on a gpu",
        "an unknown device",
        "a cpu job with neither its tests nor a shard",
        "a shard without its workers",
        "precompile inside the checkout",
        "used cache",
        "a gpu in a cpu job",
        "aiter without its baseline",
        "sglang with a baseline",
    ],
)
def test_a_job_that_cannot_run_as_planned_fails_before_installing(tmp_path, job, case):
    checkout, env = job
    stack = "aiter" if case == "aiter without its baseline" else "sglang"
    env = prepare_env(env, stack, tmp_path)
    if case == "a shard on a gpu":
        env = gpu_env(env, stack, tmp_path) | {"SHARD": "1/3", "VALIDATION_WORKERS": "6"}
    elif case == "an unknown device":
        env["JOB_DEVICE"] = "tpu"
    elif case == "a cpu job with neither its tests nor a shard":
        del env["TESTS"]
    elif case == "a shard without its workers":
        env = shard_env(env, stack)
        del env["VALIDATION_WORKERS"]
    elif case == "precompile inside the checkout":
        env["PRECOMPILE_DIR"] = str(checkout / ".aklr-ci/precompile")
    elif case == "used cache":
        (tmp_path / "cache/triton").mkdir(parents=True)
    elif case == "a gpu in a cpu job":
        (tmp_path / "kfd").write_text("")
    elif case == "aiter without its baseline":
        del env["AKLR_BASELINE_AITER"]
    elif case == "sglang with a baseline":
        env["AKLR_BASELINE_AITER"] = BASELINE_AITER
    done, calls = run(checkout, env)
    assert done.returncode != 0
    assert not matching(calls, "-m", "pip")
