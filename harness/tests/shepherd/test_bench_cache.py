""".github/scripts/bench_cache.py: the kernels a CPU job compiled, packed for the bench of the same stack and
restored there. Runs a copy of aklr/core with a stand-in aklr.core.validation."""

import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
BASE = "b" * 40
IMAGE = "example/sglang:v1@sha256:" + "1" * 64
SCRIPT = REPOSITORY / ".github/scripts/bench_cache.py"

# A stand-in for aklr.core.validation, whose BenchValidator.precompile bench_cache.py calls: writes the files
# PRECOMPILE_PLAN names for the scope's directory into the caches the environment names, records its arguments and
# returns its stats; PRECOMPILE_FAIL makes it refuse, as a precompile that cannot run does.
FAKE_VALIDATION = """
import importlib.util, json, os
from pathlib import Path


class ValidationScope:
    def __init__(self, base, under=None):
        self.base, self.directory = base, under

    @classmethod
    def of_working_tree(cls, base, paths):
        return cls(base)

    def under(self, directory):
        return ValidationScope(self.base, directory)


def root(name):
    if name == "AITER_JIT":
        if "AITER_JIT_DIR" in os.environ:
            return Path(os.environ["AITER_JIT_DIR"])
        return Path(importlib.util.find_spec("aiter").submodule_search_locations[0]) / "jit"
    return Path(os.environ[name])


class BenchValidator:
    def __init__(self, devices, *, timed=True, num_trials=3):
        self.timed, self.num_trials = timed, num_trials

    def precompile(self, scope, target, *, cache_dirs=None):
        call = {"under": scope.directory, "base": scope.base, "timed": self.timed, "num_trials": self.num_trials}
        call |= {"arch": target.arch, "hardware": target.hardware, "caches": sorted(cache_dirs)}
        with open(os.environ["PRECOMPILE_CALLS"], "a") as calls:
            calls.write(json.dumps(call) + "\\n")
        if os.environ.get("PRECOMPILE_FAIL"):
            raise ValueError(os.environ["PRECOMPILE_FAIL"])
        for entry in json.loads(os.environ["PRECOMPILE_PLAN"]).get(scope.directory, []):
            path = root(entry["root"]) / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if "children" in entry:
                children = {name: str(path.parent / name) for name in entry["children"]}
                path.write_text(json.dumps({"child_paths": children}))
            elif "hex" in entry:
                path.write_bytes(bytes.fromhex(entry["hex"]))
            else:
                path.write_text(entry.get("text", entry["path"]))
        outcomes = [
            {"key": "module_gemm", "action": "aiter_module", "status": "compiled", "reason": ""},
            {"key": "module_moe", "action": "aiter_module", "status": "failed", "reason": "exit 1: no hipcc"},
            {"key": "c.json", "action": "replay", "status": "fallback", "reason": "a C++ op needs the GPU"},
        ]
        statuses = {"compiled": 1, "cached": 0, "fallback": 1, "failed": 1}
        return {"elapsed_secs": 12.5, "statuses": statuses, "outcomes": outcomes}
"""

# tvm_ffi looks its torch addon up by this name on a ROCm GPU; the CPU precompile builds it for the bench.
TORCH = metadata.version("torch").split("+")[0].split(".")
ROCM_ADDON = f"libtorch_c_dlpack_addon_torch{TORCH[0]}{TORCH[1]}-rocm.so"
# An x86-64 ELF64 shared object's header, as far as restore reads it.
ELF_X86_64 = b"\x7fELF\x02\x01\x01" + bytes(9) + (3).to_bytes(2, "little") + (62).to_bytes(2, "little")
TRITON_KEY = "TRITONKEYGOOD"
AITER_PLAN = {
    "aklr/plugins/aiter": [
        {"root": "TRITON_CACHE_DIR", "path": f"{TRITON_KEY}/k.hsaco"},
        {"root": "TRITON_CACHE_DIR", "path": f"{TRITON_KEY}/k.json"},
        {
            "root": "TRITON_CACHE_DIR",
            "path": f"{TRITON_KEY}/__grp__k.json",
            "children": ["k.hsaco", "k.json"],
        },
        {"root": "TRITON_CACHE_DIR", "path": "TRITONKEYHALF/h.hsaco"},
        {
            "root": "TRITON_CACHE_DIR",
            "path": "TRITONKEYHALF/__grp__h.json",
            "children": ["h.hsaco", "h.json"],
        },
        {"root": "TRITON_CACHE_DIR", "path": "TRITONKEYTMP/tmp.pid_1_2/t.hsaco"},
        {"root": "TRITON_CACHE_DIR", "path": "HIPUTILS/hip_utils.so"},
        {"root": "FLYDSL_RUNTIME_CACHE_DIR", "path": "gemm/kernel.bin"},
        {"root": "FLYDSL_AUTOTUNE_CACHE_DIR", "path": "gemm/best.json"},
        {"root": "AKLR_KERNEL_CACHE_DIR", "path": "hip/aklr_hip_1/key/lib.so"},
        {"root": "AKLR_KERNEL_CACHE_DIR", "path": "hip/aklr_hip_1/key/build.lock"},
        {"root": "AKLR_KERNEL_CACHE_DIR", "path": "build_locks/aklr_hip_1"},
        {"root": "TILELANG_CACHE_DIR", "path": "abc/kernel_lib.so"},
        {"root": "TILELANG_CACHE_DIR", "path": "tmp/partial.cu"},
        {"root": "TVM_FFI_CACHE_DIR", "path": ROCM_ADDON, "hex": ELF_X86_64.hex()},
        {"root": "TVM_FFI_CACHE_DIR", "path": ROCM_ADDON.replace("-rocm", "-cpu"), "hex": ELF_X86_64.hex()},
        {"root": "TVM_FFI_CACHE_DIR", "path": "build/addon.o"},
        {"root": "TVM_FFI_CACHE_DIR", "path": f"{ROCM_ADDON}.tmp"},
        {"root": "XDG_CACHE_HOME", "path": "pip/http/wheel"},
        {"root": "AITER_JIT", "path": "module_gemm.so"},
        {"root": "AITER_JIT", "path": "build/module_gemm/gemm.o"},
        {"root": "AITER_JIT", "path": "flydsl_aot/gemm.co"},
    ]
}
AITER_RESTORED = {
    f"triton/{TRITON_KEY}/k.hsaco",
    f"triton/{TRITON_KEY}/k.json",
    f"triton/{TRITON_KEY}/__grp__k.json",
    "triton/HIPUTILS/hip_utils.so",
    "flydsl-runtime/gemm/kernel.bin",
    "aklr-kernels/hip/aklr_hip_1/key/lib.so",
    "tilelang/abc/kernel_lib.so",
    f"tvm-ffi/{ROCM_ADDON}",
    "aiter-jit/module_gemm.so",
    "aiter-jit/flydsl_aot/gemm.co",
}
CACHES = {
    "TRITON_CACHE_DIR": "triton",
    "FLYDSL_RUNTIME_CACHE_DIR": "flydsl-runtime",
    "FLYDSL_AUTOTUNE_CACHE_DIR": "flydsl-autotune",
    "AKLR_KERNEL_CACHE_DIR": "aklr-kernels",
    "TILELANG_CACHE_DIR": "tilelang",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
    "XDG_CACHE_HOME": "xdg",
}
# What a restore must not import: AITER builds modules into the jit directory it fills.
COMPILERS = ("aiter", "torch", "triton", "tvm_ffi", "flydsl", "tilelang")

pytestmark = pytest.mark.skipif(platform.machine() != "x86_64", reason="the addon stand-in is x86-64")


def git(checkout, *args):
    subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True)


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """aklr/core as it is here, with the stand-in aklr.core.validation."""
    site = tmp_path_factory.mktemp("package")
    (site / "aklr").mkdir()
    shutil.copy(REPOSITORY / "aklr/__init__.py", site / "aklr")
    shutil.copytree(
        REPOSITORY / "aklr/core", site / "aklr/core", ignore=shutil.ignore_patterns("__pycache__")
    )
    (site / "aklr/core/validation/__init__.py").write_text(FAKE_VALIDATION)
    return site


@pytest.fixture
def checkout(tmp_path):
    """A committed checkout, the directory the jobs run in."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "README").write_text("checkout")
    git(checkout, "init", "-q")
    git(checkout, "add", ".")
    git(checkout, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return checkout


def fake_aiter(directory, modules):
    """An aiter package that fails on import, as the real one may JIT-build there, with prebuilt jit modules."""
    package = directory / "aiter"
    (package / "jit").mkdir(parents=True)
    (package / "__init__.py").write_text("raise ImportError('the artifacts must not import aiter')\n")
    for module in modules:
        (package / "jit" / module).write_text(module)
    return package / "jit"


def fake_distribution(site, name, version, direct_url=None):
    """An installed distribution's metadata, as pip writes it."""
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if direct_url:
        (info / "direct_url.json").write_text(json.dumps(direct_url))


def job_env(tmp_path, package, cache, stack="aiter", plan=AITER_PLAN, site=None, aiter_root=False):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TRITON_", "FLYDSL_", "AITER_", "TVM_FFI_", "AKLR_", "PYTHON"))
    }
    env |= {name: str(cache / directory) for name, directory in CACHES.items()}
    env |= {
        "STACK": stack,
        "IMAGE": IMAGE,
        "BASE": BASE,
        "GPU_ARCHS": "gfx950",
        "PRECOMPILE_CALLS": str(tmp_path / "calls.jsonl"),
        "PRECOMPILE_PLAN": json.dumps(plan),
        "PYTHONPATH": f"{site or tmp_path / 'no-site'}:{package}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if stack == "aiter":
        env["AITER_JIT_DIR"] = str(cache / "aiter-jit")
    if aiter_root:
        env["AITER_ROOT_DIR"] = str(cache / "aiter-root")
    return env


def artifacts(checkout, command, cache, artifact, env, *options, python=(sys.executable,)):
    return subprocess.run(
        [
            *python,
            str(SCRIPT),
            command,
            "--cache-dir",
            str(cache),
            "--artifact-dir",
            str(artifact),
            *options,
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
    )


def files_under(root):
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def refused(done, command, *words):
    """A refusal: exit 1, the reason on stderr in the package's own words, no CI annotation."""
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"bench_cache {command}: " in done.stderr
    assert "::error::" not in done.stdout + done.stderr
    for word in words:
        assert word in done.stderr


def prepared(tmp_path, checkout, package, artifact=None, **kwargs):
    cache, artifact = tmp_path / "cpu-cache", artifact or tmp_path / "artifact"
    done = artifacts(checkout, "prepare", cache, artifact, job_env(tmp_path, package, cache, **kwargs))
    assert done.returncode == 0, done.stdout + done.stderr
    return cache, artifact


def test_a_prepared_cache_restores_its_reusable_files_under_another_root(tmp_path, checkout, package):
    cpu_cache, artifact = prepared(tmp_path, checkout, package)
    assert sorted(path.name for path in artifact.iterdir()) == ["aot-cache.tar", "manifest.json"]
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert calls == [
        {
            "under": "aklr/plugins/aiter",
            "base": BASE,
            "timed": True,
            "num_trials": 3,
            "arch": "gfx950",
            "hardware": "MI355X",
            "caches": ["aiter-jit", "aklr-kernels", "flydsl-runtime", "tilelang", "triton", "tvm-ffi"],
        }
    ]
    manifest = json.loads((artifact / "manifest.json").read_text())
    (stats,) = manifest["precompile"]
    assert stats["under"] == "aklr/plugins/aiter" and stats["timed"]
    assert stats["stats"]["statuses"] == {"compiled": 1, "cached": 0, "fallback": 1, "failed": 1}

    gpu_cache = tmp_path / "gpu-cache"
    summary = tmp_path / "summary.md"
    done = artifacts(
        checkout,
        "restore",
        gpu_cache,
        artifact,
        job_env(tmp_path, package, gpu_cache),
        "--summary",
        str(summary),
        python=(sys.executable, "-X", "importtime"),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    imported = {line.split("|")[-1].strip().split(".")[0] for line in done.stderr.splitlines()}
    assert not imported & set(COMPILERS)
    assert "Restored" in summary.read_text()
    assert files_under(gpu_cache) == AITER_RESTORED
    assert not [path for path in gpu_cache.rglob(".*")]
    assert (gpu_cache / "flydsl-runtime/gemm/kernel.bin").read_text() == "gemm/kernel.bin"
    assert (gpu_cache / "aiter-jit/module_gemm.so").read_text() == "module_gemm.so"
    assert (gpu_cache / "tvm-ffi" / ROCM_ADDON).read_bytes() == ELF_X86_64
    # Triton looks an entry up by the absolute paths in its group file.
    group = json.loads((gpu_cache / "triton" / TRITON_KEY / "__grp__k.json").read_text())
    assert group["child_paths"] == {
        name: str(gpu_cache / "triton" / TRITON_KEY / name) for name in ("k.hsaco", "k.json")
    }
    assert str(cpu_cache) not in json.dumps(group)


def test_prepare_says_what_its_compile_tasks_did_and_names_each_failure(tmp_path, checkout, package):
    cache, artifact = tmp_path / "cpu-cache", tmp_path / "artifact"
    done = artifacts(checkout, "prepare", cache, artifact, job_env(tmp_path, package, cache))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "CPU precompile (aiter): 3 tasks (compiled 1, fallback 1, failed 1)" in done.stdout
    assert "failed: module_moe: exit 1: no hipcc" in done.stdout
    assert "c.json" not in done.stdout, "a JIT fallback is in the manifest, not the log"


def test_a_local_run_names_its_job_by_options_instead_of_the_environment(tmp_path, checkout, package):
    cache, artifact = tmp_path / "cpu-cache", tmp_path / "artifact"
    env = job_env(tmp_path, package, cache)
    for name in ("STACK", "IMAGE", "BASE", "GPU_ARCHS"):
        del env[name]
    options = ("--stack", "aiter", "--base", BASE, "--num-trials", "7")
    done = artifacts(checkout, "prepare", cache, artifact, env, *options)
    assert done.returncode == 0, done.stdout + done.stderr
    (call,) = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert call["num_trials"] == 7 and call["arch"] == "gfx950" and call["base"] == BASE

    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache)
    for name in ("STACK", "IMAGE", "BASE", "GPU_ARCHS"):
        del env[name]
    other = artifacts(checkout, "restore", gpu_cache, artifact, env, "--stack", "aiter", "--base", BASE)
    refused(other, "restore", "num_trials")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env, *options)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == AITER_RESTORED


@pytest.mark.parametrize("stack", ["sglang", "vllm"])
def test_an_engine_image_packs_only_the_aiter_modules_its_precompile_built(
    tmp_path, checkout, package, stack
):
    plan = {
        f"aklr/plugins/{stack}": [{"root": "TRITON_CACHE_DIR", "path": "PLUGINKEY/p.hsaco"}],
        "aklr/plugins/aiter": [{"root": "AITER_JIT", "path": "module_new.so"}],
    }
    fake_aiter(tmp_path / "cpu-site", ["module_prebuilt.so"])
    _, artifact = prepared(tmp_path, checkout, package, stack=stack, plan=plan, site=tmp_path / "cpu-site")
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(call["under"], call["timed"]) for call in calls] == [
        (f"aklr/plugins/{stack}", True),
        ("aklr/plugins/aiter", False),
    ]

    gpu_jit = fake_aiter(tmp_path / "gpu-site", ["module_prebuilt.so"])
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, stack=stack, plan=plan, site=tmp_path / "gpu-site")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == {"triton/PLUGINKEY/p.hsaco"}
    assert files_under(gpu_jit) == {"module_prebuilt.so", "module_new.so"}
    assert not [path for path in gpu_jit.rglob(".*")]


def test_an_editable_install_binds_its_kind_not_the_machine_local_path(tmp_path, checkout, package):
    """Each job installs the checkout it runs in: the file:// URL pip records differs between machines."""
    plan = {"aklr/plugins/sglang": [{"root": "TRITON_CACHE_DIR", "path": "PLUGINKEY/p.hsaco"}]}
    sites = {}
    for job, root in (("cpu", "/cpu/checkout"), ("gpu", "/gpu/checkout")):
        sites[job] = tmp_path / f"{job}-site"
        fake_aiter(sites[job], [])
        url = {"url": f"file://{root}", "dir_info": {"editable": True}}
        fake_distribution(sites[job], "sglang", "1.0.0", url)
    _, artifact = prepared(tmp_path, checkout, package, stack="sglang", plan=plan, site=sites["cpu"])
    manifest = json.loads((artifact / "manifest.json").read_text())
    assert "/cpu/checkout" not in json.dumps(manifest["binding"])
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, stack="sglang", plan=plan, site=sites["gpu"])
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == {"triton/PLUGINKEY/p.hsaco"}


CPP_ITFS_PLAN = {
    "aklr/plugins/aiter": [
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_0123/lib.so", "hex": ELF_X86_64.hex()},
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_0123/lock"},
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_0123/Makefile"},
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_0123/pa_v1_0123.cpp"},
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_0123/include/ck/ck.hpp"},
        {"root": "AITER_ROOT_DIR", "path": "build/pa_v1_bad/lib.so", "text": "no elf"},
        {"root": "AITER_ROOT_DIR", "path": "build/gfx950/pa.hsaco"},
        {"root": "TRITON_CACHE_DIR", "path": "KEY/k.hsaco"},
    ]
}


def test_aiters_cpp_itfs_libraries_travel_when_aiter_root_dir_is_in_the_cache(tmp_path, checkout, package):
    """csrc/cpp_itfs builds a template op (pa_v1, ...) into $AITER_ROOT_DIR/build/<name>/lib.so and loads it from
    there when present: only that library is packed, the sources, includes and lock it builds beside are not."""
    _, artifact = prepared(tmp_path, checkout, package, plan=CPP_ITFS_PLAN, aiter_root=True)
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, plan=CPP_ITFS_PLAN, aiter_root=True)
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == {"aiter-root/build/pa_v1_0123/lib.so", "triton/KEY/k.hsaco"}
    assert (gpu_cache / "aiter-root/build/pa_v1_0123/lib.so").read_bytes() == ELF_X86_64


def test_without_aiter_root_dir_its_libraries_stay_out_and_a_restore_needs_the_same(
    tmp_path, checkout, package
):
    _, without = prepared(tmp_path, checkout, package, artifact=tmp_path / "without")
    assert not [
        name for name in json.loads((without / "manifest.json").read_text())["files"] if "aiter-root" in name
    ]
    _, with_root = prepared(
        tmp_path, checkout, package, artifact=tmp_path / "with", plan=CPP_ITFS_PLAN, aiter_root=True
    )
    for artifact, aiter_root in ((without, True), (with_root, False)):
        gpu_cache = tmp_path / f"gpu-cache-{aiter_root}"
        env = job_env(tmp_path, package, gpu_cache, plan=CPP_ITFS_PLAN, aiter_root=aiter_root)
        done = artifacts(checkout, "restore", gpu_cache, artifact, env)
        refused(done, "restore", "AITER_ROOT_DIR")
        assert not files_under(gpu_cache)


def test_a_restore_refuses_a_job_whose_aiter_jit_directory_is_chosen_otherwise(tmp_path, checkout, package):
    """An engine image's prepare packs what it added to the image's jit directory; with AITER_JIT_DIR set those
    modules would land where AITER no longer finds the image's own."""
    plan = {"aklr/plugins/aiter": [{"root": "AITER_JIT", "path": "module_new.so"}]}
    fake_aiter(tmp_path / "site", ["module_prebuilt.so"])
    _, artifact = prepared(tmp_path, checkout, package, stack="sglang", plan=plan, site=tmp_path / "site")
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, stack="sglang", plan=plan, site=tmp_path / "site")
    env["AITER_JIT_DIR"] = str(gpu_cache / "aiter-jit")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", "AITER_JIT_DIR")
    assert not files_under(gpu_cache)


def test_prepare_fails_when_the_precompile_fails(tmp_path, checkout, package):
    cache, artifact = tmp_path / "cpu-cache", tmp_path / "artifact"
    env = job_env(tmp_path, package, cache) | {"PRECOMPILE_FAIL": "GPU_ARCHS is gfx942, not gfx950"}
    done = artifacts(checkout, "prepare", cache, artifact, env)
    refused(done, "prepare", "precompile of aklr/plugins/aiter", "GPU_ARCHS is gfx942")
    assert not (artifact / "manifest.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "no manifest",
        "unreadable manifest",
        "archive digest",
        "image",
        "arch",
        "two archs",
        "commit",
        "base",
        "package",
        "a second copy of a package",
        "cache env",
        "aiter root elsewhere",
        "used cache",
    ],
)
def test_a_restore_refuses_an_artifact_that_does_not_match_its_job(tmp_path, checkout, package, change):
    _, artifact = prepared(tmp_path, checkout, package)
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache)
    if change == "no manifest":
        (artifact / "manifest.json").unlink()
    elif change == "unreadable manifest":
        (artifact / "manifest.json").write_text("{")
    elif change == "archive digest":
        with (artifact / "aot-cache.tar").open("ab") as archive:
            archive.write(b"\0")
    elif change == "image":
        env["IMAGE"] = "example/sglang:v2@sha256:" + "2" * 64
    elif change == "arch":
        env["GPU_ARCHS"] = "gfx942"
    elif change == "two archs":
        env["GPU_ARCHS"] = "gfx942;gfx950"
    elif change == "commit":
        git(checkout, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "next", "--allow-empty")
    elif change == "base":
        env["BASE"] = "c" * 40
    elif change == "package":
        fake_distribution(tmp_path / "no-site", "tilelang", "9.9.9")
    elif change == "a second copy of a package":
        fake_distribution(tmp_path / "no-site", "torch", metadata.version("torch"))
    elif change == "cache env":
        env["TRITON_CACHE_DIR"] = str(tmp_path / "elsewhere")
    elif change == "aiter root elsewhere":
        env["AITER_ROOT_DIR"] = str(tmp_path / "elsewhere")
    elif change == "used cache":
        (gpu_cache / "triton").mkdir(parents=True)
        (gpu_cache / "triton/stale").write_text("stale")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore")
    assert not (gpu_cache / "aiter-jit/module_gemm.so").exists()


def rewrite_archive(artifact, member, data):
    """Add `member` to the archive and to the manifest, with the digests the manifest checks."""
    archive = artifact / "aot-cache.tar"
    with tarfile.open(archive, "a") as tar:
        tar.addfile(member, io.BytesIO(data) if member.isfile() else None)
    manifest = json.loads((artifact / "manifest.json").read_text())
    manifest["files"][member.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    content = archive.read_bytes()
    manifest["archive"] = {
        "name": archive.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    (artifact / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("triton/../../escape", tarfile.REGTYPE),
        ("/tmp/escape", tarfile.REGTYPE),
        ("xdg/pip/wheel", tarfile.REGTYPE),
        ("triton/LINK/escape", tarfile.SYMTYPE),
        ("triton/HARD/escape", tarfile.LNKTYPE),
    ],
    ids=["parent", "absolute", "not a cache", "symlink", "hardlink"],
)
def test_a_restore_writes_nothing_outside_the_caches(tmp_path, checkout, package, name, kind):
    _, artifact = prepared(tmp_path, checkout, package)
    member = tarfile.TarInfo(name)
    member.type = kind
    data = b"x" if kind == tarfile.REGTYPE else b""
    member.size = len(data)
    member.linkname = "" if kind == tarfile.REGTYPE else str(tmp_path / "escape")
    rewrite_archive(artifact, member, data)
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore")
    assert not (tmp_path / "escape").exists() and not Path("/tmp/escape").exists()
    assert not files_under(gpu_cache)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("tvm-ffi/libtorch_c_dlpack_addon_torch99-rocm.so", ELF_X86_64),
        (f"tvm-ffi/{ROCM_ADDON.replace('-rocm', '-cpu')}", ELF_X86_64),
        (f"tvm-ffi/build/{ROCM_ADDON}", ELF_X86_64),
    ],
    ids=["another torch", "the cpu addon", "not the addon"],
)
def test_a_restore_refuses_a_tvm_ffi_file_other_than_this_torchs_rocm_addon(
    tmp_path, checkout, package, name, data
):
    _, artifact = prepared(tmp_path, checkout, package)
    member = tarfile.TarInfo(name)
    member.size = len(data)
    rewrite_archive(artifact, member, data)
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore", name)
    assert not files_under(gpu_cache)


def replace_archive(artifact, members):
    """Make the archive hold exactly `members` (name: content), with the digests the manifest checks."""
    archive = artifact / "aot-cache.tar"
    with tarfile.open(archive, "w") as tar:
        for name, data in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    manifest = json.loads((artifact / "manifest.json").read_text())
    manifest["files"] = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        for name, data in members.items()
    }
    content = archive.read_bytes()
    manifest["archive"] |= {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    (artifact / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "data",
    [ELF_X86_64[:18] + (183).to_bytes(2, "little"), ELF_X86_64[:4] + b"\x01" + ELF_X86_64[5:], b"not elf"],
    ids=["aarch64", "32-bit", "not an elf file"],
)
def test_a_restore_refuses_an_addon_that_is_no_shared_object_for_this_machine(
    tmp_path, checkout, package, data
):
    _, artifact = prepared(tmp_path, checkout, package)
    replace_archive(artifact, {f"tvm-ffi/{ROCM_ADDON}": data})
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore", ROCM_ADDON)
    assert not files_under(gpu_cache)


@pytest.mark.parametrize(
    "name",
    [
        "aiter-jit/build/module_gemm/gemm.o",
        "aiter-jit/nested/module_gemm.so",
        "aklr-kernels/build_locks/aklr_hip_1",
        "triton/KEY/k.lock",
        "triton/KEY/tmp.pid_1_2/k.hsaco",
        "tilelang/tmp/partial.cu",
        "aiter-root/build/pa_v1_1/lock",
        "aiter-root/build/pa_v1_1/include/ck.hpp",
        "aiter-root/build/pa_v1_1/pa_v1_1.cpp",
        "aiter-root/build/gfx950/pa.hsaco",
        "aiter-root/build/a/b/lib.so",
        "aiter-root/lib.so",
    ],
)
def test_a_restore_refuses_a_file_prepare_would_not_have_packed(tmp_path, checkout, package, name):
    _, artifact = prepared(tmp_path, checkout, package, aiter_root=True)
    member = tarfile.TarInfo(name)
    member.size = 1
    rewrite_archive(artifact, member, b"x")
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, aiter_root=True)
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", name)
    assert not files_under(gpu_cache)


def test_a_group_file_that_lists_its_children_by_name_restores_unchanged(tmp_path, checkout, package):
    """Triton's remote cache writes child_paths as the sorted names of the files beside the group file."""
    listed = json.dumps({"child_paths": ["l.hsaco", "l.json"]})
    plan = {
        "aklr/plugins/aiter": [
            {"root": "TRITON_CACHE_DIR", "path": "LISTED/l.hsaco"},
            {"root": "TRITON_CACHE_DIR", "path": "LISTED/l.json"},
            {"root": "TRITON_CACHE_DIR", "path": "LISTED/__grp__l.json", "text": listed},
            {"root": "TRITON_CACHE_DIR", "path": "BROKEN/b.hsaco"},
            {"root": "TRITON_CACHE_DIR", "path": "BROKEN/__grp__b.json", "text": "{"},
        ]
    }
    _, artifact = prepared(tmp_path, checkout, package, plan=plan)
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(
        checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache, plan=plan)
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == {
        "triton/LISTED/l.hsaco",
        "triton/LISTED/l.json",
        "triton/LISTED/__grp__l.json",
    }
    assert (gpu_cache / "triton/LISTED/__grp__l.json").read_text() == listed


@pytest.mark.parametrize(
    "content",
    [b"{", b"[]", b'{"child_paths": 3}', b'{"child_paths": {"k": 3}}', b'{"child_paths": ["../escape"]}'],
    ids=["not json", "not an object", "not a list or object", "not a path", "outside the entry"],
)
def test_a_restore_refuses_a_malformed_triton_group_file(tmp_path, checkout, package, content):
    _, artifact = prepared(tmp_path, checkout, package)
    member = tarfile.TarInfo("triton/BAD/__grp__b.json")
    member.size = len(content)
    rewrite_archive(artifact, member, content)
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore", "triton/BAD/__grp__b.json")
    assert not files_under(gpu_cache)


def test_a_restore_refuses_an_archive_it_cannot_read(tmp_path, checkout, package):
    """An archive whose digests match the manifest but that is no tar file."""
    _, artifact = prepared(tmp_path, checkout, package)
    archive = artifact / "aot-cache.tar"
    archive.write_bytes(b"not a tar file" * 100)
    manifest = json.loads((artifact / "manifest.json").read_text())
    content = archive.read_bytes()
    manifest["archive"] |= {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    gpu_cache = tmp_path / "gpu-cache"
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore")
    assert "Traceback" not in done.stderr
    assert not files_under(gpu_cache)


def test_compiler_variables_bind_by_digest_without_their_values(tmp_path, checkout, package):
    cache, artifact = tmp_path / "cpu-cache", tmp_path / "artifact"
    env = job_env(tmp_path, package, cache) | {"TRITON_REMOTE_TOKEN": "cpu-secret-value"}
    done = artifacts(checkout, "prepare", cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "cpu-secret-value" not in (artifact / "manifest.json").read_text()
    assert "cpu-secret-value" not in done.stdout + done.stderr

    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache) | {"TRITON_REMOTE_TOKEN": "gpu-secret-value"}
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", "TRITON_REMOTE_TOKEN")
    assert "secret-value" not in done.stdout + done.stderr


def test_a_failed_restore_leaves_the_caches_as_they_were_and_a_retry_restores(tmp_path, checkout, package):
    _, artifact = prepared(tmp_path, checkout, package)
    manifest = json.loads((artifact / "manifest.json").read_text())
    good = json.dumps(manifest)
    manifest["files"]["aiter-jit/module_gemm.so"]["sha256"] = "0" * 64
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache)
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", "aiter-jit/module_gemm.so")
    assert not files_under(gpu_cache)

    (artifact / "manifest.json").write_text(good)
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == AITER_RESTORED


def test_an_engine_image_restore_that_meets_another_module_of_the_same_name_writes_nothing(
    tmp_path, checkout, package
):
    plan = {
        "aklr/plugins/sglang": [{"root": "TRITON_CACHE_DIR", "path": "PLUGINKEY/p.hsaco"}],
        "aklr/plugins/aiter": [{"root": "AITER_JIT", "path": "module_new.so"}],
    }
    fake_aiter(tmp_path / "cpu-site", [])
    _, artifact = prepared(tmp_path, checkout, package, stack="sglang", plan=plan, site=tmp_path / "cpu-site")
    gpu_jit = fake_aiter(tmp_path / "gpu-site", [])
    (gpu_jit / "module_new.so").write_text("another build")
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, stack="sglang", plan=plan, site=tmp_path / "gpu-site")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", "module_new.so")
    assert not files_under(gpu_cache)
    assert (
        files_under(gpu_jit) == {"module_new.so"}
        and (gpu_jit / "module_new.so").read_text() == "another build"
    )


def test_a_restore_fills_caches_that_hold_only_directories(tmp_path, checkout, package):
    """Installing the baseline AITER leaves an empty build tree in AITER_JIT_DIR before the restore."""
    _, artifact = prepared(tmp_path, checkout, package)
    gpu_cache = tmp_path / "gpu-cache"
    (gpu_cache / "aiter-jit/build/module_aiter_core").mkdir(parents=True)
    (gpu_cache / "triton").mkdir()
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == AITER_RESTORED


@pytest.mark.parametrize(
    "link",
    ["triton", "triton/TRITONKEYGOOD", "aiter-jit/build", "flydsl-runtime/dangling"],
    ids=["a cache itself", "a directory in a cache", "an empty tree's directory", "a dangling file"],
)
def test_a_restore_refuses_caches_that_hold_a_symlink(tmp_path, checkout, package, link):
    _, artifact = prepared(tmp_path, checkout, package)
    gpu_cache = tmp_path / "gpu-cache"
    outside = tmp_path / "outside"
    outside.mkdir()
    (gpu_cache / link).parent.mkdir(parents=True, exist_ok=True)
    (gpu_cache / link).symlink_to(outside / "missing" if link.endswith("dangling") else outside)
    done = artifacts(checkout, "restore", gpu_cache, artifact, job_env(tmp_path, package, gpu_cache))
    refused(done, "restore", "symlink")
    assert not list(outside.iterdir())


def test_an_engine_image_restore_refuses_a_symlink_in_its_aiter_jit_directory(tmp_path, checkout, package):
    plan = {"aklr/plugins/aiter": [{"root": "AITER_JIT", "path": "module_new.so"}]}
    fake_aiter(tmp_path / "cpu-site", ["module_prebuilt.so"])
    _, artifact = prepared(tmp_path, checkout, package, stack="sglang", plan=plan, site=tmp_path / "cpu-site")
    gpu_jit = fake_aiter(tmp_path / "gpu-site", ["module_prebuilt.so"])
    (gpu_jit / "flydsl_cache").symlink_to(tmp_path)
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache, stack="sglang", plan=plan, site=tmp_path / "gpu-site")
    done = artifacts(checkout, "restore", gpu_cache, artifact, env)
    refused(done, "restore", "symlink")
    assert not (gpu_jit / "module_new.so").exists()


RUN = {"GITHUB_RUN_ID": "4242", "GITHUB_RUN_ATTEMPT": "1"}


def triton_group(triton, key, children):
    """A Triton cache entry as Triton writes it: its files, and a group file naming them by absolute path."""
    entry = triton / key
    entry.mkdir(parents=True, exist_ok=True)
    for name in children:
        (entry / name).write_text(f"{key}/{name}")
    child_paths = {name: str(entry / name) for name in children}
    (entry / f"__grp__{key}.json").write_text(json.dumps({"child_paths": child_paths}))


def static_shard(tmp_path, checkout, package, shard, groups, downloads=None, env=None):
    """A static-validation shard: what its validation left in the triton cache, packed where the GPU job
    downloads it, one directory per artifact."""
    index, count = shard.split("/")
    cache = tmp_path / f"static-cache-{index}of{count}"
    for key, children in groups.items():
        triton_group(cache / "triton", key, children)
    artifact = (downloads or tmp_path / "downloads") / f"static-triton-aiter-1-{index}of{count}"
    env = (env or job_env(tmp_path, package, cache)) | RUN | {"SHARD": shard}
    done = artifacts(checkout, "static", cache, artifact, env)
    assert done.returncode == 0, done.stdout + done.stderr
    return artifact


def restore_with_shards(tmp_path, checkout, package, artifact, gpu_cache, downloads, env=None):
    env = (env or job_env(tmp_path, package, gpu_cache)) | RUN
    options = ("--static-triton-dir", str(downloads), "--summary", str(tmp_path / "summary.md"))
    return artifacts(checkout, "restore", gpu_cache, artifact, env, *options)


def test_a_bench_restores_the_triton_groups_static_shards_packed_with_the_precompile(
    tmp_path, checkout, package
):
    _, artifact = prepared(tmp_path, checkout, package)
    # Beside a complete group: one that names a file it lacks, a file no group names, a stray file.
    cache = tmp_path / "static-cache-0of2/triton"
    (cache / "HALFKEY").mkdir(parents=True)
    (cache / "HALFKEY/__grp__HALFKEY.json").write_text(json.dumps({"child_paths": {"h.hsaco": "/gone"}}))
    (cache / "ORPHAN").mkdir()
    (cache / "ORPHAN/o.hsaco").write_text("orphan")
    (cache / "stray.txt").write_text("stray")
    first = static_shard(tmp_path, checkout, package, "0/2", {"SHAREDKEY": ["s.hsaco", "s.json"]})
    second = {"SHAREDKEY": ["s.hsaco", "s.json"], "ONLYB": ["b.hsaco"]}
    static_shard(tmp_path, checkout, package, "1/2", second)
    manifest = json.loads((first / "manifest.json").read_text())
    assert sorted(manifest["files"]) == [
        "triton/SHAREDKEY/__grp__SHAREDKEY.json",
        "triton/SHAREDKEY/s.hsaco",
        "triton/SHAREDKEY/s.json",
    ]
    assert {key: manifest["binding"][key] for key in ("run_id", "run_attempt", "shard", "label")} == {
        "run_id": "4242",
        "run_attempt": "1",
        "shard": "0/2",
        "label": "aiter",
    }
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1, "a shard runs no precompile"

    gpu_cache = tmp_path / "gpu-cache"
    done = restore_with_shards(tmp_path, checkout, package, artifact, gpu_cache, tmp_path / "downloads")
    assert done.returncode == 0, done.stdout + done.stderr
    shards = {
        "triton/SHAREDKEY/__grp__SHAREDKEY.json",
        "triton/SHAREDKEY/s.hsaco",
        "triton/SHAREDKEY/s.json",
        "triton/ONLYB/__grp__ONLYB.json",
        "triton/ONLYB/b.hsaco",
    }
    assert files_under(gpu_cache) == AITER_RESTORED | shards
    group = json.loads((gpu_cache / "triton/ONLYB/__grp__ONLYB.json").read_text())
    assert group["child_paths"] == {"b.hsaco": str(gpu_cache / "triton/ONLYB/b.hsaco")}
    assert "3 Triton groups relocated" in done.stdout and "2 static shards" in done.stdout
    assert "2 static shards" in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize("root", ["missing", "empty", "a shard that compiled no group"])
def test_a_bench_without_static_shards_restores_the_precompile_alone(tmp_path, checkout, package, root):
    """A partial rerun downloads no shard that did not rerun: bench compiles those kernels itself. An empty
    shard's artifact holds no group."""
    _, artifact = prepared(tmp_path, checkout, package)
    downloads = tmp_path / "downloads"
    if root == "empty":
        downloads.mkdir()
    elif root != "missing":
        static_shard(tmp_path, checkout, package, "0/1", {})
    gpu_cache = tmp_path / "gpu-cache"
    done = restore_with_shards(tmp_path, checkout, package, artifact, gpu_cache, downloads)
    assert done.returncode == 0, done.stdout + done.stderr
    assert files_under(gpu_cache) == AITER_RESTORED
    assert f"{int(root not in ('missing', 'empty'))} static shards" in done.stdout


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("SHARD", None),
        ("GITHUB_RUN_ID", None),
        ("GITHUB_RUN_ATTEMPT", None),
        ("GITHUB_RUN_ATTEMPT", "01"),
        ("SHARD", "01/3"),
        ("SHARD", "3/3"),
        ("SHARD", "1"),
        ("SHARD", "a/b"),
    ],
)
def test_a_shard_without_its_run_and_canonical_shard_packs_nothing(
    tmp_path, checkout, package, variable, value
):
    cache = tmp_path / "static-cache"
    triton_group(cache / "triton", "KEY", ["k.hsaco"])
    env = job_env(tmp_path, package, cache) | RUN | {"SHARD": "1/3"}
    if value is None:
        del env[variable]
    else:
        env[variable] = value
    artifact = tmp_path / "static-triton"
    done = artifacts(checkout, "static", cache, artifact, env)
    refused(done, "static", f"{variable} is {value or ''!r}")
    assert not artifact.exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("an unexpected name", "static-triton-aiter-1-0of2-copy"),
        ("another stack", "static-triton-sglang-1-0of2"),
        ("another attempt", "static-triton-aiter-2-0of2"),
        ("a leading zero", "'00/2'"),
        ("index past the count", "'2/2'"),
        ("counts that differ", "count [2, 3] shards"),
        ("a file", "static-triton-aiter-1-1of2 is not a directory"),
        ("no run id", "GITHUB_RUN_ID"),
        ("another run", "run_id: artifact '4242', this load '4243'"),
        ("another commit", "commit: artifact"),
        ("another image", "image: artifact"),
        ("another compiler config", "FLYDSL_DEBUG_MAX_LOC_DEPTH"),
        ("a corrupt archive", "sha256"),
        ("a static root that is a file", "not a directory of static shards"),
    ],
)
def test_a_bench_refuses_static_shards_that_are_not_this_runs_and_writes_nothing(
    tmp_path, checkout, package, change, reason
):
    _, artifact = prepared(tmp_path, checkout, package)
    downloads = tmp_path / "downloads"
    shard_env = job_env(tmp_path, package, tmp_path / "static-cache-0of2")
    if change == "another image":
        shard_env["IMAGE"] = IMAGE + "x"
    elif change == "another compiler config":
        shard_env["FLYDSL_DEBUG_MAX_LOC_DEPTH"] = "1"
    shard = static_shard(tmp_path, checkout, package, "0/2", {"KEY": ["k.hsaco"]}, env=shard_env)
    gpu_cache = tmp_path / "gpu-cache"
    env = job_env(tmp_path, package, gpu_cache)
    renamed = {
        "an unexpected name": "static-triton-aiter-1-0of2-copy",
        "another stack": "static-triton-sglang-1-0of2",
        "another attempt": "static-triton-aiter-2-0of2",
        "a leading zero": "static-triton-aiter-1-00of2",
        "index past the count": "static-triton-aiter-1-2of2",
    }
    if change in renamed:
        shard.rename(downloads / renamed[change])
    elif change == "counts that differ":
        static_shard(tmp_path, checkout, package, "1/3", {"OTHER": ["o.hsaco"]})
    elif change == "a file":
        (downloads / "static-triton-aiter-1-1of2").write_text("")
    elif change == "another run":
        env |= RUN | {"GITHUB_RUN_ID": "4243"}
    elif change == "another commit":
        manifest = json.loads((shard / "manifest.json").read_text())
        manifest["binding"]["commit"] = "c" * 40
        (shard / "manifest.json").write_text(json.dumps(manifest))
    elif change == "a corrupt archive":
        with (shard / "aot-cache.tar").open("ab") as archive:
            archive.write(b"\0")
    elif change == "a static root that is a file":
        shutil.rmtree(downloads)
        downloads.write_text("")
    env = RUN | env
    if change == "no run id":
        del env["GITHUB_RUN_ID"]
    options = ("--static-triton-dir", str(downloads))
    done = artifacts(checkout, "restore", gpu_cache, artifact, env, *options)
    refused(done, "restore", reason)
    assert not files_under(gpu_cache)
