# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath

from aklr.core.platform import env

DESCRIPTION = """What a bench compiles, compiled ahead on a CPU, packed, and restored where the bench runs.

    python -m aklr.core.validation._artifacts prepare --cache-dir DIR --artifact-dir DIR [options]
    python -m aklr.core.validation._artifacts restore --cache-dir DIR --artifact-dir DIR [options]

prepare runs ``python -m aklr.core.validation._prepare.precompile`` on each target (``--stack aiter``:
aklr/plugins/aiter, timed; ``--stack sglang|vllm``: aklr/plugins/<stack>, timed, and aklr/plugins/aiter
untimed), then packs the files a later bench reuses into bench-cache.tar and writes manifest.json beside it,
last. restore checks the manifest against its own job and every file against the manifest, then writes the
files back, all of them or none. Both need the compilers' cache variables to name the directories of
--cache-dir (CACHES, and OPTIONAL_CACHES when set), set before the process starts, and are run from the checkout; neither
imports a compiler or AITER, whose import builds modules into the directory restore fills.

Packed: triton/ (an entry whose group file names a missing file is left out: Triton would miss it),
flydsl-runtime/, aklr-kernels/ (no locks), tilelang/ (no tmp/), tvm-ffi/ (only the torch
addon tvm_ffi loads on a ROCm GPU, for the installed torch and this machine), AITER's jit modules (*.so and
flydsl_aot/) and, when AITER_ROOT_DIR is set, the libraries AITER's csrc/cpp_itfs template ops (pa_v1, ...) build
into aiter-root/build/<name>/lib.so. AITER_JIT_DIR, when set, must be --cache-dir/aiter-jit; unset, AITER keeps
the jit directory of its installed package, which may ship prebuilt modules: only the files the precompile added
or changed there are packed. AITER_ROOT_DIR, when set, must be --cache-dir/aiter-root, in prepare and restore
alike; unset, those libraries build under ~/.aiter and are not packed. Not packed: xdg/ (pip's cache),
flydsl-autotune/ (FlyDSL autotune results timed on the CPU), AITER's build/, the sources and includes beside a
cpp_itfs library, locks, Triton's tmp.pid_* directories, symlinks.

Exit status: 0 done, 1 refused (the reason on stderr), 2 usage.
"""

__all__ = [
    "ArtifactRefused",
    "PrecompileTarget",
    "prepare",
    "restore",
]

FORMAT = 3
ARCHIVE = "bench-cache.tar"
MANIFEST = "manifest.json"
PRECOMPILE = "aklr.core.validation._prepare.precompile"
CACHES = {
    "TRITON_CACHE_DIR": "triton",
    "FLYDSL_RUNTIME_CACHE_DIR": "flydsl-runtime",
    "FLYDSL_AUTOTUNE_CACHE_DIR": "flydsl-autotune",
    "AKLR_KERNEL_CACHE_DIR": "aklr-kernels",
    "TILELANG_CACHE_DIR": "tilelang",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
    "XDG_CACHE_HOME": "xdg",
}
OPTIONAL_CACHES = {"AITER_ROOT_DIR": "aiter-root"}
AITER_JIT = "aiter-jit"
AITER_ROOT = "aiter-root"
TVM_FFI = "tvm-ffi"
PACKED = (
    "triton",
    "flydsl-runtime",
    "aklr-kernels",
    "tilelang",
    TVM_FFI,
    AITER_JIT,
    AITER_ROOT,
)
SHARED_OBJECTS = (TVM_FFI, AITER_ROOT)
KEY_ENV_PREFIXES = ("TRITON_", "FLYDSL_", "AMDGCN_", "AITER_", "TILELANG_", "TVM_FFI_")
PACKAGES = ("torch", "triton", "flydsl", "amd-aiter", "tilelang", "apache-tvm-ffi", "sglang", "vllm")
STACKS = ("aiter", "sglang", "vllm")
ELF_MACHINES = {"x86_64": 62, "aarch64": 183}
STAGING_PREFIX = ".aklr-restore-"
CHUNK = 1 << 20


class ArtifactRefused(Exception):
    pass


@dataclass(frozen=True)
class PrecompileTarget:
    selection: tuple[str, ...]
    timed: bool = True


@contextlib.contextmanager
def refusing() -> Iterator[None]:
    try:
        yield
    except (OSError, tarfile.TarError, subprocess.CalledProcessError) as error:
        raise ArtifactRefused(f"{type(error).__name__}: {error}") from error


def stack_targets(stack: str) -> list[PrecompileTarget]:
    if stack == "aiter":
        return [PrecompileTarget(("--under", "aklr/plugins/aiter"))]
    return [
        PrecompileTarget(("--under", f"aklr/plugins/{stack}")),
        PrecompileTarget(("--under", "aklr/plugins/aiter"), timed=False),
    ]


def check_cache_env(cache_dir: Path) -> None:
    for variable, directory in CACHES.items():
        expected = cache_dir / directory
        if variable == "AKLR_KERNEL_CACHE_DIR":
            given = env.AKLR_KERNEL_CACHE_DIR
        else:
            given = os.environ.get(variable)
        if given is None or Path(os.path.abspath(given)) != expected:
            raise ArtifactRefused(f"{variable} is {given!r}, not {expected}")
    for variable, directory in ({"AITER_JIT_DIR": AITER_JIT} | OPTIONAL_CACHES).items():
        given = os.environ.get(variable)
        if given is not None and Path(os.path.abspath(given)) != cache_dir / directory:
            raise ArtifactRefused(f"{variable} is {given!r}, not {cache_dir / directory}")


def aiter_jit_dir(cache_dir: Path) -> Path:
    if "AITER_JIT_DIR" in os.environ:
        return cache_dir / AITER_JIT
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise ArtifactRefused("aiter is not installed and AITER_JIT_DIR is not set")
    jit = Path(spec.submodule_search_locations[0], "jit").resolve()
    if not os.access(jit, os.W_OK):
        raise ArtifactRefused(f"AITER's jit directory {jit} is not writable: AITER would build elsewhere")
    return jit


def cache_roots(cache_dir: Path) -> dict[str, Path]:
    roots = {category: cache_dir / category for category in PACKED}
    roots[AITER_JIT] = aiter_jit_dir(cache_dir)
    if "AITER_ROOT_DIR" not in os.environ:
        del roots[AITER_ROOT]
    return roots


def rocm_addon() -> str | None:
    try:
        major, minor = metadata.version("torch").split(".")[:2]
    except metadata.PackageNotFoundError:
        return None
    return f"libtorch_c_dlpack_addon_torch{major}{minor}-rocm.so"


def is_shared_object_for_this_machine(path: Path) -> bool:
    with path.open("rb") as stream:
        header = stream.read(20)
    return (
        len(header) == 20
        and header[:4] == b"\x7fELF"
        and header[4:6] == b"\x02\x01"
        and int.from_bytes(header[16:18], "little") == 3
        and int.from_bytes(header[18:20], "little") == ELF_MACHINES.get(platform.machine())
    )


def commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def source(distribution: metadata.Distribution) -> dict | None:
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    try:
        direct_url = json.loads(text)
    except ValueError:
        return {"unreadable": text}
    if str(direct_url.get("url", "")).startswith("file:"):
        del direct_url["url"]
    return direct_url


def packages() -> dict[str, list[dict]]:
    found = {}
    for name in PACKAGES:
        copies, seen = [], set()
        for distribution in metadata.distributions(name=name):
            where = (str(distribution.locate_file("")), distribution.version)
            if where in seen:
                continue
            seen.add(where)
            copies.append({"version": distribution.version, "source": source(distribution)})
        found[name] = copies
    return found


def binding(
    targets: Sequence[PrecompileTarget],
    *,
    base: str | None,
    arch: str,
    hardware: str,
    num_trials: int | None,
    label: str,
    image: str,
) -> dict:
    paths = {*CACHES, *OPTIONAL_CACHES, "AITER_JIT_DIR"}
    return {
        "label": label,
        "image": image,
        "commit": commit(),
        "base": base or "",
        "arch": arch,
        "hardware": hardware,
        "num_trials": num_trials,
        "targets": [{"selection": list(target.selection), "timed": target.timed} for target in targets],
        "python": platform.python_version(),
        "soabi": sysconfig.get_config_var("SOABI"),
        "machine": platform.machine(),
        "optional_caches": sorted(
            variable for variable in ("AITER_JIT_DIR", *OPTIONAL_CACHES) if variable in os.environ
        ),
        "packages": packages(),
        "key_env": {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in sorted(os.environ.items())
            if name.startswith(KEY_ENV_PREFIXES) and name not in paths
        },
    }


def kept(category: str, parts: tuple[str, ...], addon: str | None) -> bool:
    if parts[-1].endswith(".lock") or any(part.startswith("tmp.pid_") for part in parts):
        return False
    if category == "aklr-kernels":
        return parts[0] != "build_locks"
    if category == "tilelang":
        return parts[0] != "tmp"
    if category == TVM_FFI:
        return parts == (addon,)
    if category == AITER_JIT:
        return (len(parts) == 1 and parts[0].endswith(".so")) or parts[0] == "flydsl_aot"
    if category == AITER_ROOT:
        return len(parts) == 3 and parts[0] == "build" and parts[2] == "lib.so"
    return True


def regular_files(root: Path) -> dict[tuple[str, ...], os.stat_result]:
    found = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory, name)
            status = path.lstat()
            if stat.S_ISREG(status.st_mode):
                found[path.relative_to(root).parts] = status
    return found


def complete_triton_entries(root: Path, files: dict) -> tuple[set[str], int]:
    entries = {parts[0] for parts in files if len(parts) == 2}
    incomplete = set()
    for parts in files:
        if len(parts) != 2 or not parts[1].startswith("__grp__"):
            continue
        group = root / parts[0] / parts[1]
        try:
            children = group_children(group.read_bytes(), group)
        except (OSError, ArtifactRefused):
            incomplete.add(parts[0])
            continue
        if not all((parts[0], child) in files for child in children):
            incomplete.add(parts[0])
    return entries - incomplete, len(incomplete)


def group_children(content: bytes, where: object) -> list[str]:
    try:
        children = json.loads(content).get("child_paths")
    except (ValueError, AttributeError) as error:
        raise ArtifactRefused(f"Triton group {where} is not a JSON object") from error
    if isinstance(children, dict):
        paths = list(children.values())
        if not all(isinstance(path, str) for path in paths):
            raise ArtifactRefused(f"Triton group {where} has a child path that is not a string")
        return [PurePosixPath(path).name for path in paths]
    if not isinstance(children, list):
        raise ArtifactRefused(f"Triton group {where} has no child_paths object or list")
    for name in children:
        if not isinstance(name, str) or name in ("", ".", "..") or PurePosixPath(name).name != name:
            raise ArtifactRefused(f"Triton group {where} lists {name!r}, not a file name")
    return children


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def run_precompile(
    targets: Sequence[PrecompileTarget],
    *,
    base: str | None,
    arch: str,
    hardware: str,
    num_trials: int | None,
    work: Path,
) -> list[dict]:
    results = []
    for index, target in enumerate(targets):
        out = work / f"precompile-{index}.json"
        command = [
            sys.executable,
            "-m",
            PRECOMPILE,
            *target.selection,
            *(["--base", base] if base else []),
            *([] if target.timed else ["--no-timing"]),
            *(["--num-trials", str(num_trials)] if num_trials is not None else []),
            "--target",
            arch,
            "--hardware",
            hardware,
            "--out",
            str(out),
        ]
        print("+", " ".join(command), flush=True)
        code = subprocess.run(command, check=False).returncode
        if code != 0:
            raise ArtifactRefused(f"the precompile of {' '.join(target.selection)} failed (exit {code})")
        try:
            stats = json.loads(out.read_text())
        except (OSError, ValueError) as error:
            raise ArtifactRefused(
                f"the precompile of {' '.join(target.selection)} wrote no readable stats: {error}"
            ) from error
        results.append({"selection": list(target.selection), "timed": target.timed, "stats": stats})
    return results


@refusing()
def prepare(
    cache_dir: Path,
    artifact_dir: Path,
    targets: Sequence[PrecompileTarget],
    *,
    base: str | None = None,
    arch: str = "gfx950",
    hardware: str = "MI355X",
    num_trials: int | None = None,
    label: str = "",
    image: str = "",
) -> str:
    cache_dir, artifact_dir = cache_dir.absolute(), artifact_dir.absolute()
    check_cache_env(cache_dir)
    if artifact_dir.exists() and any(artifact_dir.iterdir()):
        raise ArtifactRefused(f"{artifact_dir} is not empty")
    job = binding(
        targets,
        base=base,
        arch=arch,
        hardware=hardware,
        num_trials=num_trials,
        label=label,
        image=image,
    )
    roots = cache_roots(cache_dir)
    shipped = {} if roots[AITER_JIT] == cache_dir / AITER_JIT else regular_files(roots[AITER_JIT])
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        stats = run_precompile(
            targets, base=base, arch=arch, hardware=hardware, num_trials=num_trials, work=Path(work)
        )
    compile_secs = time.monotonic() - started

    addon = rocm_addon()
    chosen, left_out = [], 0
    for category, root in roots.items():
        files = regular_files(root)
        entries = None
        if category == "triton":
            entries, left_out = complete_triton_entries(root, files)
        for parts, status in sorted(files.items()):
            if not kept(category, parts, addon) or (entries is not None and parts[0] not in entries):
                continue
            path = root.joinpath(*parts)
            if category in SHARED_OBJECTS and not is_shared_object_for_this_machine(path):
                continue
            before = shipped.get(parts) if category == AITER_JIT else None
            if before and (before.st_size, before.st_mtime_ns) == (status.st_size, status.st_mtime_ns):
                continue
            chosen.append((PurePosixPath(category, *parts).as_posix(), path, status))

    artifact_dir.mkdir(parents=True, exist_ok=True)
    archive = artifact_dir / ARCHIVE
    partial_archive = artifact_dir / f".{ARCHIVE}.partial"
    manifest_files = {}
    with tarfile.open(partial_archive, "w", format=tarfile.PAX_FORMAT) as tar:
        for member_name, path, status in chosen:
            member = tarfile.TarInfo(member_name)
            member.size = status.st_size
            member.mtime = int(status.st_mtime)
            member.mode = 0o755 if status.st_mode & 0o111 else 0o644
            with path.open("rb") as stream:
                tar.addfile(member, stream)
            manifest_files[member_name] = {"sha256": sha256(path), "bytes": status.st_size}
    partial_archive.rename(archive)
    manifest = {
        "format": FORMAT,
        "binding": job,
        "archive": {"name": ARCHIVE, "sha256": sha256(archive), "bytes": archive.stat().st_size},
        "files": manifest_files,
        "cache_dir": str(cache_dir),
        "checkout": os.getcwd(),
        "aiter_jit_dir": str(roots[AITER_JIT]),
        "triton_entries_left_out": left_out,
        "compile_secs": round(compile_secs, 1),
        "precompile": stats,
    }
    partial_manifest = artifact_dir / f".{MANIFEST}.partial"
    partial_manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    partial_manifest.rename(artifact_dir / MANIFEST)

    schemas, ok, total, modules, triton, hip = {}, 0, 0, [], [], []
    for entry in stats:
        for status, count in (entry["stats"].get("schemas") or {}).items():
            schemas[status] = schemas.get(status, 0) + count
        calls = entry["stats"].get("calls") or {}
        ok, total = ok + calls.get("ok", 0), total + calls.get("total", 0)
        modules += entry["stats"].get("aiter_modules") or []
        triton += entry["stats"].get("triton") or []
        hip += entry["stats"].get("hip") or []
    unbuilt = [module["module"] for module in modules if module["status"] != "compiled"]
    unbuilt_text = f" (not built: {', '.join(unbuilt)})" if unbuilt else ""
    statuses = ", ".join(
        f"{status} {count}" for status, count in sorted(schemas.items()) if count and status != "planned"
    )
    packed_mib = sum(entry["bytes"] for entry in manifest_files.values()) / 2**20
    return (
        f"CPU precompile{f' ({label})' if label else ''}: {schemas.get('planned', 0)} schemas planned "
        f"({statuses or 'none'}), {ok}/{total} calls returned, "
        f"{len(modules) - len(unbuilt)}/{len(modules)} AITER modules built"
        f"{unbuilt_text}, {sum(result['status'] == 'compiled' for result in triton)}/{len(triton)} Triton candidates "
        f"compiled, {sum(result['status'] == 'compiled' for result in hip)}/{len(hip)} HIP candidates compiled; "
        f"precompile wall time {compile_secs:.0f} s; "
        f"{len(chosen)} files, {packed_mib:.1f} MiB packed"
        f"{f', {left_out} incomplete Triton entries left out' if left_out else ''}"
    )


def read_manifest(artifact_dir: Path) -> dict:
    try:
        manifest = json.loads((artifact_dir / MANIFEST).read_text())
    except (OSError, ValueError) as error:
        raise ArtifactRefused(f"no readable {MANIFEST} in {artifact_dir}: {error}") from error
    if not isinstance(manifest, dict):
        raise ArtifactRefused(f"{MANIFEST} is not an object")
    shape = {"format": int, "binding": dict, "archive": dict, "files": dict}
    for key, kind in shape.items():
        if not isinstance(manifest.get(key), kind):
            raise ArtifactRefused(f"{MANIFEST} has no {key} {kind.__name__}")
    if manifest["format"] != FORMAT:
        raise ArtifactRefused(f"{MANIFEST} has format {manifest['format']}, not {FORMAT}")
    if manifest["archive"].get("name") != ARCHIVE:
        raise ArtifactRefused(f"{MANIFEST} names archive {manifest['archive'].get('name')!r}, not {ARCHIVE}")
    for name, entry in manifest["files"].items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("sha256"), str)
            and isinstance(entry.get("bytes"), int)
        ):
            raise ArtifactRefused(f"{MANIFEST} lists {name!r} without its sha256 and bytes")
    return manifest


def member_parts(name: str, addon: str | None) -> tuple[str, tuple[str, ...]]:
    path = PurePosixPath(name)
    parts = path.parts
    if path.is_absolute() or len(parts) < 2 or any(part in ("", ".", "..") for part in parts) or "\\" in name:
        raise ArtifactRefused(f"archive member {name!r} is not a plain relative path")
    if parts[0] not in PACKED:
        raise ArtifactRefused(f"archive member {name!r} is in no cache")
    if not kept(parts[0], parts[1:], addon):
        raise ArtifactRefused(f"archive member {name!r} is not a file prepare packs")
    return parts[0], parts[1:]


def check_restore_root(root: Path, may_hold_files: bool) -> None:
    if root.is_symlink():
        raise ArtifactRefused(f"{root} is a symlink")
    for directory, directories, files in os.walk(root):
        for name in directories + files:
            path = Path(directory, name)
            if path.is_symlink():
                raise ArtifactRefused(f"{path} is a symlink")
            if not may_hold_files and name in files:
                raise ArtifactRefused(f"{root} already holds files, e.g. {path}: restore into a fresh cache")


def write_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path, expected: dict) -> None:
    digest = hashlib.sha256()
    source_stream = tar.extractfile(member)
    descriptor = os.open(
        target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o755 if member.mode & 0o111 else 0o644
    )
    with os.fdopen(descriptor, "wb") as stream:
        while block := source_stream.read(CHUNK):
            digest.update(block)
            stream.write(block)
    if digest.hexdigest() != expected["sha256"]:
        raise ArtifactRefused(f"{member.name} does not have the sha256 the manifest lists")
    os.utime(target, (member.mtime, member.mtime))


def relocate_triton_group(group: Path, member: str, final_entry: Path) -> None:
    content = group.read_bytes()
    names = group_children(content, member)
    missing = [name for name in names if not (group.parent / name).is_file()]
    if missing:
        raise ArtifactRefused(f"Triton group {member} names missing files: {', '.join(missing)}")
    data = json.loads(content)
    if isinstance(data["child_paths"], dict):
        data["child_paths"] = {
            name: str(final_entry / PurePosixPath(path).name) for name, path in data["child_paths"].items()
        }
        group.write_text(json.dumps(data))


@refusing()
def restore(
    cache_dir: Path,
    artifact_dir: Path,
    targets: Sequence[PrecompileTarget],
    *,
    base: str | None = None,
    arch: str = "gfx950",
    hardware: str = "MI355X",
    num_trials: int | None = None,
    label: str = "",
    image: str = "",
) -> str:
    cache_dir, artifact_dir = cache_dir.absolute(), artifact_dir.absolute()
    check_cache_env(cache_dir)
    manifest = read_manifest(artifact_dir)
    current = binding(
        targets,
        base=base,
        arch=arch,
        hardware=hardware,
        num_trials=num_trials,
        label=label,
        image=image,
    )
    differences = [
        f"{key}: artifact {manifest['binding'].get(key)!r}, this job {value!r}"
        for key, value in current.items()
        if key != "key_env" and manifest["binding"].get(key) != value
    ]
    prepared_env = manifest["binding"].get("key_env")
    prepared_env = prepared_env if isinstance(prepared_env, dict) else {}
    changed = sorted(
        name
        for name in {*prepared_env, *current["key_env"]}
        if prepared_env.get(name) != current["key_env"].get(name)
    )
    if changed:
        differences.append(f"key_env: {', '.join(changed)} set or valued otherwise")
    if differences:
        raise ArtifactRefused("the artifact was prepared for another job; " + "; ".join(differences))
    archive = artifact_dir / ARCHIVE
    if (
        not archive.is_file()
        or archive.stat().st_size != manifest["archive"].get("bytes")
        or sha256(archive) != manifest["archive"].get("sha256")
    ):
        raise ArtifactRefused(f"{archive} is missing or does not have the size and sha256 the manifest lists")
    roots = cache_roots(cache_dir)
    for category, root in roots.items():
        check_restore_root(root, may_hold_files=category == AITER_JIT and "AITER_JIT_DIR" not in os.environ)

    started = time.monotonic()
    addon = rocm_addon()
    stagings: dict[str, Path] = {}
    staged: list[tuple[str, tuple[str, ...], Path, dict]] = []
    placed: list[Path] = []
    try:
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                expected = manifest["files"].get(member.name)
                if not member.isreg() or expected is None or member.size != expected["bytes"]:
                    raise ArtifactRefused(
                        f"archive member {member.name!r} is not a file the manifest lists with its size"
                    )
                category, parts = member_parts(member.name, addon)
                if category not in roots:
                    raise ArtifactRefused(f"archive member {member.name!r} needs AITER_ROOT_DIR set")
                if category not in stagings:
                    roots[category].mkdir(parents=True, exist_ok=True)
                    stagings[category] = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=roots[category]))
                path = stagings[category].joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_member(tar, member, path, expected)
                staged.append((category, parts, path, expected))
        missing = sorted(set(manifest["files"]) - {"/".join((c, *p)) for c, p, _, _ in staged})
        if missing:
            raise ArtifactRefused(
                f"the archive lacks {len(missing)} files the manifest lists, e.g. {missing[0]}"
            )
        groups = 0
        for category, parts, path, _ in staged:
            if category in SHARED_OBJECTS and not is_shared_object_for_this_machine(path):
                raise ArtifactRefused(
                    f"{'/'.join((category, *parts))} is not a shared object for {platform.machine()}"
                )
            if category == "triton" and len(parts) == 2 and parts[1].startswith("__grp__"):
                relocate_triton_group(path, "/".join((category, *parts)), roots["triton"] / parts[0])
                groups += 1
        moves = []
        for category, parts, path, expected in staged:
            final = roots[category].joinpath(*parts)
            if os.path.lexists(final):
                if final.is_symlink() or not final.is_file() or sha256(final) != expected["sha256"]:
                    raise ArtifactRefused(
                        f"{final} exists with other content than {category}/{'/'.join(parts)}"
                    )
                continue
            moves.append((path, final))
        for path, final in moves:
            final.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, final)
            placed.append(final)
    except BaseException:
        for final in placed:
            final.unlink(missing_ok=True)
        raise
    finally:
        for staging in stagings.values():
            shutil.rmtree(staging, ignore_errors=True)
    size = sum(entry["bytes"] for entry in manifest["files"].values())
    label_text = f" of {manifest['binding'].get('label')}" if manifest["binding"].get("label") else ""
    prepared_in = manifest.get("checkout")
    elsewhere = f"; prepared in the checkout {prepared_in}" if prepared_in != os.getcwd() else ""
    return (
        f"Restored the CPU precompile{label_text}: {len(placed)} files "
        f"({len(staged) - len(placed)} already present), {size / 2**20:.1f} MiB, {groups} Triton groups "
        f"relocated, in {time.monotonic() - started:.0f} s{elsewhere}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m aklr.core.validation._artifacts",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=("prepare", "restore"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, help="a file to append the one-line result to")
    parser.add_argument(
        "--stack",
        choices=STACKS,
        default=os.environ.get("STACK") or None,
        help="the image whose bench is compiled for (default: $STACK)",
    )
    parser.add_argument(
        "--image", default=os.environ.get("IMAGE", ""), help="bound by name (default: $IMAGE)"
    )
    parser.add_argument(
        "--base", default=os.environ.get("BASE") or None, help="as validate --base (default: $BASE)"
    )
    parser.add_argument(
        "--arch", default=os.environ.get("GPU_ARCHS") or "gfx950", help="default: $GPU_ARCHS, else gfx950"
    )
    parser.add_argument("--hardware", default="MI355X")
    parser.add_argument("--num-trials", type=int, help="as validate --num-trials (default: validate's)")
    args = parser.parse_args(argv)
    if args.stack is None:
        parser.error("--stack is required when STACK is not set")
    command = prepare if args.command == "prepare" else restore
    try:
        line = command(
            args.cache_dir,
            args.artifact_dir,
            stack_targets(args.stack),
            base=args.base,
            arch=args.arch,
            hardware=args.hardware,
            num_trials=args.num_trials,
            label=args.stack,
            image=args.image,
        )
    except ArtifactRefused as error:
        print(f"aklr artifacts {args.command}: {error}", file=sys.stderr, flush=True)
        return 1
    print(line)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(f"\n{line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
