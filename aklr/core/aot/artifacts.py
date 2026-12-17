# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiled kernels saved from the compilers' own caches for one :class:`DeviceTarget`, and loaded into
the caches of another machine, where the compilers find them as their own.

    saved = save(artifact_dir, caches, target, binding={...})
    loaded = load(artifact_dir, caches, target, binding={...})

``caches`` maps each cache of :data:`CACHES` to its directory, which may differ between the save and the
load. The artifact is ``aot-cache.tar`` and ``manifest.json``, written last. The manifest binds the target,
Python, the machine, the :data:`PACKAGES` installed and the compilers' variables (by digest) to the caller's
``binding``; a load checks all of them, the archive and each file's sha256, then writes every file or none.
Neither imports a compiler: AITER's import builds modules into the directory a load fills.

``save(..., triton_groups_only=True)`` of ``{"triton": root}`` saves only Triton's complete groups and the
files they name; ``load(..., triton_groups={directory: binding})`` loads such artifacts with the first, all
checked and staged before any file is placed, a group several hold once and conflicting files not at all.

Saved of each cache: triton (an entry whose group file names a missing file is left out: Triton would miss
it; never an autotuner's ``*.autotune.json``, timings of the machine that compiled), flydsl-runtime, aklr-kernels (no build locks), tilelang (no tmp/), tvm-ffi (only the torch addon
tvm_ffi loads on a ROCm GPU, for the installed torch and this machine), aiter-jit (``*.so`` and flydsl_aot/)
and aiter-root (``build/<name>/lib.so``, a csrc/cpp_itfs template op). Never saved: locks, Triton's
``tmp.pid_*`` directories, symlinks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import shutil
import stat
import sysconfig
import tarfile
import tempfile
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath

from aklr.core.platform.device import DeviceTarget

__all__ = [
    "ARCHIVE",
    "CACHES",
    "MANIFEST",
    "PACKAGES",
    "ArtifactError",
    "Loaded",
    "Saved",
    "load",
    "read_manifest",
    "save",
    "snapshot",
]

FORMAT = 3
ARCHIVE = "aot-cache.tar"
MANIFEST = "manifest.json"
CACHES = ("triton", "flydsl-runtime", "aklr-kernels", "tilelang", "tvm-ffi", "aiter-jit", "aiter-root")
PACKAGES = ("torch", "triton", "flydsl", "amd-aiter", "tilelang", "apache-tvm-ffi")
SHARED_OBJECTS = ("tvm-ffi", "aiter-root")
KEY_ENV_PREFIXES = ("TRITON_", "FLYDSL_", "AMDGCN_", "AITER_", "TILELANG_", "TVM_FFI_")
LOCATION_VARIABLES = frozenset(
    {
        "TRITON_CACHE_DIR",
        "FLYDSL_RUNTIME_CACHE_DIR",
        "FLYDSL_AUTOTUNE_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "TVM_FFI_CACHE_DIR",
        "AITER_JIT_DIR",
        "AITER_ROOT_DIR",
    }
)
ELF_MACHINES = {"x86_64": 62, "aarch64": 183}
STAGING_PREFIX = ".aklr-restore-"
CHUNK = 1 << 20
RESERVED = frozenset({"format", "binding", "archive", "files", "triton_entries_left_out"})

Snapshot = Mapping[tuple[str, ...], str]


class ArtifactError(Exception):
    """An artifact that cannot be saved or loaded as asked; nothing was written to the caches."""


@dataclass(frozen=True)
class Saved:
    files: int
    bytes: int
    triton_entries_left_out: int


@dataclass(frozen=True)
class Loaded:
    placed: int
    present: int
    bytes: int
    triton_groups: int
    manifest: dict


def checked_path(path: Path) -> Path:
    path = path.absolute()
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ArtifactError(f"{component} is a symlink")
    return path


def snapshot(directory: Path) -> Snapshot:
    """The files under ``directory`` by content digest: save's ``since`` leaves them out unless changed."""
    directory = checked_path(directory)
    return {parts: sha256(directory.joinpath(*parts)) for parts in regular_files(directory)}


def save(
    artifact_dir: Path,
    caches: Mapping[str, Path],
    target: DeviceTarget,
    *,
    binding: Mapping[str, object] | None = None,
    packages: Sequence[str] = PACKAGES,
    since: Mapping[str, Snapshot] | None = None,
    extra: Mapping[str, object] | None = None,
    triton_groups_only: bool = False,
) -> Saved:
    """Packs the reusable files of ``caches`` into the empty ``artifact_dir``, bound to ``target`` and
    ``binding``. ``since`` leaves out, per cache, the files of a snapshot taken before the compiles that
    are unchanged; ``extra`` adds entries to the manifest. ``triton_groups_only`` saves only the triton
    cache's complete groups and the files they name, which ``load`` takes as ``triton_groups``."""
    with refusing():
        artifact_dir = checked_path(artifact_dir)
        roots = cache_roots(caches)
        if triton_groups_only and set(roots) != {"triton"}:
            raise ArtifactError("triton_groups_only saves only the triton cache")
        if artifact_dir.exists() and any(artifact_dir.iterdir()):
            raise ArtifactError(f"{artifact_dir} is not empty")
        job = dict(binding or {})
        compatibility = environment(target, packages)
        if overlap := sorted(job.keys() & compatibility.keys()) + sorted((extra or {}).keys() & RESERVED):
            raise ValueError(f"the binding or extra sets {', '.join(overlap)}, which save sets")
        job |= compatibility
        addon = rocm_addon()
        chosen, left_out = [], 0
        for category, root in roots.items():
            files = regular_files(root)
            selected = None
            if category == "triton":
                complete, incomplete = triton_groups(root, files)
                if triton_groups_only:
                    named = ((group[0], child) for group, children in complete.items() for child in children)
                    selected = {*complete, *named}
                    left_out = len(incomplete)
                else:
                    broken = {entry for entry, _ in incomplete}
                    entries = {parts[0] for parts in files if len(parts) == 2} - broken
                    selected = {parts for parts in files if parts[0] in entries}
                    left_out = len(broken)
            before = (since or {}).get(category, {})
            for parts, status in sorted(files.items()):
                if not kept(category, parts, addon) or (selected is not None and parts not in selected):
                    continue
                path = root.joinpath(*parts)
                if category in SHARED_OBJECTS and not is_shared_object_for_this_machine(path):
                    continue
                if parts in before and before[parts] == sha256(path):
                    continue
                chosen.append((PurePosixPath(category, *parts).as_posix(), path, status))

        artifact_dir.mkdir(parents=True, exist_ok=True)
        archive = artifact_dir / ARCHIVE
        partial_archive = artifact_dir / f".{ARCHIVE}.partial"
        files = {}
        with tarfile.open(partial_archive, "w", format=tarfile.PAX_FORMAT) as tar:
            for name, path, status in chosen:
                member = tarfile.TarInfo(name)
                member.size = status.st_size
                member.mtime = int(status.st_mtime)
                member.mode = 0o755 if status.st_mode & 0o111 else 0o644
                with path.open("rb") as stream:
                    tar.addfile(member, stream)
                files[name] = {"sha256": sha256(path), "bytes": status.st_size}
        partial_archive.rename(archive)
        manifest = dict(extra or {}) | {
            "format": FORMAT,
            "binding": job,
            "archive": {"name": ARCHIVE, "sha256": sha256(archive), "bytes": archive.stat().st_size},
            "files": files,
            "triton_entries_left_out": left_out,
        }
        partial_manifest = artifact_dir / f".{MANIFEST}.partial"
        partial_manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        partial_manifest.rename(artifact_dir / MANIFEST)
    return Saved(len(files), sum(entry["bytes"] for entry in files.values()), left_out)


def load(
    artifact_dir: Path,
    caches: Mapping[str, Path],
    target: DeviceTarget,
    *,
    binding: Mapping[str, object] | None = None,
    packages: Sequence[str] = PACKAGES,
    occupied: Collection[str] = (),
    triton_groups: Mapping[Path, Mapping[str, object]] | None = None,
    incremental: bool = False,
) -> Loaded:
    """Writes the files of the artifact saved for ``target`` and ``binding`` into ``caches``: all of them
    or none. A cache must hold no file, except those of ``occupied`` (a jit directory an installed package
    ships), where a file of the same name must have the same content. ``incremental`` lets every cache hold
    files: one of the artifact's names with the same content stays and counts as present, so loading again
    places nothing, and one with other content refuses the load before any file is placed. ``triton_groups`` maps more artifact
    directories, each holding only complete Triton groups, to the binding each was saved for; they load
    with the first, a group they share once, and a file two of them hold otherwise refuses the load."""
    with refusing():
        roots = cache_roots(caches)
        current = environment(target, packages)
        supplements = ((path, bound, True) for path, bound in (triton_groups or {}).items())
        given = [(artifact_dir, binding, False), *supplements]
        if len({checked_path(Path(path)).resolve() for path, _, _ in given}) != len(given):
            raise ArtifactError("an artifact directory is given twice")
        artifacts = [
            (*checked_archive(Path(path), dict(bound or {}) | current), only) for path, bound, only in given
        ]
        for category, root in roots.items():
            check_load_root(root, may_hold_files=incremental or category in occupied)
        return place(artifacts, roots)


def checked_archive(artifact_dir: Path, binding: dict) -> tuple[Path, dict]:
    """The archive of ``artifact_dir`` and its manifest, saved for ``binding`` and whole."""
    artifact_dir = checked_path(artifact_dir)
    if any((artifact_dir / name).is_symlink() for name in (MANIFEST, ARCHIVE)):
        raise ArtifactError(f"{artifact_dir} holds its manifest or archive as a symlink")
    manifest = read_manifest(artifact_dir)
    check_binding(manifest["binding"], binding)
    archive = artifact_dir / ARCHIVE
    if (
        not archive.is_file()
        or archive.stat().st_size != manifest["archive"].get("bytes")
        or sha256(archive) != manifest["archive"].get("sha256")
    ):
        raise ArtifactError(f"{archive} is missing or does not have the size and sha256 the manifest lists")
    return archive, manifest


def read_manifest(artifact_dir: Path) -> dict:
    """The manifest of ``artifact_dir``, checked for its shape and format."""
    try:
        manifest = json.loads(checked_path(artifact_dir / MANIFEST).read_text())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"no readable {MANIFEST} in {artifact_dir}: {error}") from error
    if not isinstance(manifest, dict):
        raise ArtifactError(f"{MANIFEST} is not an object")
    shape = {"format": int, "binding": dict, "archive": dict, "files": dict}
    for key, kind in shape.items():
        if not isinstance(manifest.get(key), kind):
            raise ArtifactError(f"{MANIFEST} has no {key} {kind.__name__}")
    if manifest["format"] != FORMAT:
        raise ArtifactError(f"{MANIFEST} has format {manifest['format']}, not {FORMAT}")
    if manifest["archive"].get("name") != ARCHIVE:
        raise ArtifactError(f"{MANIFEST} names archive {manifest['archive'].get('name')!r}, not {ARCHIVE}")
    for name, entry in manifest["files"].items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("sha256"), str)
            and isinstance(entry.get("bytes"), int)
        ):
            raise ArtifactError(f"{MANIFEST} lists {name!r} without its sha256 and bytes")
    return manifest


@contextlib.contextmanager
def refusing() -> Iterator[None]:
    try:
        yield
    except (OSError, tarfile.TarError) as error:
        raise ArtifactError(f"{type(error).__name__}: {error}") from error


def cache_roots(caches: Mapping[str, Path]) -> dict[str, Path]:
    unknown = sorted(set(caches) - set(CACHES))
    if unknown:
        raise ArtifactError(f"no cache {', '.join(unknown)}: the caches are {', '.join(CACHES)}")
    return {category: checked_path(Path(caches[category])) for category in CACHES if category in caches}


def environment(target: DeviceTarget, packages: Sequence[str]) -> dict:
    """What a compiled file depends on besides its source: the target, Python, the machine, the packages
    and the compilers' variables other than their cache directories, by digest."""
    if not target.is_complete:
        raise ArtifactError(f"the target {target} does not name an arch and hardware")
    return {
        "arch": target.arch,
        "hardware": target.hardware,
        "python": platform.python_version(),
        "soabi": sysconfig.get_config_var("SOABI"),
        "machine": platform.machine(),
        "packages": installed(packages),
        "key_env": {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in sorted(os.environ.items())
            if name.startswith(KEY_ENV_PREFIXES) and name not in LOCATION_VARIABLES
        },
    }


def check_binding(saved: dict, current: dict) -> None:
    differences = [
        f"{key}: artifact {saved.get(key)!r}, this load {current.get(key)!r}"
        for key in sorted(saved.keys() | current.keys())
        if key != "key_env" and saved.get(key) != current.get(key)
    ]
    saved_env = saved.get("key_env") if isinstance(saved.get("key_env"), dict) else {}
    changed = sorted(
        name
        for name in {*saved_env, *current["key_env"]}
        if saved_env.get(name) != current["key_env"].get(name)
    )
    if changed:
        differences.append(f"key_env: {', '.join(changed)} set or valued otherwise")
    if differences:
        raise ArtifactError("the artifact was saved for another target or job; " + "; ".join(differences))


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


def installed(names: Sequence[str]) -> dict[str, list[dict]]:
    found = {}
    for name in names:
        copies, seen = [], set()
        for distribution in metadata.distributions(name=name):
            where = (str(distribution.locate_file("")), distribution.version)
            if where in seen:
                continue
            seen.add(where)
            copies.append({"version": distribution.version, "source": source(distribution)})
        found[name] = copies
    return found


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


def kept(category: str, parts: tuple[str, ...], addon: str | None) -> bool:
    if parts[-1].endswith(".lock") or any(part.startswith("tmp.pid_") for part in parts):
        return False
    if category == "aklr-kernels":
        return parts[0] != "build_locks"
    if category == "tilelang":
        return parts[0] != "tmp"
    if category == "tvm-ffi":
        return parts == (addon,)
    if category == "aiter-jit":
        return (len(parts) == 1 and parts[0].endswith(".so")) or parts[0] == "flydsl_aot"
    if category == "aiter-root":
        return len(parts) == 3 and parts[0] == "build" and parts[2] == "lib.so"
    if category == "triton":
        return not parts[-1].endswith(".autotune.json")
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


def triton_groups(
    root: Path, files: Mapping[tuple[str, ...], object]
) -> tuple[dict[tuple[str, ...], list[str]], set[tuple[str, ...]]]:
    """The groups of a triton cache whose files are all there, with their file names, and the others."""
    complete, incomplete = {}, set()
    for parts in files:
        if not is_group("triton", parts):
            continue
        group = root.joinpath(*parts)
        try:
            children = group_children(group.read_bytes(), group, parts)
        except (OSError, ArtifactError):
            incomplete.add(parts)
            continue
        if all((parts[0], child) in files for child in children):
            complete[parts] = children
        else:
            incomplete.add(parts)
    return complete, incomplete


def group_children(content: bytes, where: object, parts: tuple[str, ...]) -> list[str]:
    """The file names the group ``parts`` (its directory and name) lists: Triton puts each beside it,
    named by its key. A group names at least one file, and not itself."""
    entry, own_name = parts
    try:
        children = json.loads(content).get("child_paths")
    except (ValueError, AttributeError) as error:
        raise ArtifactError(f"Triton group {where} is not a JSON object") from error
    if isinstance(children, dict):
        for name, path in children.items():
            if not isinstance(path, str) or PurePosixPath(path).parts[-2:] != (entry, name):
                raise ArtifactError(f"Triton group {where} lists {name!r} at {path!r}, not beside the group")
        children = list(children)
    elif not isinstance(children, list):
        raise ArtifactError(f"Triton group {where} has no child_paths object or list")
    for name in children:
        if not isinstance(name, str) or name in ("", ".", "..") or PurePosixPath(name).name != name:
            raise ArtifactError(f"Triton group {where} lists {name!r}, not a file name")
        if name == own_name:
            raise ArtifactError(f"Triton group {where} names itself")
    if not children:
        raise ArtifactError(f"Triton group {where} names no file")
    return children


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def member_parts(name: str, addon: str | None) -> tuple[str, tuple[str, ...]]:
    path = PurePosixPath(name)
    parts = path.parts
    if path.is_absolute() or len(parts) < 2 or any(part in ("", ".", "..") for part in parts) or "\\" in name:
        raise ArtifactError(f"archive member {name!r} is not a plain relative path")
    if parts[0] not in CACHES:
        raise ArtifactError(f"archive member {name!r} is in no cache")
    if not kept(parts[0], parts[1:], addon):
        raise ArtifactError(f"archive member {name!r} is not a file save packs")
    return parts[0], parts[1:]


def check_load_root(root: Path, may_hold_files: bool) -> None:
    if root.is_symlink():
        raise ArtifactError(f"{root} is a symlink")
    for directory, directories, files in os.walk(root):
        for name in directories + files:
            path = Path(directory, name)
            if path.is_symlink():
                raise ArtifactError(f"{path} is a symlink")
            if not may_hold_files and name in files:
                raise ArtifactError(f"{root} already holds files, e.g. {path}: load into a fresh cache")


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
        raise ArtifactError(f"{member.name} does not have the sha256 the manifest lists")
    os.utime(target, (member.mtime, member.mtime))


def relocate_triton_group(group: Path, member: str, final_entry: Path) -> None:
    """Points the group's files at ``final_entry`` and writes it with sorted keys, so the same group
    compares equal however Triton ordered it."""
    content = group.read_bytes()
    names = group_children(content, member, (final_entry.name, group.name))
    missing = [name for name in names if not (group.parent / name).is_file()]
    if missing:
        raise ArtifactError(f"Triton group {member} names missing files: {', '.join(missing)}")
    data = json.loads(content)
    if isinstance(data["child_paths"], dict):
        data["child_paths"] = {
            name: str(final_entry / PurePosixPath(path).name) for name, path in data["child_paths"].items()
        }
    group.write_text(json.dumps(data, sort_keys=True))


Staged = list[tuple[str, tuple[str, ...], Path, dict]]


def is_group(category: str, parts: tuple[str, ...]) -> bool:
    return category == "triton" and len(parts) == 2 and parts[1].startswith("__grp__")


def stage(
    archive: Path, manifest: dict, roots: dict[str, Path], staging: dict[str, Path], index: int
) -> Staged:
    """Extracts ``archive`` under ``index`` in the staging directory of each cache, checking each member."""
    addon = rocm_addon()
    staged: Staged = []
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            expected = manifest["files"].get(member.name)
            if not member.isreg() or expected is None or member.size != expected["bytes"]:
                raise ArtifactError(
                    f"archive member {member.name!r} is not a file the manifest lists with its size"
                )
            category, parts = member_parts(member.name, addon)
            if category not in roots:
                raise ArtifactError(f"archive member {member.name!r} is in {category}, with no directory")
            if category not in staging:
                roots[category].mkdir(parents=True, exist_ok=True)
                staging[category] = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=roots[category]))
            path = staging[category].joinpath(str(index), *parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_member(tar, member, path, expected)
            staged.append((category, parts, path, expected))
    missing = sorted(set(manifest["files"]) - {"/".join((c, *p)) for c, p, _, _ in staged})
    if missing:
        raise ArtifactError(f"{archive} lacks {len(missing)} files the manifest lists, e.g. {missing[0]}")
    return staged


def check_triton_groups(staged: Staged, archive: Path) -> None:
    """A triton groups archive holds complete Triton groups and the files they name, and nothing else."""
    held = {(category, *parts) for category, parts, _, _ in staged}
    named = set()
    for category, parts, path, _ in staged:
        if is_group(category, parts):
            children = group_children(path.read_bytes(), "/".join((category, *parts)), parts)
            named |= {(category, *parts), *((category, parts[0], child) for child in children)}
    if odd := sorted("/".join(parts) for parts in held ^ named):
        raise ArtifactError(f"{archive} holds other than complete Triton groups: {', '.join(odd)}")


def place(artifacts: Sequence[tuple[Path, dict, bool]], roots: dict[str, Path]) -> Loaded:
    """Extracts every artifact into a staging directory in each cache and checks them all, then links each
    file into place once. Groups compare as relocated to the caches, so one saved elsewhere is the same."""
    staging: dict[str, Path] = {}
    chosen: dict[Path, tuple[Path, str, int]] = {}
    groups = 0
    placed: list[Path] = []
    try:
        for index, (archive, manifest, triton_groups_only) in enumerate(artifacts):
            staged = stage(archive, manifest, roots, staging, index)
            if triton_groups_only:
                check_triton_groups(staged, archive)
            for category, parts, path, expected in staged:
                member, final = "/".join((category, *parts)), roots[category].joinpath(*parts)
                digest = expected["sha256"]
                if category in SHARED_OBJECTS and not is_shared_object_for_this_machine(path):
                    raise ArtifactError(f"{member} is not a shared object for {platform.machine()}")
                if is_group(category, parts):
                    relocate_triton_group(path, member, final.parent)
                    digest = sha256(path)
                    groups += final not in chosen
                if final in chosen and chosen[final][1] != digest:
                    raise ArtifactError(f"{archive} and another artifact hold {member} as conflicting files")
                chosen.setdefault(final, (path, digest, expected["bytes"]))
        moves = []
        for final, (path, digest, _) in chosen.items():
            if os.path.lexists(final):
                if final.is_symlink() or not final.is_file() or sha256(final) != digest:
                    raise ArtifactError(f"{final} exists with other content than the artifact's")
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
        for directory in staging.values():
            shutil.rmtree(directory, ignore_errors=True)
    size = sum(entry_bytes for _, _, entry_bytes in chosen.values())
    return Loaded(len(placed), len(chosen) - len(placed), size, groups, artifacts[0][1])
