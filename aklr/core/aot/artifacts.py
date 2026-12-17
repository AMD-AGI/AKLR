# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.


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

from aklr.core.aot._backends.triton import _check_triton_groups
from aklr.core.aot.compilation import ArtifactError, CachePolicy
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


ARCHIVE = "aot-cache.tar"
MANIFEST = "manifest.json"
CACHES = tuple(cache for policy in CachePolicy.all() for cache in policy.caches)
PACKAGES = tuple(package for policy in CachePolicy.all() for package in policy.packages)

Snapshot = Mapping[tuple[str, ...], str]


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


Staged = list[tuple[str, tuple[str, ...], Path, dict]]


def checked_path(path: Path) -> Path:
    path = path.absolute()
    component = Path(path.anchor)
    for part in path.parts[1:]:
        if part == ".." and component.exists() and not component.is_dir():
            raise ArtifactError(f"{component} is not a directory")
        component = component.parent if part == ".." else component / part
        if component.is_symlink():
            raise ArtifactError(f"{component} is a symlink")
    return component


def snapshot(directory: Path) -> Snapshot:
    directory = checked_path(directory)
    return {parts: sha256(directory.joinpath(*parts)) for parts in regular_files(directory)}


def regular_files(root: Path) -> dict[tuple[str, ...], os.stat_result]:
    found = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory, name)
            status = path.lstat()
            if stat.S_ISREG(status.st_mode):
                found[path.relative_to(root).parts] = status
    return found


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextlib.contextmanager
def refusing() -> Iterator[None]:
    try:
        yield
    except (OSError, tarfile.TarError) as error:
        raise ArtifactError(f"{type(error).__name__}: {error}") from error


def read_manifest(artifact_dir: Path) -> dict:
    try:
        manifest = json.loads(checked_path(artifact_dir / MANIFEST).read_text())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"no readable {MANIFEST} in {artifact_dir}: {error}") from error
    if not isinstance(manifest, dict):
        raise ArtifactError(f"{MANIFEST} is not an object")
    shape = {"binding": dict, "archive": dict, "files": dict}
    for key, kind in shape.items():
        if not isinstance(manifest.get(key), kind):
            raise ArtifactError(f"{MANIFEST} has no {key} {kind.__name__}")
    if "format" in manifest and manifest["format"] != 3:
        raise ArtifactError(f"{MANIFEST} has unsupported legacy format {manifest['format']}")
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


class _CacheFiles:
    def __init__(self, caches: Mapping[str, Path]) -> None:
        self.policies = CachePolicy.all()
        self.excluded_env = {
            name for backend in self.policies for name in (*backend.caches.values(), *backend.excluded_env)
        }
        self.owners: dict[str, type[CachePolicy]] = {}
        for policy in self.policies:
            for name in policy.caches:
                if name in self.owners:
                    raise ArtifactError(f"cache {name} has multiple owners")
                self.owners[name] = policy
        if unknown := sorted(caches.keys() - self.owners.keys()):
            raise ArtifactError(f"no cache {', '.join(unknown)}: the caches are {', '.join(self.owners)}")
        self.roots = {name: checked_path(Path(root)) for name, root in caches.items()}

    @property
    def packages(self) -> tuple[str, ...]:
        return tuple(package for policy in self.policies for package in policy.packages)

    def environment(self, target: DeviceTarget, packages: Sequence[str] | None) -> dict:
        if not target.is_complete:
            raise ArtifactError(f"the target {target} does not name an arch and hardware")
        prefixes = tuple(prefix for backend in self.policies for prefix in backend.prefixes)
        found = {}
        for name in self.packages if packages is None else packages:
            copies, seen = [], set()
            for distribution in metadata.distributions(name=name):
                where = (str(distribution.locate_file("")), distribution.version)
                if where in seen:
                    continue
                seen.add(where)
                text = distribution.read_text("direct_url.json")
                try:
                    source = json.loads(text) if text else None
                except ValueError:
                    source = {"unreadable": text}
                if isinstance(source, dict) and str(source.get("url", "")).startswith("file:"):
                    del source["url"]
                copies.append({"version": distribution.version, "source": source})
            found[name] = copies
        return {
            "arch": target.arch,
            "hardware": target.hardware,
            "python": platform.python_version(),
            "soabi": sysconfig.get_config_var("SOABI"),
            "machine": platform.machine(),
            "packages": found,
            "key_env": {
                name: hashlib.sha256(value.encode()).hexdigest()
                for name, value in sorted(os.environ.items())
                if name.startswith(prefixes) and name not in self.excluded_env
            },
        }

    def check_binding(self, saved: dict, current: dict) -> None:
        differences = [
            f"{key}: artifact {saved.get(key)!r}, this load {current.get(key)!r}"
            for key in sorted(saved.keys() | current.keys())
            if key != "key_env" and saved.get(key) != current.get(key)
        ]
        saved_env = saved.get("key_env") if isinstance(saved.get("key_env"), dict) else {}
        changed = sorted(
            name
            for name in (saved_env.keys() | current["key_env"].keys()) - self.excluded_env
            if saved_env.get(name) != current["key_env"].get(name)
        )
        if changed:
            differences.append(f"key_env: {', '.join(changed)} set or valued otherwise")
        if differences:
            raise ArtifactError("the artifact was saved for another target or job; " + "; ".join(differences))

    def check_destinations(self, occupied: Collection[str], incremental: bool) -> None:
        for category, root in self.roots.items():
            for directory, directories, files in os.walk(root):
                for name in directories + files:
                    path = Path(directory, name)
                    if path.is_symlink():
                        raise ArtifactError(f"{path} is a symlink")
                    if not incremental and category not in occupied and name in files:
                        raise ArtifactError(
                            f"{root} already holds files, e.g. {path}: load into a fresh cache"
                        )

    def select(
        self, since: Mapping[str, Snapshot], triton_groups_only: bool
    ) -> tuple[list[tuple[str, Path, os.stat_result]], int]:
        if triton_groups_only and set(self.roots) != {"triton"}:
            raise ArtifactError("triton_groups_only saves only the triton cache")
        chosen, left_out = [], 0
        for category, root in self.roots.items():
            policy = self.owners[category]
            files = regular_files(root)
            selected, omitted = policy.select(root, files, triton_groups_only)
            left_out += omitted
            before = since.get(category, {})
            for parts, status in sorted(files.items()):
                if parts not in selected or not policy.keeps(category, parts):
                    continue
                path = root.joinpath(*parts)
                if not policy.compatible(category, path):
                    continue
                if parts in before and before[parts] == sha256(path):
                    continue
                chosen.append((PurePosixPath(category, *parts).as_posix(), path, status))

        return chosen, left_out

    def stage(self, archive: Path, manifest: dict, staging: dict[str, Path], index: int) -> Staged:
        staged: Staged = []
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                expected = manifest["files"].get(member.name)
                if not member.isreg() or expected is None or member.size != expected["bytes"]:
                    raise ArtifactError(
                        f"archive member {member.name!r} is not a file the manifest lists with its size"
                    )
                name = member.name
                parts = PurePosixPath(name).parts
                if (
                    name.startswith("/")
                    or len(parts) < 2
                    or ".." in parts
                    or "\\" in name
                    or "/".join(parts) != name
                ):
                    raise ArtifactError(f"archive member {name!r} is not a plain relative path")
                category, parts = parts[0], parts[1:]
                if category not in self.owners:
                    raise ArtifactError(f"archive member {name!r} is in no cache")
                if not self.owners[category].keeps(category, parts):
                    raise ArtifactError(f"archive member {name!r} is not a file save packs")
                if category not in self.roots:
                    raise ArtifactError(f"archive member {member.name!r} is in {category}, with no directory")
                if category not in staging:
                    self.roots[category].mkdir(parents=True, exist_ok=True)
                    staging[category] = Path(
                        tempfile.mkdtemp(prefix=".aklr-restore-", dir=self.roots[category])
                    )
                path = staging[category].joinpath(str(index), *parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_member(tar, member, path, expected)
                if not self.owners[category].compatible(category, path):
                    raise ArtifactError(f"{name} is incompatible with {platform.machine()}")
                staged.append((category, parts, path, expected))
        missing = sorted(set(manifest["files"]) - {"/".join((c, *p)) for c, p, _, _ in staged})
        if missing:
            raise ArtifactError(f"{archive} lacks {len(missing)} files the manifest lists, e.g. {missing[0]}")
        return staged

    @staticmethod
    def write_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path, expected: dict) -> None:
        digest = hashlib.sha256()
        source_stream = tar.extractfile(member)
        descriptor = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o755 if member.mode & 0o111 else 0o644,
        )
        with os.fdopen(descriptor, "wb") as stream:
            while block := source_stream.read(1 << 20):
                digest.update(block)
                stream.write(block)
        if digest.hexdigest() != expected["sha256"]:
            raise ArtifactError(f"{member.name} does not have the sha256 the manifest lists")
        os.utime(target, (member.mtime, member.mtime))

    def place(self, artifacts: Sequence[tuple[Path, dict, bool]]) -> Loaded:
        staging: dict[str, Path] = {}
        chosen: dict[Path, tuple[Path, str, int]] = {}
        groups = 0
        placed: list[Path] = []
        try:
            for index, (archive, manifest, triton_groups_only) in enumerate(artifacts):
                staged = self.stage(archive, manifest, staging, index)
                if triton_groups_only:
                    _check_triton_groups(staged, archive)
                for category, parts, path, expected in staged:
                    member, final = "/".join((category, *parts)), self.roots[category].joinpath(*parts)
                    digest = expected["sha256"]
                    if self.owners[category].relocate(path, member, final):
                        digest = sha256(path)
                        groups += final not in chosen
                    if final in chosen and chosen[final][1] != digest:
                        raise ArtifactError(
                            f"{archive} and another artifact hold {member} as conflicting files"
                        )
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


def save(
    artifact_dir: Path,
    caches: Mapping[str, Path],
    target: DeviceTarget,
    *,
    binding: Mapping[str, object] | None = None,
    packages: Sequence[str] | None = None,
    since: Mapping[str, Snapshot] | None = None,
    extra: Mapping[str, object] | None = None,
    triton_groups_only: bool = False,
) -> Saved:
    with refusing():
        artifact_dir = checked_path(artifact_dir)
        cache = _CacheFiles(caches)
        if artifact_dir.exists() and any(artifact_dir.iterdir()):
            raise ArtifactError(f"{artifact_dir} is not empty")
        job = dict(binding or {})
        compatibility = cache.environment(target, packages)
        reserved = {"format", "binding", "archive", "files", "triton_entries_left_out"}
        if overlap := sorted(job.keys() & compatibility.keys()) + sorted((extra or {}).keys() & reserved):
            raise ValueError(f"the binding or extra sets {', '.join(overlap)}, which save sets")
        job |= compatibility
        chosen, left_out = cache.select(since or {}, triton_groups_only)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=artifact_dir) as directory:
            archive = Path(directory, ARCHIVE)
            files = {}
            with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
                for name, path, status in chosen:
                    member = tarfile.TarInfo(name)
                    member.size = status.st_size
                    member.mtime = int(status.st_mtime)
                    member.mode = 0o755 if status.st_mode & 0o111 else 0o644
                    with path.open("rb") as stream:
                        tar.addfile(member, stream)
                    files[name] = {"sha256": sha256(path), "bytes": status.st_size}
            manifest = dict(extra or {}) | {
                "binding": job,
                "archive": {"name": ARCHIVE, "sha256": sha256(archive), "bytes": archive.stat().st_size},
                "files": files,
                "triton_entries_left_out": left_out,
            }
            manifest_file = Path(directory, MANIFEST)
            manifest_file.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            os.link(archive, artifact_dir / ARCHIVE)
            try:
                os.link(manifest_file, artifact_dir / MANIFEST)
            except BaseException:
                (artifact_dir / ARCHIVE).unlink(missing_ok=True)
                raise
    return Saved(len(files), sum(entry["bytes"] for entry in files.values()), left_out)


def load(
    artifact_dir: Path,
    caches: Mapping[str, Path],
    target: DeviceTarget,
    *,
    binding: Mapping[str, object] | None = None,
    packages: Sequence[str] | None = None,
    occupied: Collection[str] = (),
    triton_groups: Mapping[Path, Mapping[str, object]] | None = None,
    incremental: bool = False,
) -> Loaded:
    with refusing():
        cache = _CacheFiles(caches)
        current = cache.environment(target, packages)
        artifacts = []
        seen = set()
        for path, bound in [(artifact_dir, binding), *(triton_groups or {}).items()]:
            directory = checked_path(Path(path))
            if directory in seen:
                raise ArtifactError("an artifact directory is given twice")
            seen.add(directory)
            archive = directory / ARCHIVE
            if archive.is_symlink():
                raise ArtifactError(f"{archive} is a symlink")
            manifest = read_manifest(directory)
            cache.check_binding(manifest["binding"], dict(bound or {}) | current)
            info = manifest["archive"]
            if (
                not archive.is_file()
                or archive.stat().st_size != info.get("bytes")
                or sha256(archive) != info.get("sha256")
            ):
                raise ArtifactError(
                    f"{archive} is missing or does not have the size and sha256 the manifest lists"
                )
            artifacts.append((archive, manifest, len(seen) > 1))
        cache.check_destinations(occupied, incremental)
        return cache.place(artifacts)
