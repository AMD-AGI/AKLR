# SPDX-License-Identifier: MIT
"""A version of AKLR to run: a checkout, and the measured schemas its new kernels need to be served."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from utils.files import read_json, sha256_json
from utils.identity import git_state
from utils.image import KEYS, STACK
from utils.server import execution_env

from workload.definition import Refused

LOADED_VERSION = Path(__file__).with_name("loaded_version.py")
PLUGIN_GROUPS = {"sglang": "sglang.srt.plugins", "vllm": "vllm.general_plugins"}
FIELDS = {"checkout", "measured", "new_kernels", "overrides", "packages"}


def kernel_hash(kernel: dict) -> str:
    """The hash AKLR's trace names a kernel by: the start of KernelSpec.content_hash."""
    sources = [[source["path"], source["content"]] for source in kernel["sources"]]
    return sha256_json({"entry_point": kernel["entry_point"], "sources": sources})[:12]


def tree_digest(directory: Path) -> str:
    """sha256 of every file's path and content under a directory, but Python's caches."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            content = hashlib.sha256(path.read_bytes()).hexdigest()
            digest.update(f"{path.relative_to(directory)}\0{content}\n".encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class Version:
    label: str
    checkout: Path
    measured: Path | None = None
    kernels: list[dict] = field(default_factory=list)  # the new kernels: path, contract and kernel hash
    overrides: dict[str, str] = field(default_factory=dict)
    # Copies of installed packages, the engine for instance, to load in place of the image's: for an experiment.
    packages: dict[str, Path] = field(default_factory=dict)

    def env(self, work: str | Path) -> dict[str, str]:
        """What makes a process load this version, once ``link(work)`` has made its import path."""
        env = {"PYTHONPATH": f"{work}/versions/{self.label}"}
        return {**env, "AKLR_MEASURED_DIR": str(self.measured)} if self.measured else env

    def link(self, work: Path) -> Path:
        """Make a directory that, on PYTHONPATH, is this checkout installed: PYTHONPATH comes before
        site-packages, so its package and its entry points replace those of the AKLR in the image."""
        path = work / "versions" / self.label
        path.mkdir(parents=True)
        (path / "aklr").symlink_to(self.checkout / "aklr")
        for name, directory in self.packages.items():
            (path / name).symlink_to(directory)
        project = tomllib.loads((self.checkout / "pyproject.toml").read_text())["project"]
        metadata = path / "aklr-0.dist-info"
        metadata.mkdir()
        requirements = "".join(f"Requires-Dist: {line}\n" for line in project["dependencies"])
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: aklr\nVersion: 0\n{requirements}")
        (metadata / "entry_points.txt").write_text(
            "".join(
                f"[{group}]\n" + "".join(f"{name} = {value}\n" for name, value in entries.items())
                for group, entries in project["entry-points"].items()
            )
        )
        return path

    def identity(self) -> dict:
        return {
            "checkout": str(self.checkout),
            **git_state(self.checkout),
            "aklr_digest": tree_digest(self.checkout / "aklr"),
            "measured": str(self.measured) if self.measured else None,
            "measured_digest": tree_digest(self.measured) if self.measured else None,
            "new_kernels": self.kernels,
            "overrides": self.overrides,
            "packages": {name: changed_digest(directory) for name, directory in self.packages.items()},
        }


def changed_digest(directory: Path) -> str:
    """sha256 of the files of a package's copy that are its own. The others are links to the image's."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts:
            content = hashlib.sha256(path.read_bytes()).hexdigest()
            digest.update(f"{path.relative_to(directory)}\0{content}\n".encode())
    return digest.hexdigest()


def load(path: Path, label: str) -> Version:
    """Read a version file: {"checkout": dir, "measured": dir, "new_kernels": [paths], "overrides": {name: value},
    "packages": {name: dir}}, all but the checkout optional, directories relative to the file."""
    data = read_json(path)
    if not isinstance(data, dict) or "checkout" not in data or (set(data) - FIELDS):
        raise Refused(f"{path}: a version holds checkout and optionally {sorted(FIELDS - {'checkout'})}")
    checkout = (path.parent / data["checkout"]).resolve()
    for name in ("aklr", "pyproject.toml", "stack.json"):
        if not (checkout / name).exists():
            raise Refused(f"{path}: {checkout} is no AKLR checkout, it has no {name}")
    measured = (path.parent / data["measured"]).resolve() if data.get("measured") else None
    if measured is not None:
        _check_measured(checkout, measured)
    kernels = [_new_kernel(checkout, measured, name) for name in data.get("new_kernels", [])]
    packages = {name: (path.parent / copy).resolve() for name, copy in data.get("packages", {}).items()}
    for name, copy in packages.items():
        if not name.isidentifier() or name == "aklr" or not copy.is_dir():
            raise Refused(f"{path}: {name} is no package to replace, or {copy} is no directory")
    return Version(label, checkout, measured, kernels, data.get("overrides", {}), packages)


def _check_measured(checkout: Path, measured: Path) -> None:
    """AKLR ignores a measured file the checkout does not hold, and serves the measured file's own kernel."""
    files = [path.relative_to(measured) for path in sorted(measured.rglob("*.json"))]
    if not files:
        raise Refused(f"{measured} holds no measured schema")
    for file in files:
        if not (checkout / file).is_file():
            raise Refused(f"{measured} measures {file}, which {checkout} does not hold")
        if read_json(measured / file)["kernel"] != read_json(checkout / file)["kernel"]:
            raise Refused(f"{measured}/{file} measures another kernel than {checkout} holds")


def _new_kernel(checkout: Path, measured: Path | None, name: str) -> dict:
    if not (checkout / name).is_file():
        raise Refused(f"{checkout} does not hold the new kernel {name}")
    has_measured_file = measured is not None and (measured / name).is_file()
    schema = read_json((measured if has_measured_file else checkout) / name)
    if not any("speedup" in workload for workload in schema["workloads"]):
        raise Refused(f"{name} has no measured schema, so AKLR would fall back without a word")
    return {"path": name, "contract": schema["contract_id"], "kernel": kernel_hash(schema["kernel"])}


def check_stack(version: Version, plan: dict) -> None:
    """The run has one image, this checkout's: a version made for another one is not measured on it."""
    pins = [KEYS[plan["framework"]["id"]]]
    if plan["recipe"].get("aiter") == "stack":
        pins.append("aiter")
    ours, theirs = read_json(STACK), read_json(version.checkout / "stack.json")
    for pin in pins:
        if ours[pin] != theirs[pin]:
            raise Refused(
                f"version {version.label} pins {pin} {theirs[pin]}, the workload runs on {ours[pin]}"
            )


def loaded(version: Version, framework: str, env: dict[str, str]) -> dict:
    """The files a process with the server's environment loads AKLR and its plugins from, all in the checkout."""
    done = subprocess.run(
        # -P: as in the server, this directory's modules are not on the import path
        [
            sys.executable,
            "-P",
            str(LOADED_VERSION),
            PLUGIN_GROUPS[framework],
            "aiter.plugins",
            "--",
            *version.packages,
        ],
        env={**execution_env(), **env},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"version {version.label} does not load: {done.stderr.strip()[-2000:]}")
    files = json.loads(done.stdout.splitlines()[-1])
    for file in (files["aklr"], *files["entry_points"].values()):
        if not Path(file).is_relative_to(version.checkout):
            raise RuntimeError(f"version {version.label} loads AKLR from {file}, not from {version.checkout}")
    for name, copy in version.packages.items():
        if Path(files["packages"][name]).resolve() != copy:
            raise RuntimeError(
                f"version {version.label} loads {name} from {files['packages'][name]}, not from {copy}"
            )
    return files
