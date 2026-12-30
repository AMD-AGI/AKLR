"""A version of AKLR to measure: a commit of the request's branch and what a round adds to it."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from common.worker.result import RESULTS_DIRECTORY

# What prepare.py leaves for the other jobs: state.json, the image and the files of the new kernels.
PREPARED = Path("prepared")
CANDIDATES = PREPARED / "candidates"
# The checkout of the accumulated version. Its benchmarks measure, so that every round uses the same ones.
VERSION = Path("version")
# On the request's branch only. AKLR dispatches a kernel only by its measurements, which main gets from CI alone.
MEASURED = Path("measured/schemas")
SETTINGS = Path("measured/settings.json")
# The change that a target wants committed. commit_version.sh reads it.
PATCH = "commit.patch"
# What no request changes, and no delivery holds: the workflows, which run with the repository's permissions, and the
# measurements, which only a round writes.
PROTECTED = (".git", ".github", MEASURED.parts[0])


class StepError(RuntimeError):
    """A check or a program did not pass on the version."""


@dataclass(frozen=True)
class Candidate:
    """A kernel that a run delivered. Without a file of its own in the run, it only measures a committed kernel."""

    run: int
    path: str

    @property
    def name(self):
        return self.path.split("/impls/")[-1].removesuffix(".json")

    @property
    def op(self):
        return self.path.split("/impls/")[0]

    def file(self, kind):
        """Its schema in the artifact `kernels` or, with the measurements, `measured`."""
        return CANDIDATES / str(self.run) / kind / self.path


@dataclass(frozen=True)
class Version:
    commit: str
    kernels: tuple = ()
    # Files without a kernel that WorkloadCli.export_schemas left in VERSION. They do not change what AKLR serves.
    schemas: tuple = ()
    # {"arguments" | "env": {name: value}}, on top of the ones that the commit has.
    settings: dict = field(default_factory=dict)
    # Files or directories to set back to the commit `original`, with their measurements.
    removed: tuple = ()
    original: str = ""
    # A git diff, for an experiment only.
    patch: str = ""
    # (name, git diff) of installed packages, the engine for instance, to run patched copies of. For an experiment only.
    packages: tuple = ()
    # The commit whose measurements it uses, for a version without its own.
    measured_from: str = ""

    def has(self, path):
        """Whether its commit has the path."""
        command = ["git", "cat-file", "-e", f"{self.commit}:{path}"]
        return subprocess.run(command, capture_output=True).returncode == 0

    def with_kernels(self, kernels):
        return replace(self, kernels=(*self.kernels, *kernels))

    def with_schemas(self, schemas):
        return replace(self, schemas=(*self.schemas, *schemas))

    def with_setting(self, setting):
        return replace(self, settings=merge_settings(self.settings, setting))

    def without(self, paths, original):
        """The version without what the request changed at the paths since the commit `original`."""
        return replace(self, removed=(*self.removed, *paths), original=original)

    def with_patch(self, patch):
        return replace(self, patch=patch)

    def with_packages(self, packages):
        return replace(self, packages=(*self.packages, *packages.items()))

    def create(self, directory, confirm=()):
        """Check the version out below the directory. Returns the file that `python3 -m workload` reads.

        `confirm` names the kernels without which a measurement is invalid. grant.json, beside the file, has the
        settings of the version.
        """
        checkout = directory / "checkout"
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", ".", checkout], check=True)
        subprocess.run(["git", "-C", checkout, "checkout", "-q", "--detach", self.commit], check=True)
        self.change(checkout)
        settings_file = checkout / SETTINGS
        kept = json.loads(settings_file.read_text()) if settings_file.is_file() else {}
        settings = merge_settings(kept, self.settings)
        if self.settings:
            settings_file.parent.mkdir(exist_ok=True)
            settings_file.write_text(json.dumps(settings, indent=2) + "\n")
        # The scenario checked the authorization when each setting was requested.
        (directory / "grant.json").write_text(json.dumps(settings))
        version = {
            "checkout": "checkout",
            "new_kernels": [kernel.path for kernel in confirm],
            "overrides": {name: value for values in settings.values() for name, value in values.items()},
        }
        if (checkout / MEASURED).is_dir():
            version["measured"] = f"checkout/{MEASURED}"
        if self.packages:
            version["packages"] = {
                name: str(copy_package(name, patch, directory / "packages")) for name, patch in self.packages
            }
        file = directory / "version.json"
        file.write_text(json.dumps(version))
        return file

    def change(self, checkout):
        """Put into a checkout of the commit what the version has beside it, but its settings and packages."""
        self.take_back(checkout)
        if self.measured_from:
            copy_measurements(self.measured_from, checkout)
        for kernel in self.kernels:
            copy_if_present(kernel.file("kernels"), checkout / kernel.path)
            copy_if_present(kernel.file("measured"), checkout / MEASURED / kernel.path)
        for schema in self.schemas:
            copy_if_present(VERSION / schema, checkout / schema)
        if self.patch:
            apply_patch(checkout, self.patch)

    def take_back(self, checkout):
        """Set the removed paths in the checkout back to what they were."""
        git = ["git", "-C", checkout, "--literal-pathspecs"]
        for path in with_measurements(self.removed):
            subprocess.run([*git, "rm", "-rqf", "--ignore-unmatch", "--", path], check=True)
            if run_git("ls-tree", self.original, "--", path):
                subprocess.run([*git, "checkout", "-q", self.original, "--", path], check=True)


def is_changeable(path):
    """Whether a request may change the path, relative to the checkout: any file but the protected ones."""
    if not isinstance(path, str) or not path:
        return False
    parts = PurePosixPath(path).parts
    return not PurePosixPath(path).is_absolute() and ".." not in parts and parts[0] not in PROTECTED


def with_measurements(paths):
    """The paths, and those of their measured schemas."""
    return [str(place) for path in paths for place in (Path(path), MEASURED / path)]


def copy_measurements(commit, checkout):
    """Copy the commit's measurements of the kernels that the checkout has unchanged."""
    for path in run_git("ls-tree", "-r", "--name-only", commit, "--", MEASURED).splitlines():
        measured = run_git("show", f"{commit}:{path}")
        file = checkout / Path(path).relative_to(MEASURED)
        if file.is_file() and json.loads(file.read_text())["kernel"] == json.loads(measured)["kernel"]:
            (checkout / path).parent.mkdir(parents=True, exist_ok=True)
            (checkout / path).write_text(measured)


def run_git(*arguments):
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


def merge_settings(*settings):
    merged = {}
    for sections in settings:
        for section, values in sections.items():
            merged.setdefault(section, {}).update(values)
    return merged


def target_files(target):
    """Where a target leaves files beside its result. The targets of a run work on different machines."""
    return RESULTS_DIRECTORY / "files" / target.id


def save_patch(target, checkout, added=(".",), base="HEAD"):
    """Save how what is staged in the checkout and the added files differ from the base, as the target's change."""
    if added:
        subprocess.run(["git", "-C", checkout, "add", *added], check=True)
    command = ["git", "-C", checkout, "diff", "--cached", "--binary", "--no-renames", base]
    file = target_files(target) / PATCH
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(subprocess.run(command, check=True, capture_output=True).stdout)


def apply_patch(checkout, patch):
    command = ["git", "-C", checkout, "apply", "-"]
    # A diff needs the end of its last line, which a text often loses.
    done = subprocess.run(command, input=patch.rstrip("\n") + "\n", capture_output=True, text=True)
    if done.returncode:
        raise StepError(f"the patch does not apply: {done.stderr.strip()[-300:]}")


def copy_package(name, patch, directory):
    """Copy an installed package to the directory and patch the copy. Returns the copy, relative to the directory's parent.

    The paths of the patch begin with the package's name. Only the files it changes are copied: the others are links.
    """
    spec = importlib.util.find_spec(name) if name.isidentifier() else None
    if spec is None or not spec.submodule_search_locations:
        raise StepError(f"no package {name} is installed here")
    copy = directory / name
    ignored = shutil.ignore_patterns("__pycache__")
    shutil.copytree(
        next(iter(spec.submodule_search_locations)), copy, copy_function=os.symlink, ignore=ignored
    )
    text = patch.rstrip("\n") + "\n"
    # The copy is in no repository: one that the directory happens to be in would take the paths as its own.
    outside = {**os.environ, "GIT_CEILING_DIRECTORIES": str(directory.resolve().parent)}
    options = {"cwd": directory, "env": outside, "input": text, "capture_output": True, "text": True}
    listed = subprocess.run(["git", "apply", "--numstat", "-"], **options)
    for line in listed.stdout.splitlines():
        path = PurePosixPath(line.split("\t", 2)[2])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != name:
            raise StepError(f"the patch of {name} changes {path}, which is not below {name}/")
        file = directory / path
        if file.is_symlink():
            original = file.resolve()
            file.unlink()
            shutil.copyfile(original, file)
    done = subprocess.run(["git", "apply", "-"], **options)
    if done.returncode:
        raise StepError(f"the patch of {name} does not apply: {done.stderr.strip()[-300:]}")
    return copy.relative_to(directory.parent)


def run_in_version(name, module, *arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    done = subprocess.run(command, cwd=VERSION, stderr=subprocess.PIPE, text=True)
    print(done.stderr, file=sys.stderr, flush=True)
    if done.returncode:
        raise StepError(f"{name} ended with {done.returncode}: {done.stderr.strip()[-300:]}")


def copy_if_present(source, target):
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
