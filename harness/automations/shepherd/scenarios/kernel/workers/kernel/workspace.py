"""Prepare the directory that the kernel-campaign skill works in: one directory for every kernel of this machine.

    GROUP_TARGETS=... python workspace.py DIRECTORY

A target that an earlier run of the request worked on continues with what that run saved.
"""

import hashlib
import json
import os
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.worker.reporter import ProgressReporter
from scenarios.kernel.workers.kernel.checkpoint import read_checkpoint, write_checkpoint
from scenarios.kernel.workers.kernel.schema_file import CODE, LANGUAGES, SchemaFile, schema_text
from scenarios.kernel.workers.kernel.target import KernelTarget

# What an agent may leave for the next one. Anything else in the directory is written anew.
KEPT = ("best", "notes.md")


@dataclass(frozen=True)
class Checkpoint:
    """What the earlier runs of a target left."""

    hours_used: float = 0.0
    archive: Path | None = None


def prepare(directory, targets):
    """Write the directory of every target that an agent works on."""
    for target in targets:
        if needs_agent(target):
            prepare_target(directory / target.id, target)


def needs_agent(target):
    return bool(target.schema) and target.simulate is None


def prepare_target(directory, target):
    file = SchemaFile.find(target.schema)
    checkpoint = load_checkpoint(target)
    best = directory / "best"
    best.mkdir(parents=True)
    if checkpoint.archive:
        with tarfile.open(checkpoint.archive) as archive:
            archive.extractall(directory, filter="data")
    else:
        for name, text in read_start(target).items():
            (best / name).write_text(text)
    (directory / "notes.md").touch()
    (directory / "schema.json").write_text(schema_text(file.task(target.points, target.backend)))
    task = {
        "goal": describe_goal(target),
        "op": str(file.path.parents[3]),
        "language": describe_language(target.backend),
        "ranks": target.ranks,
        "hours_left": target.hours and max(0.0, round(target.hours - checkpoint.hours_used, 2)),
        "is_continued": checkpoint.archive is not None,
    }
    (directory / "task.json").write_text(json.dumps(task, indent=2) + "\n")


def describe_goal(target):
    if target.speedup:
        return f"every Point at least {target.speedup}x as fast as AKLR's baseline"
    return "as fast as possible at every Point"


def describe_language(backend):
    language = LANGUAGES.get(backend, backend)
    return {"tlx": "Triton with TLX (`harness/skills/triton-tlx`)", "gluon": "Gluon"}.get(backend, language)


def read_start(target):
    """The files of the kernel to start from, by name. None of them when the agent writes the first one."""
    start = SchemaFile.find_start(target)
    if start is not None:
        return {source["path"]: source["content"] for source in start.kernel["sources"]}
    path = CODE / target.starting_kernel
    if path.is_dir():
        return read_kernel(path)
    # The kernels of the kernel book have other names.
    return {"kernel.py": path.read_text()}


def read_kernel(directory):
    """The regular Python files of a directory, by name. An agent may have written it, so no link is followed."""
    files = [file for file in sorted(directory.glob("*.py")) if file.is_file() and not file.is_symlink()]
    return {file.name: file.read_text() for file in files}


def fingerprint(target):
    """What a saved state depends on. After a change of any of these the target starts over."""
    file = SchemaFile.find(target.schema)
    inputs = [
        # The kind of the state.
        "campaign directory",
        json.dumps(file.task(target.points, target.backend)),
        json.dumps(file.kernel),
        (CODE / "stack.json").read_text(),
        target.backend,
        target.starting_kernel or "",
    ]
    return hashlib.sha256("\0".join(inputs).encode()).hexdigest()


def load_checkpoint(target):
    state, archive = read_checkpoint(target.id) or ({}, None)
    # The time limit counts over all runs of the target, also after it started over.
    can_continue = state.get("fingerprint") == fingerprint(target)
    return Checkpoint(state.get("hours_used", 0.0), archive if can_continue else None)


def save_checkpoint(target, directory, hours_used):
    """Save what the agents left in the target's directory, for a later run."""
    progress = ProgressReporter()
    if not progress.results:
        return
    progress.results.mkdir(exist_ok=True)
    unfinished = progress.results / f"{target.id}.state.tmp"
    with tarfile.open(unfinished, "w:gz") as archive:
        for name in KEPT:
            if (directory / name).exists():
                archive.add(directory / name, name)
    state = {"fingerprint": fingerprint(target), "hours_used": hours_used}
    write_checkpoint(target.id, state, unfinished)


if __name__ == "__main__":
    campaign = Path(sys.argv[1])
    prepare(campaign, [KernelTarget.from_dict(target) for target in json.loads(os.environ["GROUP_TARGETS"])])
    (campaign / "started_at").write_text(str(time.time()))
