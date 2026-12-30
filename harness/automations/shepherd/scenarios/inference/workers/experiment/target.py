"""An experiment that Shepherd designs to settle a question. It never counts as a gain."""

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from scenarios.inference.workers.version import is_changeable
from scenarios.inference.workers.workload import E2E_TARGET_ID, WorkloadTarget

# What each arm runs: the benchmark, the list of calls that AKLR saw, the profiler, a script that the patch brings, or
# the accuracy benchmark.
RUNS = ("measure", "served", "profile", "script", "accuracy")
ARM_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
ARM_FIELDS = {"name", "remove", "patch", "env", "arguments", "kernels", "packages"}
# What the accuracy benchmark cannot run with: it serves the version in the job's own checkout, with its recipe.
NOT_FOR_ACCURACY = {"env", "arguments", "packages"}
# The phases whose steps a profile captures.
PHASES = {"prefill", "decode"}


@dataclass(frozen=True, kw_only=True)
class ExperimentTarget(WorkloadTarget):
    # What the experiment settles, and what each answer would mean.
    question: str
    run: str = "measure"
    # Versions that differ in one thing each: {"name", "remove": paths to set back to the baseline, "patch": a git diff on
    # the accumulated version, "env": {name: value}, "arguments": {serving argument: value}, "kernels": paths of
    # kernels that ended kernel runs delivered, "packages": {installed package: a git diff of it}}.
    arms: list = field(default_factory=lambda: [{"name": "version"}])
    # Of `measure`, for every arm.
    repeats: int = 1
    # Of `script`: its path in the checkout.
    script: str = ""
    # Of `profile`: the steps to capture of a phase, {"prefill": 8, "decode": 64}. None: the round's.
    windows: dict | None = None

    def validate(self):
        super().validate()
        self.check(self.id != E2E_TARGET_ID, "id", "another one than that of the end-to-end step")
        self.check(isinstance(self.question, str) and self.question.strip(), "question", "a text")
        self.check(self.run in RUNS, "run", f"one of {RUNS}")
        self.check(
            isinstance(self.arms, list) and bool(self.arms) and all(map(is_arm, self.arms)),
            "arms",
            'at least one of {"name": a slug, "remove": paths, "patch": a git diff, "env": {name: text}, '
            '"arguments": {name: text}, "kernels": paths, "packages": {name: a git diff}}',
        )
        names = [arm["name"] for arm in self.arms]
        self.check(len(set(names)) == len(names), "arms", "arms with different names")
        is_single = self.run not in ("profile", "accuracy") or len(self.arms) == 1
        self.check(is_single, "arms", "a single one for a profile or the accuracy")
        is_plain = self.run != "accuracy" or not any(NOT_FOR_ACCURACY & set(arm) for arm in self.arms)
        self.check(is_plain, "arms", f"without {sorted(NOT_FOR_ACCURACY)} for the accuracy")
        is_count = type(self.repeats) is int and self.repeats > 0
        self.check(is_count, "repeats", "a positive integer")
        self.check((self.run == "script") == bool(self.script), "script", "given for the run `script` only")
        path = PurePosixPath(self.script)
        self.check(not path.is_absolute() and ".." not in path.parts, "script", "a path in the checkout")
        self.check(
            self.windows is None or self.run == "profile", "windows", "given for the run `profile` only"
        )
        is_windows = self.windows is None or (
            isinstance(self.windows, dict)
            and bool(self.windows)
            and set(self.windows) <= PHASES
            and all(type(steps) is int and steps > 0 for steps in self.windows.values())
        )
        self.check(is_windows, "windows", f"the steps of {sorted(PHASES)}, positive integers")


def is_arm(arm):
    if not isinstance(arm, dict) or not set(arm) <= ARM_FIELDS:
        return False
    texts = [arm.get("name"), arm.get("patch", "")]
    removed, kernels = arm.get("remove", []), arm.get("kernels", [])
    if not all(isinstance(paths, list) and all(map(is_changeable, paths)) for paths in (removed, kernels)):
        return False
    sections = [arm.get(name, {}) for name in ("env", "arguments", "packages")]
    if not all(isinstance(text, str) for text in texts) or not all(map(is_texts, sections)):
        return False
    # AKLR itself is the checkout, which `patch` changes.
    is_installed = all(name.isidentifier() and name != "aklr" for name in arm.get("packages", {}))
    return bool(ARM_NAME.fullmatch(arm["name"])) and is_installed


def is_texts(values):
    return isinstance(values, dict) and all(isinstance(value, str) for value in values.values())
