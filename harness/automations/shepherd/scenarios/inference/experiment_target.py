"""An experiment that Shepherd designs to settle a question. It never counts as a gain."""

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from scenarios.inference.version import is_plugin_path
from scenarios.inference.workload_target import E2E_TARGET_ID, WorkloadTarget

# What each arm runs: the benchmark, the list of calls that AKLR saw, the profiler, or a script that the patch brings.
RUNS = ("measure", "served", "profile", "script")
MAX_ARMS = 8
MAX_REPEATS = 5
ARM_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
ARM_FIELDS = {"name", "remove", "patch", "env"}


@dataclass(frozen=True, kw_only=True)
class ExperimentTarget(WorkloadTarget):
    # What the experiment settles, and what each answer would mean.
    question: str
    run: str = "measure"
    # Versions that differ in one thing each: {"name", "remove": paths to set back to the baseline, "patch": a git diff on
    # the accumulated version, "env": {name: value}}.
    arms: list = field(default_factory=lambda: [{"name": "version"}])
    # Of `measure`, for every arm.
    repeats: int = 1
    # Of `script`: its path in the checkout.
    script: str = ""

    def validate(self):
        super().validate()
        self.check(self.id != E2E_TARGET_ID, "id", "another one than that of the end-to-end step")
        self.check(isinstance(self.question, str) and self.question.strip(), "question", "a text")
        self.check(self.run in RUNS, "run", f"one of {RUNS}")
        self.check(
            isinstance(self.arms, list) and 1 <= len(self.arms) <= MAX_ARMS and all(map(is_arm, self.arms)),
            "arms",
            f'1 to {MAX_ARMS} of {{"name": a slug, "remove": paths, "patch": a git diff, "env": {{name: text}}}}',
        )
        names = [arm["name"] for arm in self.arms]
        self.check(len(set(names)) == len(names), "arms", "arms with different names")
        self.check(self.run != "profile" or len(self.arms) == 1, "arms", "a single one for a profile")
        is_count = type(self.repeats) is int and 1 <= self.repeats <= MAX_REPEATS
        self.check(is_count, "repeats", f"an integer from 1 to {MAX_REPEATS}")
        self.check((self.run == "script") == bool(self.script), "script", "given for the run `script` only")
        path = PurePosixPath(self.script)
        self.check(not path.is_absolute() and ".." not in path.parts, "script", "a path in the checkout")


def is_arm(arm):
    if not isinstance(arm, dict) or not set(arm) <= ARM_FIELDS:
        return False
    texts = [arm.get("name"), arm.get("patch", "")]
    env, removed = arm.get("env", {}), arm.get("remove", [])
    if not isinstance(removed, list) or not all(map(is_plugin_path, removed)):
        return False
    if not all(isinstance(text, str) for text in texts) or not isinstance(env, dict):
        return False
    return bool(ARM_NAME.fullmatch(arm["name"])) and all(isinstance(value, str) for value in env.values())
