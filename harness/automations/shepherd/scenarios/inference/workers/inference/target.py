"""One end-to-end step of an inference request: a round, or the final acceptance."""

from dataclasses import dataclass, field

from scenarios.inference.acceptance.metrics import DEFAULT_GOAL, is_higher_better
from scenarios.inference.workers.version import is_changeable
from scenarios.inference.workers.workload import E2E_TARGET_ID, WorkloadTarget

# A delivery is accepted like the final version, on the main that it is based on.
MODES = ("round", "acceptance", "delivery")


@dataclass(frozen=True, kw_only=True)
class InferenceTarget(WorkloadTarget):
    mode: str = "round"
    # What to improve: any metric that the workload's benchmark measures.
    metric: str = DEFAULT_GOAL
    # The gain to reach over the original baseline, 0.1 for 10%. None: as much as possible.
    goal: float | None = None
    # What the user accepts for other metrics, by name: {"loss": 0.05} for at most 5% worse than the original baseline, or
    # {"value": 2000} for the worst value in the metric's own unit. `said` quotes the user.
    limits: dict = field(default_factory=dict)
    # The settings to test in this round, each as {"arguments" | "env": {name: value}}.
    settings: list = field(default_factory=list)
    # Files or directories that the request changed, to set back to the baseline: a kernel that was kept, for example.
    remove: list = field(default_factory=list)
    # The kernels to test in this round, by the paths of their files. None: all that ended runs delivered and no round
    # has decided on. Those left out wait for a later round.
    kernels: list | None = None
    # The id of the comment in which a person allowed them. None: the issue itself does.
    granted_by: int | None = None
    # Runs without a GPU, on kernels made up here: each one's gain by name, null for one that is not served.
    simulate: dict | None = None

    def validate(self):
        super().validate()
        self.check(self.id == E2E_TARGET_ID, "id", E2E_TARGET_ID)
        self.check(self.mode in MODES, "mode", f"one of {MODES}")
        self.check(is_metric(self.metric), "metric", "a throughput, an interactivity or a latency in ms")
        is_limited = isinstance(self.limits, dict) and self.metric not in self.limits
        is_limited = is_limited and all(
            is_metric(name) and is_limit(limit) for name, limit in self.limits.items()
        )
        self.check(is_limited, "limits", "for other metrics, a loss or a value, and what the user said")
        self.check(self.goal is None or is_fraction(self.goal), "goal", "a fraction such as 0.1, or null")
        self.check(
            all(map(is_setting, self.settings)), "settings", "single settings with their value as text"
        )
        self.check(self.granted_by is None or type(self.granted_by) is int, "granted_by", "a comment's id")
        self.check(self.mode == "round" or not self.settings, "settings", "empty except for a round")
        is_list = isinstance(self.remove, list) and all(map(is_changeable, self.remove))
        self.check(is_list, "remove", "paths in the repository, none below .github/ or measured/")
        self.check(self.mode == "round" or not self.remove, "remove", "empty except for a round")
        is_named = self.kernels is None or (
            isinstance(self.kernels, list) and all(map(is_changeable, self.kernels))
        )
        self.check(is_named, "kernels", "paths of kernels' files, or null for all")
        self.check(self.mode == "round" or self.kernels is None, "kernels", "null except for a round")
        gains = self.simulate.values() if isinstance(self.simulate, dict) else [self.simulate]
        self.check(
            all(gain is None or is_fraction(gain) for gain in gains), "simulate", "gains by name, or null"
        )


def is_metric(name):
    return isinstance(name, str) and is_higher_better(name) is not None


def is_limit(limit):
    if not isinstance(limit, dict) or not isinstance(limit.get("said"), str) or not limit["said"].strip():
        return False
    bounds = {name: value for name, value in limit.items() if name != "said"}
    if len(bounds) != 1 or not all(type(value) in (int, float) for value in bounds.values()):
        return False
    return 0 <= bounds.get("loss", -1) < 1 or bounds.get("value", 0) > 0


def is_setting(setting):
    if not isinstance(setting, dict) or len(setting) != 1:
        return False
    ((section, values),) = setting.items()
    is_single = section in ("arguments", "env") and isinstance(values, dict) and len(values) == 1
    return is_single and all(isinstance(value, str) and value for value in values.values())


def is_fraction(value):
    return type(value) in (int, float) and -1 < value < 10
