"""One end-to-end step of an inference request: a round, or the final acceptance."""

from dataclasses import dataclass, field

from scenarios.inference.decision import METRICS
from scenarios.inference.version import is_plugin_path
from scenarios.inference.workload_target import E2E_TARGET_ID, WorkloadTarget

# A delivery is accepted like the final version, on the main that it is based on.
MODES = ("round", "acceptance", "delivery")


@dataclass(frozen=True, kw_only=True)
class InferenceTarget(WorkloadTarget):
    mode: str = "round"
    # What to improve. The other metrics must not get worse.
    metric: str = METRICS[0]
    # The gain to reach over the original baseline, 0.1 for 10%. None: as much as possible.
    goal: float | None = None
    # The settings to test in this round, each as {"arguments" | "env": {name: value}}.
    settings: list = field(default_factory=list)
    # Files or directories that the request changed, to set back to the baseline: a kernel that was kept, for example.
    remove: list = field(default_factory=list)
    # The id of the comment in which a person allowed them. None: the issue itself does.
    granted_by: int | None = None
    # Runs without a GPU, on kernels made up here: each one's gain by name, null for one that is not served.
    simulate: dict | None = None

    def validate(self):
        super().validate()
        self.check(self.id == E2E_TARGET_ID, "id", E2E_TARGET_ID)
        self.check(self.mode in MODES, "mode", f"one of {MODES}")
        self.check(self.metric in METRICS, "metric", f"one of {METRICS}")
        self.check(self.goal is None or is_fraction(self.goal), "goal", "a fraction such as 0.1, or null")
        self.check(
            all(map(is_setting, self.settings)), "settings", "single settings with their value as text"
        )
        self.check(self.granted_by is None or type(self.granted_by) is int, "granted_by", "a comment's id")
        self.check(self.mode == "round" or not self.settings, "settings", "empty except for a round")
        is_list = isinstance(self.remove, list) and all(map(is_plugin_path, self.remove))
        self.check(is_list, "remove", "paths below aklr/plugins/ or tests/plugins/")
        self.check(self.mode == "round" or not self.remove, "remove", "empty except for a round")
        gains = self.simulate.values() if isinstance(self.simulate, dict) else [self.simulate]
        self.check(
            all(gain is None or is_fraction(gain) for gain in gains), "simulate", "gains by name, or null"
        )


def is_setting(setting):
    if not isinstance(setting, dict) or len(setting) != 1:
        return False
    ((section, values),) = setting.items()
    is_single = section in ("arguments", "env") and isinstance(values, dict) and len(values) == 1
    return is_single and all(isinstance(value, str) and value for value in values.values())


def is_fraction(value):
    return type(value) in (int, float) and -1 < value < 10
