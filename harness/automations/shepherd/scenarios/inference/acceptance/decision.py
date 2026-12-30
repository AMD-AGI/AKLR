"""The fixed rules of an end-to-end round: what is kept, and when the request goes to final acceptance."""

from dataclasses import dataclass, field

from scenarios.inference.acceptance.metrics import OFFICIAL, compound, is_higher_better, percent

# A gain within this many times the noise is measured again before it decides.
CLOSE_TO_NOISE = 2
MAX_ROUNDS_WITHOUT_IMPROVEMENT = 2


@dataclass(frozen=True)
class Comparison:
    """How much better a version is than another in each metric, as a fraction. Negative is worse.

    The goal and the official metrics decide, with the limits that the user set. Every other metric is only reported.
    """

    metric: str  # the one the goal is about
    gains: dict
    noise: dict
    values: dict = field(default_factory=dict)
    # The gains over the original baseline.
    total_gains: dict = field(default_factory=dict)
    # By metric, {"loss": the most it may lose over the original baseline} or {"value": the worst value it may have}.
    limits: dict = field(default_factory=dict)
    # Whether it judges the finished version, which has to meet a limit that the baseline misses.
    is_final: bool = False

    @property
    def gain(self):
        return self.gains[self.metric]

    @property
    def is_improved(self):
        return self.gain > self.noise[self.metric]

    @property
    def is_better(self):
        return self.is_improved and not self.objection

    @property
    def worse_metrics(self):
        """Those that decide and are worse beyond the noise."""
        return [name for name in judged_metrics(self.metric, self.limits) if self._is_worse(name)]

    @property
    def broken_limits(self):
        return [name for name, limit in self.limits.items() if self._breaks(name, limit)]

    @property
    def trade_offs(self):
        """The official metrics that a better version costs, and for which the user set no limit."""
        if not self.is_improved or self.broken_limits:
            return []
        return [name for name in self.worse_metrics if name not in self.limits]

    @property
    def objection(self):
        """Why the version is not kept as it is, or None."""
        if self.broken_limits:
            return f"breaks the limit of {', '.join(self.broken_limits)}"
        if self.trade_offs:
            return f"a trade-off for the user: better in {self.metric}, worse in {', '.join(self.trade_offs)}"
        if self.worse_metrics and not self.is_improved:
            return f"worse beyond the noise: {', '.join(self.worse_metrics)}"
        return None

    @property
    def also_worse(self):
        """The metrics that do not decide and are clearly worse, with their gains."""
        others = self.gains.keys() - judged_metrics(self.metric, self.limits)
        return {name: self.gains[name] for name in sorted(others) if self._is_worse(name, CLOSE_TO_NOISE)}

    @property
    def is_close_to_noise(self):
        return any(
            abs(self.gains[name]) < CLOSE_TO_NOISE * self.noise[name]
            for name in judged_metrics(self.metric, self.limits)
            if name == self.metric or self.gains[name] < 0
        )

    def _is_worse(self, name, times=1):
        return self.gains[name] < -times * self.noise[name]

    def _breaks(self, name, limit):
        if "loss" in limit:
            return self.total_gains[name] < -(limit["loss"] + self.noise[name])
        value, bound = self.values[name], limit["value"]
        is_beyond = value < bound if is_higher_better(name) else value > bound
        return is_beyond and (self.is_final or self.gains[name] < 0)


def judged_metrics(metric, limits):
    """The goal, the official metrics and those with a limit, each once."""
    return list(dict.fromkeys([metric, *OFFICIAL, *limits]))


def check_measured(target, measured):
    """Raise ValueError unless the benchmark measured everything that decides."""
    missing = [name for name in judged_metrics(target.metric, target.limits) if name not in measured]
    if missing:
        raise ValueError(f"the benchmark did not measure {', '.join(missing)}, only {', '.join(measured)}")


def compare(target, measured, noise, earlier_gains=None, is_final=False):
    """The comparison of a measurement, with the larger of its own noise and the baseline's.

    `earlier_gains` are those of the version it was measured against, over the original baseline.
    """
    check_measured(target, measured)
    gains = {name: result["gain"] for name, result in measured.items()}
    earlier_gains = earlier_gains or {}
    return Comparison(
        metric=target.metric,
        gains=gains,
        noise={name: max(noise.get(name, 0), result["noise"] or 0) for name, result in measured.items()},
        values={name: result["value"] for name, result in measured.items()},
        total_gains={
            name: compound(name, [earlier_gains.get(name, 0), gain]) for name, gain in gains.items()
        },
        limits=target.limits,
        is_final=is_final,
    )


def decide(comparison, is_group=False, must_gain=False):
    """Whether the new version is kept, and why. `is_group`: it has several kernels, which can be measured one by one."""
    if comparison.objection:
        return False, comparison.objection
    if is_group and not comparison.is_improved:
        # One that is worse could hide behind the others.
        return False, "no gain together: measured one by one"
    if must_gain and comparison.gain <= 0:
        return False, "no gain by itself"
    return True, "better" if comparison.is_improved else "not worse, the gain is within the noise"


def decide_setting(comparisons):
    """The comparison that counts, whether the setting is kept, and why. It has to be better twice, because it changes what
    the user deploys."""
    if len(comparisons) > 1 and all(comparison.is_better for comparison in comparisons):
        return min(comparisons, key=lambda comparison: comparison.gain), True, "better"
    last = comparisons[-1]
    return last, False, last.objection or "not better beyond the noise in two measurements"


def judge_improvement(metric, noise, trials, earlier_without):
    """Whether the kernels and settings of a round improved the goal, None when nothing was measured, and how many rounds
    in a row did not."""
    measured = [trial for trial in trials if trial["gains"]]
    if not measured:
        return None, earlier_without
    gain = compound(metric, [trial["gains"][metric] for trial in measured if trial["kept"]])
    is_improved = gain > noise[metric]
    return is_improved, 0 if is_improved else earlier_without + 1


def dashboard_columns(round_number, total_gain, goal):
    """The scenario's own columns in the dashboard."""
    return {
        "Round": round_number,
        "Total gain": percent(total_gain),
        "To the goal": "-" if goal is None else f"{max(goal - total_gain, 0):.1%}",
    }


def next_step(total_gain, goal, rounds_without_improvement):
    if goal is not None and total_gain >= goal:
        return "final acceptance: the goal is reached"
    if rounds_without_improvement >= MAX_ROUNDS_WITHOUT_IMPROVEMENT:
        return f"diagnose again: {rounds_without_improvement} rounds in a row without improvement"
    return "the next hotspots"
