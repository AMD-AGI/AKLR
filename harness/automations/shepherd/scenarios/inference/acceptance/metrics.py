"""The metrics of a workload, as its benchmark names them, and how two versions compare in each."""

import math
from collections import defaultdict
from statistics import mean

# The pair by which both e2e_perf and AgentX rate a run, as InferenceX does. The first is the goal unless a request names one.
OFFICIAL = {
    "tput_per_gpu": "Throughput per GPU",
    "p90_full_response_intvty": "P90 interactivity",
}
DEFAULT_GOAL = next(iter(OFFICIAL))
HIGHER_IS_BETTER = ("throughput", "tput", "intvty")


def is_higher_better(name):
    """By the benchmarks' way to name what they measure. None for a value that rates nothing, such as a count."""
    if any(word in name for word in HIGHER_IS_BETTER):
        return True
    return False if name.endswith("_ms") else None


def label(name):
    return OFFICIAL.get(name, name)


def measurement(name, value):
    """A measured value as text. The benchmarks name the unit only of a latency."""
    return "-" if value is None else f"{value:,.2f}{' ms' if name.endswith('_ms') else ''}"


def compare_repetitions(repetitions):
    """By concurrency and metric: the `gain` of version B over A, positive when it is better, the `noise`, which is the
    widest spread between repetitions of one version relative to its mean, and the `value` of the newer version.

    `repetitions` is what `python3 -m workload measure` recorded. Without a version B the gains are None, and with one
    repetition the noise.
    """
    values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for repetition in repetitions:
        for point in repetition["points"]:
            for name, value in {**point["raw"], **{name: point.get(name) for name in OFFICIAL}}.items():
                if is_higher_better(name) is not None:
                    values[str(point["conc"])][name][repetition["version"]].append(value)
    return {
        concurrency: {
            name: compare_metric(name, versions)
            for name, versions in metrics.items()
            if all(is_positive(value) for measured in versions.values() for value in measured)
        }
        for concurrency, metrics in values.items()
    }


def compare_metric(name, versions):
    means = {version: mean(measured) for version, measured in versions.items()}
    spreads = [
        (max(measured) - min(measured)) / means[version]
        for version, measured in versions.items()
        if len(measured) > 1
    ]
    change = means["B"] / means["A"] - 1 if "B" in means else None
    gain = change if change is None or is_higher_better(name) else -change
    return {"gain": gain, "noise": max(spreads, default=None), "value": means.get("B", means["A"])}


def is_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def compound(name, gains):
    """The gain in a metric of improvements made one after the other. A latency that falls by 10% twice falls by 19%."""
    sign = 1 if is_higher_better(name) else -1
    return sign * (math.prod(1 + sign * gain for gain in gains) - 1)


def percent(gain):
    """A gain as text. Positive is better, also for a latency."""
    return "-" if gain is None else f"{gain:+.1%}"
