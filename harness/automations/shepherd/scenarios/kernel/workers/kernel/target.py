"""A kernel to write or to measure: the fields of a kernel Worker's target."""

import json
import math
import re
from dataclasses import dataclass

from common.worker.result import Outcome
from common.worker.target import Target

NODE_DEVICES = 8
# A measurement has to end within its job.
MAX_MEASURE_HOURS = 12
BACKENDS = ("flydsl", "triton", "gluon", "tlx")
FILE = re.compile(r"aklr/plugins/[\w/-]+\.json", re.ASCII)
NAME = re.compile(r"\w+", re.ASCII)
SIMULATED_OUTCOMES = tuple(outcome.value for outcome in Outcome)


def is_schema(value):
    return isinstance(value, str) and bool(NAME.fullmatch(value) or FILE.fullmatch(value))


def is_list_of_files(value):
    if not isinstance(value, list) or not all(
        isinstance(path, str) and FILE.fullmatch(path) for path in value
    ):
        return False
    return 0 < len(set(value)) == len(value)


def is_list_of_points(value):
    if not isinstance(value, list) or not all(isinstance(point, dict) for point in value):
        return False
    distinct = {json.dumps(point, sort_keys=True) for point in value}
    return 0 < len(distinct) == len(value)


def is_list_of_times(value):
    return isinstance(value, list) and all(
        isinstance(point, dict)
        and set(point) == {"axes", "microseconds"}
        and isinstance(point["axes"], dict)
        and type(point["microseconds"]) in (int, float)
        and point["microseconds"] > 0
        for point in value
    )


@dataclass(frozen=True, kw_only=True)
class KernelTarget(Target):
    # The AKLR schema to write a kernel for: its file, or its name for the one without a kernel.
    schema: str = ""
    # Instead of a schema: committed kernel files to measure only, without an agent.
    measure: list | None = None
    # The Points of the schema to write the kernel for, by their axes. None: all of them.
    points: list | None = None
    backend: str = "flydsl"
    # The kernel to start from, in the repository: a schema file that holds one, a kernel.py or its directory. None: the
    # schema's own, if it has one.
    starting_kernel: str | None = None
    # The GPUs the target uses on one node.
    ranks: int = 1
    # The time limit of the optimization over all runs, or of the measurement. None: no limit that a person set.
    hours: float | None = None
    # The speedup over the baseline that every Point must reach. None: optimize until no direction is left.
    speedup: float | None = None
    # What serves the calls today at Points of the target, by the trace, in microseconds a call:
    # [{"axes": {"m": 1}, "microseconds": 345}]. The dashboard compares the new kernel with it.
    served: list | None = None
    # The id of the hotspot that the kernel is for, in an inference request.
    hotspot: str = ""
    # Ends the target this way on a test worker, without a schema, an agent or a kernel.
    simulate: str | None = None

    def validate(self):
        super().validate()
        if self.simulate is not None:
            self.check(self.simulate in SIMULATED_OUTCOMES, "simulate", f"one of {SIMULATED_OUTCOMES}")
        elif self.measure is not None:
            self.check(
                is_list_of_files(self.measure) and not self.schema,
                "measure",
                "distinct kernel files, without a schema",
            )
        else:
            self.check(is_schema(self.schema), "schema", "a name or a file")
        self.check(
            self.starting_kernel is None or isinstance(self.starting_kernel, str),
            "starting_kernel",
            "a path in the repository, or null",
        )
        self.check(isinstance(self.hotspot, str), "hotspot", "the id of a hotspot")
        self.check(self.points is None or is_list_of_points(self.points), "points", "distinct axes, or null")
        self.check(
            self.served is None or is_list_of_times(self.served),
            "served",
            "axes with their microseconds, or null",
        )
        self.check(self.backend in BACKENDS, "backend", f"one of {BACKENDS}")
        self.check(
            type(self.ranks) is int and 1 <= self.ranks <= NODE_DEVICES,
            "ranks",
            f"an integer from 1 to {NODE_DEVICES}",
        )
        max_hours = math.inf if self.measure is None else MAX_MEASURE_HOURS
        self.check(
            self.hours is None or (type(self.hours) in (int, float) and 1 <= self.hours <= max_hours),
            "hours",
            "from 1" if self.measure is None else f"from 1 to {max_hours}",
        )
        self.check(
            self.speedup is None or (type(self.speedup) in (int, float) and 1 <= self.speedup < 100),
            "speedup",
            "a factor from 1, or null",
        )
