"""What the targets that run a workload share."""

from dataclasses import dataclass

from common.target import Target

# The id of every end-to-end step, so that a request never has two at once. No other target may have it.
E2E_TARGET_ID = "e2e"


@dataclass(frozen=True, kw_only=True)
class WorkloadTarget(Target):
    # <model>/<target>/<framework>/<workload>, as benchmarks/e2e_perf/e2e.yaml defines it.
    workload: str
    concurrency: int

    def validate(self):
        super().validate()
        is_workload = isinstance(self.workload, str) and self.workload.count("/") == 3
        self.check(is_workload, "workload", "<model>/<target>/<framework>/<workload>")
        is_count = type(self.concurrency) is int and self.concurrency > 0
        self.check(is_count, "concurrency", "a positive integer")
