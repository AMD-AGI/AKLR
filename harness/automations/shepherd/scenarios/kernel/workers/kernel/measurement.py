"""Measure committed kernels, without an agent. AKLR serves no kernel that has no measurement."""

from common.worker.result import Outcome, Result
from scenarios.kernel.workers.kernel.schema_file import SchemaFile
from scenarios.kernel.workers.kernel.target import MAX_MEASURE_HOURS
from scenarios.kernel.workers.kernel.validator import KernelValidator, save_schema


def measure_kernels(target):
    verdicts = KernelValidator(target).measure(target.measure, target.hours or MAX_MEASURE_HOURS)
    rejections = {verdict.path: verdict.rejection for verdict in verdicts if verdict.rejection}
    for verdict in verdicts:
        if not verdict.rejection:
            save_schema("measured", verdict.path, verdict.measured or SchemaFile(verdict.path).text)
    details = {
        "rejections": rejections,
        "points": [point for verdict in verdicts for point in verdict.points],
    }
    # The target asks for the measurements, also of a kernel that is slow or wrong.
    outcome = Outcome.SUCCESS if all(verdict.is_judged for verdict in verdicts) else Outcome.FAILURE
    reason = f"AKLR accepted {len(verdicts) - len(rejections)} of {len(verdicts)} kernels"
    return Result(target=target, outcome=outcome, reason=reason, details=details)
