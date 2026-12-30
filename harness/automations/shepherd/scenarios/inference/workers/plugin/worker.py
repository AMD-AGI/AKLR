"""A plugin Worker: an AKLR interface for a hotspot, or another change for it, written by an agent and confirmed on a GPU."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.github import as_code
from common.worker.base import Worker, describe_error
from common.worker.result import Outcome, Result
from scenarios.inference.workers.plugin.check import PluginCheck
from scenarios.inference.workers.plugin.target import PluginTarget
from scenarios.inference.workers.version import VERSION, StepError, save_patch
from scenarios.inference.workers.workload import VersionError, check_workloads


class PluginWorker(Worker[PluginTarget]):
    title = "Plugin worker report"
    target_type = PluginTarget

    def check_plan(self, targets, inputs):
        check_workloads(targets)

    def run_target(self, target):
        try:
            with tempfile.TemporaryDirectory(prefix="aklr-plugin-") as directory:
                schemas = PluginCheck(target, Path(directory)).run()
        except (StepError, VersionError) as error:
            # They say that the interface is not good, not that the check broke down.
            return Result(target=target, outcome=Outcome.UNMET, reason=describe_error(error))
        # Only these: the installation leaves files of its own in the checkout.
        save_patch(target, VERSION, schemas)
        kind, reason = (
            ("interface", "the workload calls it")
            if target.interface
            else ("change", "the workload runs with it")
        )
        details = {"schemas": schemas, "summary": f"{kind} for {target.hotspot['call_site']}"}
        return Result(target=target, outcome=Outcome.SUCCESS, reason=reason, details=details)

    def report_columns(self, target, result):
        details = result.details if result else {}
        return {
            "Hotspot": as_code(target.hotspot["call_site"]),
            "Schemas without a kernel": as_code(", ".join(details.get("schemas", []))),
        }


if __name__ == "__main__":
    sys.exit(PluginWorker().main())
