"""A plugin campaign: an AKLR interface for a hotspot, written by an agent and confirmed on a GPU."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import as_code
from common.result import Outcome, Result
from common.scenario import Scenario, describe_error
from scenarios.inference.plugin_check import PluginCheck
from scenarios.inference.plugin_target import PluginTarget
from scenarios.inference.version import VERSION, StepError, save_patch
from scenarios.inference.workload_cli import VersionError, check_workload


class PluginScenario(Scenario[PluginTarget]):
    title = "Plugin campaign report"
    target_type = PluginTarget
    max_targets = 1

    def check_plan(self, targets, inputs):
        (target,) = targets
        check_workload(target)

    def run_target(self, target):
        try:
            with tempfile.TemporaryDirectory(prefix="aklr-plugin-") as directory:
                schemas = PluginCheck(target, Path(directory)).run()
        except (StepError, VersionError) as error:
            # They say that the interface is not good, not that the check broke down.
            return Result(target=target, outcome=Outcome.UNMET, reason=describe_error(error))
        # Only these: the installation leaves files of its own in the checkout.
        save_patch(VERSION, schemas)
        details = {"schemas": schemas, "summary": f"interface for {target.hotspot['call_site']}"}
        return Result(target=target, outcome=Outcome.SUCCESS, reason="the workload calls it", details=details)

    def report_columns(self, target, result):
        details = result.details if result else {}
        return {
            "Hotspot": as_code(target.hotspot["call_site"]),
            "Schemas without a kernel": as_code(", ".join(details.get("schemas", []))),
        }


if __name__ == "__main__":
    sys.exit(PluginScenario().main())
