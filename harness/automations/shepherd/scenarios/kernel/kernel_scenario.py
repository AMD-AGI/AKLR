"""A kernel campaign: which targets can start, how they share GPU nodes, how each is carried out, and the report."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import as_code
from common.scenario import Scenario
from scenarios.kernel.aiter_source import aiter_source
from scenarios.kernel.kernel_campaign import MODEL, KernelCampaign
from scenarios.kernel.kernel_target import NODE_DEVICES, KernelTarget
from scenarios.kernel.measurement import measure_kernels
from scenarios.kernel.model_proxy import start_model_proxy
from scenarios.kernel.plan_check import check_files
from scenarios.kernel.schema_file import CODE
from scenarios.kernel.simulation import simulate


class KernelScenario(Scenario[KernelTarget]):
    title = "Kernel campaign report"
    target_type = KernelTarget

    def check_plan(self, targets, inputs):
        aiter_source(CODE, inputs.get("branch"), inputs.get("workload"))
        for target in targets:
            if target.simulate is None:
                check_files(target)

    def group_targets(self, targets):
        """Fill one node after the other, in the order of the targets.

        Where a runner with a single GPU exists, a target that needs no more has a job of its own on it.
        """
        has_single_gpu_runner = bool(os.environ.get("SINGLE_GPU_RUNNER"))
        alone = [target for target in targets if has_single_gpu_runner and target.ranks == 1]
        nodes = []
        for target in targets:
            if target in alone:
                continue
            if not nodes or sum(other.ranks for other in nodes[-1]) + target.ranks > NODE_DEVICES:
                nodes.append([])
            nodes[-1].append(target)
        return nodes + [[target] for target in alone]

    def run_targets(self, targets):
        """All at once, each on GPUs of its own."""
        check_device_variables(targets)
        self.devices = {target.id: devices for target, devices in assign_devices(targets)}
        # Taken out of the environment, so that no process started from here inherits it. The sandbox hides the original.
        model_key = os.environ.pop("MODEL_API_KEY", "")
        needs_model = any(target.schema for target in targets)
        self.model_url = (
            start_model_proxy(os.environ["MODEL_BASE_URL"], model_key, MODEL) if needs_model else ""
        )
        with ThreadPoolExecutor(NODE_DEVICES) as pool:
            for ended in as_completed([pool.submit(self.attempt, target) for target in targets]):
                yield ended.result()

    def run_target(self, target):
        devices = self.devices[target.id]
        if target.simulate:
            return simulate(target, devices)
        if target.measure:
            return measure_kernels(target, devices)
        return KernelCampaign(target, devices, self.model_url).run()

    def report_columns(self, target, result):
        details = result.details if result else {}
        speedups = [point["speedup"] for point in details.get("points", []) if point["speedup"]]
        return {
            "Schema": describe_schema(target),
            "Points": len(target.points) if target.points else "all",
            "Goal": describe_goal(target),
            **describe_code_under_work(),
            "Slowest / fastest Point": f"{min(speedups):.3f}x / {max(speedups):.3f}x" if speedups else "-",
        }

    def report_details(self, target, result):
        """Every Point's accuracy and speedups from the independent validation, and why it rejected a measured kernel."""
        details = result.details if result else {}
        points = [
            describe_point(
                target,
                point["kernel"],
                as_code(json.dumps(point["axes"])),
                point["accuracy"],
                point["speedup"],
                point["over_served"],
            )
            for point in details.get("points", [])
        ]
        rejections = details.get("rejections", {}).items()
        return points + [describe_point(target, path, "all", as_code(reason)) for path, reason in rejections]


def describe_point(target, kernel, point, verdict, speedup=None, over_served=None):
    return {
        "Target": target.id,
        "Kernel": as_code(kernel),
        "Point": point,
        "Verdict": verdict,
        "Over the baseline": format_speedup(speedup),
        "Over the served kernel": format_speedup(over_served),
    }


def check_device_variables(targets):
    rocr_devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    needed = sum(target.ranks for target in targets)
    if rocr_devices is not None and len(rocr_devices.split(",")) < needed:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the {needed} devices the targets need: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each target is given")


def assign_devices(targets):
    """Give every target the node's next free devices."""
    assignments = []
    next_device = 0
    for target in targets:
        assignments.append((target, list(range(next_device, next_device + target.ranks))))
        next_device += target.ranks
    return assignments


def describe_schema(target):
    if target.simulate:
        return "simulated, no kernel"
    if target.measure:
        return f"{len(target.measure)} kernel files"
    return as_code(target.schema)


def describe_code_under_work():
    """The branch that the kernels are written on, when it is not the commit of the run."""
    branch = os.environ.get("CODE_BRANCH")
    return {"Code": as_code(f"{branch} at {os.environ['CODE_COMMIT']}")} if branch else {}


def describe_goal(target):
    if target.measure:
        return "measured"
    return f"every Point {target.speedup}x" if target.speedup else "as fast as possible"


def format_speedup(speedup):
    return f"{speedup:.3f}x" if speedup else "-"


if __name__ == "__main__":
    sys.exit(KernelScenario().main())
