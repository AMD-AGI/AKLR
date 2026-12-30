"""The kernel Worker without its agents: which targets can start, how they share machines, what the kernels that the agents
left are worth, and the report."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.github import as_code
from common.worker.base import Worker
from scenarios.kernel.workers.kernel.acceptance import CAMPAIGN, accept_kernel
from scenarios.kernel.workers.kernel.aiter_source import aiter_source
from scenarios.kernel.workers.kernel.measurement import measure_kernels
from scenarios.kernel.workers.kernel.plan_check import check_files
from scenarios.kernel.workers.kernel.schema_file import CODE
from scenarios.kernel.workers.kernel.simulation import simulate
from scenarios.kernel.workers.kernel.target import NODE_DEVICES, KernelTarget

# How many targets share a machine when the plan does not say. An agent holds a GPU for a small part of its time, so
# many kernels share the 8 of a machine.
MACHINE_TARGETS = 24


class KernelWorker(Worker[KernelTarget]):
    title = "Kernel worker report"
    target_type = KernelTarget

    def check_plan(self, targets, inputs):
        aiter_source(CODE, inputs.get("branch"), inputs.get("workload"))
        machine_targets(inputs)
        for target in targets:
            if target.simulate is None:
                check_files(target)

    def group_targets(self, targets, inputs):
        """Fill one machine after the other, in the order of the targets. Those of a machine share its GPUs."""
        size = machine_targets(inputs)
        return [targets[start : start + size] for start in range(0, len(targets), size)]

    def run_targets(self, targets):
        """Judge all at once. gpulock gives each command its GPUs."""
        check_device_variables(targets)
        use = read_gpu_use(CAMPAIGN / "gpu_history.jsonl")
        with ThreadPoolExecutor(NODE_DEVICES) as pool:
            for ended in as_completed([pool.submit(self.attempt, target) for target in targets]):
                result = ended.result()
                yield replace(result, details={**result.details, "gpu_use": use}) if use else result

    def run_target(self, target):
        if target.simulate:
            return simulate(target)
        if target.measure:
            return measure_kernels(target)
        return accept_kernel(target)

    def report_columns(self, target, result):
        details = result.details if result else {}
        speedups = [point["speedup"] for point in details.get("points", []) if point["speedup"]]
        return {
            "Schema": describe_schema(target),
            "Points": len(target.points) if target.points else "all",
            "Goal": describe_goal(target),
            **describe_code_under_work(),
            "Slowest / fastest Point": f"{min(speedups):.3f}x / {max(speedups):.3f}x" if speedups else "-",
            "GPU use of the machine": describe_gpu_use(details.get("gpu_use")),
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
    needed = max(target.ranks for target in targets)
    if rocr_devices is not None and len(rocr_devices.split(",")) < needed:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the {needed} devices a target needs: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each command is given")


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


def read_gpu_use(history):
    """How much of the machine's GPU time the agents' commands held, by gpulock's history. None without one."""
    if not history.is_file():
        return None
    events = [json.loads(line) for line in history.read_text().splitlines()]
    starts = {event["id"]: event for event in events if event["event"] == "start"}
    held = [
        (starts[event["id"]], event["ran"]) for event in events if "ran" in event and event["id"] in starts
    ]
    if not held:
        return None
    begin = min(start["locked"] for start, _ in held)
    end = max(start["locked"] + ran for start, ran in held)
    seconds = sum(len(start["gpus"]) * ran for start, ran in held)
    return {
        "gpus": NODE_DEVICES,
        "gpu_hours": seconds / 3600,
        "share_held": seconds / (NODE_DEVICES * max(end - begin, 1)),
    }


def describe_gpu_use(use):
    if not use:
        return "-"
    return f"{use['share_held']:.0%} of {use['gpus']} GPUs held, {use['gpu_hours']:.1f} GPU hours"


def format_speedup(speedup):
    return f"{speedup:.3f}x" if speedup else "-"


def machine_targets(inputs):
    """How many targets share a machine: what the plan says, or MACHINE_TARGETS. Raises ValueError for another value."""
    text = inputs.get("machine_targets") or str(MACHINE_TARGETS)
    if not text.isdecimal() or int(text) < 1:
        raise ValueError(f"machine_targets must be a positive integer: {text!r}")
    return int(text)


if __name__ == "__main__":
    sys.exit(KernelWorker().main())
