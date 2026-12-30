"""Judge the kernel that the agents left for a target, in a clean copy that they never reached."""

import json
import time
from pathlib import Path, PurePosixPath

from common.worker.result import Outcome, Result
from scenarios.kernel.workers.kernel.schema_file import ROOT, SchemaFile, schema_text
from scenarios.kernel.workers.kernel.validator import CampaignError, KernelValidator, save_schema
from scenarios.kernel.workers.kernel.workspace import (
    load_checkpoint,
    read_kernel,
    read_start,
    save_checkpoint,
)

# What the job of the agents left: the campaign directory of this machine.
CAMPAIGN = Path("optimized")
SCRIPTS = ROOT / "harness/skills/kernel-campaign/scripts"
ENDINGS = {
    "goal": "the agents measured the goal's speedup",
    "exhausted": "no direction left to try",
    "time": "the time limit was reached",
}


def accept_kernel(target):
    directory = CAMPAIGN / target.id
    if not (directory / "task.json").is_file():
        raise CampaignError("the job of the agents left nothing for the target, see its log")
    hours_used = count_hours(target)
    save_checkpoint(target, directory, hours_used)
    ending = read_ending(directory)
    if ending is None and target.hours and hours_used >= target.hours:
        ending = "time"
    if ending is None:
        reason = "the machine's time is up; a later run continues"
        return Result(target=target, outcome=Outcome.INTERRUPTED, reason=reason)
    kernel = read_kernel(directory / "best")
    if "kernel.py" not in kernel or kernel == read_start(target):
        reason = f"{ENDINGS[ending]}, and no kernel was better than the start"
        return Result(target=target, outcome=Outcome.UNMET, reason=reason)
    return validate(target, kernel, ending)


def read_ending(directory):
    file = directory / "ending.txt"
    word = file.read_text().strip() if file.is_file() and not file.is_symlink() else ""
    return word if word in ("goal", "exhausted") else None


def count_hours(target):
    """The time that the agents had for the target over all runs, by the clock of the workflow."""
    started = float((CAMPAIGN / "started_at").read_text())
    ended_at = CAMPAIGN / "ended_at"
    ended = float(ended_at.read_text()) if ended_at.is_file() else time.time()
    return round(load_checkpoint(target).hours_used + (ended - started) / 3600, 3)


def validate(target, kernel, ending):
    file = SchemaFile.find(target.schema)
    validator = KernelValidator(target)
    validator.sandbox.prepare()
    path, text, problem = write_schema(validator, file, target, kernel)
    if problem:
        return Result(target=target, outcome=Outcome.UNMET, reason=problem)
    verdict = validator.compare(path, text, file)
    if not verdict.is_judged:
        raise CampaignError(f"the kernel could not be validated: {verdict.rejection}")
    rejection = verdict.rejection
    if not rejection and any(point["accuracy"] != "passed" for point in verdict.points):
        rejection = "it is not accurate on every Point"
    # AKLR runs a kernel of several GPUs in processes of its own, which the stress test cannot.
    if not rejection and target.ranks == 1:
        rejection = validator.stress(SCRIPTS / "stress.py", path)
    details = {"points": verdict.points, "delivered": None}
    if rejection:
        reason = f"{ENDINGS[ending]}, but AKLR rejected the kernel: {rejection}"
        return Result(target=target, outcome=Outcome.UNMET, reason=reason, details=details)
    if not verdict.measured:
        raise CampaignError("aklr validate wrote no measured schema")
    # A PR delivers the kernel without its measurements, which only CI may write. Dispatch serves no kernel
    # without them, so a run of the model reads the measured schemas through AKLR_MEASURED_DIR.
    save_schema("kernels", path, text)
    save_schema("measured", path, verdict.measured)
    outcome = Outcome.SUCCESS if meets_goal(target, verdict.points, ending) else Outcome.UNMET
    details["delivered"] = path
    return Result(target=target, outcome=outcome, reason=ENDINGS[ending], details=details)


def write_schema(validator, file, target, kernel):
    """Write the kernel into a schema file of the sandbox. Returns its path and text, or why AKLR cannot take it."""
    sandbox = validator.sandbox
    schema = file.task(target.points, target.backend)
    task, directory = sandbox.directory / "schema.json", sandbox.directory / "candidate"
    sandbox.write(task, schema_text(schema))
    for name, text in kernel.items():
        sandbox.write(directory / name, text)
    ruff = ["python", "-m", "ruff", "format", "--quiet", "--config", "pyproject.toml", directory]
    sandbox.run(ruff, hours=0.05)
    log = validator.log("writing the schema")
    op = PurePosixPath(*file.path.parts[: file.path.parts.index("impls")])
    with open(log, "a") as errors:
        command = ["python", SCRIPTS / "write_schema.py", task, op, directory]
        path = sandbox.run(command, hours=0.1, errors=errors)[1].strip()
    text = sandbox.read(sandbox.clone / path) if path else ""
    # The validator commits it, after what it is compared with.
    sandbox.run(["rm", "-f", path or directory / "none"])
    if not text:
        reason = " ".join(log.read_text().splitlines()[-1:])
        return None, None, f"AKLR cannot take it as a kernel: {reason}"
    content = json.loads(text)
    if any(content[name] != value for name, value in schema.items() if name != "kernel"):
        raise CampaignError(f"{path} changes the schema beside its kernel")
    return path, text, ""


def meets_goal(target, points, ending):
    if target.speedup is None:
        return ending == "exhausted"
    return all(point["speedup"] and point["speedup"] >= target.speedup for point in points)
