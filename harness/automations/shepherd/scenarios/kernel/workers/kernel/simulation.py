"""A test worker that exercises the orchestration: it probes the target's GPUs and ends as the target asks."""

import os
import sys

from common.worker.reporter import ProgressReporter
from common.worker.result import RESULTS_DIRECTORY, Outcome, Result
from scenarios.kernel.workers.kernel.checkpoint import read_checkpoint, write_checkpoint
from scenarios.kernel.workers.kernel.gpu import run_on_gpu

PROBE = """
import sys, torch
ranks = int(sys.argv[1])
assert torch.cuda.device_count() == ranks, f"expected {ranks} GPUs, torch sees {torch.cuda.device_count()}"
for index in range(ranks):
    architecture = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
    assert architecture == "gfx950", f"GPU {index} is {architecture}"
    assert torch.ones(64, device=f"cuda:{index}").sum().item() == 64, f"GPU {index} computes wrong sums"
"""


def simulate(target):
    progress = ProgressReporter()
    progress.stage(target.id, "preparing the GPUs")
    log = RESULTS_DIRECTORY / "logs" / target.id / "gpus.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as output:
        command = [sys.executable, "-c", PROBE, target.ranks]
        code = run_on_gpu(command, dict(os.environ), 30, output, gpus=target.ranks, note=target.id)
    if code:
        raise RuntimeError(f"the GPUs do not work, see {log}: {log.read_text()[-300:]}")
    progress.stage(target.id, "GPUs ready")

    ending = target.simulate
    if ending == "interrupted":
        # A later run finds the checkpoint and completes the target.
        if read_checkpoint(target.id):
            ending = "success"
        write_checkpoint(target.id, {})
    return Result(target=target, outcome=Outcome(ending), reason=f"simulated {ending}")
