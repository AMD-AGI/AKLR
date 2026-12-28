"""A test worker that exercises the orchestration: it probes the target's GPUs and ends as the target asks."""

import os
import subprocess
import sys

from common.reporter import ProgressReporter
from common.result import Outcome, Result

PROBE = """
import sys, torch
ranks = int(sys.argv[1])
assert torch.cuda.device_count() == ranks, f"expected {ranks} GPUs, torch sees {torch.cuda.device_count()}"
for index in range(ranks):
    architecture = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
    assert architecture == "gfx950", f"GPU {index} is {architecture}"
    assert torch.ones(64, device=f"cuda:{index}").sum().item() == 64, f"GPU {index} computes wrong sums"
"""


def simulate(target, devices):
    progress = ProgressReporter()
    progress.stage(target.id, "preparing the GPUs")
    env = {**os.environ, "HIP_VISIBLE_DEVICES": ",".join(map(str, devices))}
    subprocess.run([sys.executable, "-c", PROBE, str(target.ranks)], env=env, check=True)
    progress.stage(target.id, "GPUs ready")

    ending = target.simulate
    if ending == "interrupted":
        # A later run finds the checkpoint and completes the target.
        if progress.load_checkpoint(target.id):
            ending = "success"
        progress.save_checkpoint(target.id, {})
    return Result(
        target=target, outcome=Outcome(ending), reason=f"simulated {ending}", details={"devices": devices}
    )
