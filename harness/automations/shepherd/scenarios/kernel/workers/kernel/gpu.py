"""Run a command on GPUs of this machine that gpulock (harness/skills/gpu-lock) finds free."""

import os
import subprocess
from pathlib import Path

from scenarios.kernel.workers.kernel.schema_file import ROOT
from scenarios.kernel.workers.kernel.target import NODE_DEVICES

GPULOCK = ROOT / "harness/skills/gpu-lock/gpulock"
# On a local disk: gpulock cannot lock on NFS.
LOCKS = Path("/tmp/aklr-kernel-gpus")
# gpulock refuses to choose a GPU while the variable is set, so the command gets it back only once it has its GPUs.
START = """
[ -z "$AKLR_ROCR_DEVICES" ] || export ROCR_VISIBLE_DEVICES="$AKLR_ROCR_DEVICES"
unset AKLR_ROCR_DEVICES
exec "$@"
"""


def run_on_gpu(command, env, minutes, log, gpus=1, note="kernel worker", cwd=None):
    """Wait for GPUs, run the command on them and return its exit code. The time limit counts from its start.

    `log` is an open file for the output.
    """
    LOCKS.mkdir(parents=True, exist_ok=True)
    env = {
        **{name: value for name, value in env.items() if not name.endswith("_VISIBLE_DEVICES")},
        "AKLR_ROCR_DEVICES": env.get("ROCR_VISIBLE_DEVICES", ""),
        "GPULOCK_DIR": str(LOCKS),
    }
    devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    count = NODE_DEVICES if devices is None else len(devices.split(","))
    # Every command has the same user here, whom gpulock would let queue only one.
    lock = [
        GPULOCK,
        "run",
        "-g",
        f"0-{count - 1}" if count > 1 else "0",
        "-N",
        gpus,
        "-q",
        1000,
        "-n",
        note,
        "--",
    ]
    # KILL, because `unshare` ignores TERM. What the command started ends with its namespace.
    limited = ["timeout", "--signal=KILL", f"{round(minutes * 60, 2)}s", *command]
    arguments = [*map(str, [*lock, "sh", "-c", START, "start", *limited])]
    return subprocess.run(
        arguments, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=False
    ).returncode
