# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runs a command on GPUs emulated by rocJITsu, on a machine that needs none. ROCm's SDK has it."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from aklr.core.platform.device import Arch

# Runs a command with the variables of a file and those mirage sets: mirage 0.1 passes on none of its own.
_WITH_ENV = """import json, os, sys
variables = json.load(open(sys.argv[1])) | os.environ | {"HSA_ENABLE_IPC_MODE_LEGACY": "1"}  # all it supports
os.execvpe(sys.argv[2], sys.argv[2:], variables)"""


# what these say of this machine's GPUs is not so of the emulated ones
_OF_THE_GPUS = (
    *("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"),
    "HSA_OVERRIDE_GFX_VERSION",
)


def run_emulated(command: list[str], arch: Arch, gpus: int, env: dict[str, str]) -> None:
    """Runs the command, one process on each of so many emulated GPUs of the arch, which its LOCAL_RANK
    names, set up for torch.distributed. Raises RuntimeError with what it wrote where a process fails.
    """
    from torch.utils import cpp_extension  # imports setuptools, which is slow

    rocm = Path(cpp_extension.ROCM_HOME or "/opt/rocm")
    mirage = rocm / "bin" / "mirage"  # rocJITsu's command line
    if not mirage.is_file():
        raise RuntimeError(f"{mirage} is missing: it emulates the GPU, and comes with ROCm's rocm-sdk-devel")
    (config,) = (rocm / "share" / "rocjitsu" / "configs").glob(f"{arch}_*_kmd.json")
    settings = json.loads(config.read_text())
    env = {name: value for name, value in env.items() if name not in _OF_THE_GPUS}
    settings["vm"]["gpu"]["num_gpus"] = gpus
    # a directory of its own: mirage 0.1 keeps a run's state beside its config
    with tempfile.TemporaryDirectory() as temporary:
        config, variables = Path(temporary, "config.json"), Path(temporary, "env.json")
        config.write_text(json.dumps(settings))
        variables.write_text(json.dumps(env))
        # GPUs share memory through the daemon alone; one GPU is faster without
        processes = ["--in-process"] if gpus == 1 else ["--nproc-per-node", str(gpus)]
        with_env = [sys.executable, "-c", _WITH_ENV, str(variables)]
        done = subprocess.run(
            [str(mirage), "run", *processes, "--config", str(config), "--", *with_env, *command],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if done.returncode:
        raise RuntimeError(f"on {gpus} emulated {arch}, exit code {done.returncode}:\n{done.stdout}")
