# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check the size and idle state of a benchmark allocation on a shared ROCm host."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

_DEV_DRI = Path("/dev/dri")
_PCI_DEVICES = Path("/sys/bus/pci/devices")


class GPUCheckError(RuntimeError):
    """The job's GPUs could not be identified or their memory has not drained."""


def validate_gpu_count(visible: int, target: int, *, recipe_gpus: int | None = None) -> None:
    """Require the full target unless a recipe explicitly requests a smaller allocation."""
    minimum = target if recipe_gpus is None else recipe_gpus
    valid = all(type(value) is int for value in (visible, minimum, target))
    if not valid or not 1 <= minimum <= visible <= target:
        raise ValueError(
            f"visible GPU count {visible} is incompatible with target={target}, recipe_gpus={recipe_gpus}"
        )


def _amd_smi(*arguments: str) -> list[dict[str, Any]]:
    command = [shutil.which("amd-smi") or "/opt/rocm/bin/amd-smi", *arguments, "--json"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise GPUCheckError(f"amd-smi {arguments[0]} failed: {error}") from error

    # Some versions emit a warning on stdout before the JSON response.
    text = result.stdout
    start = re.search(r"[\[{]", text)
    try:
        data = json.loads(text[start.start() :] if start else text)
    except ValueError as error:
        raise GPUCheckError(f"Invalid JSON from amd-smi {arguments[0]}") from error
    if isinstance(data, dict):
        data = data.get("gpu_data")
    if not isinstance(data, list) or not data or not all(isinstance(row, dict) for row in data):
        raise GPUCheckError(f"Missing GPU records from amd-smi {arguments[0]}")
    return data


def _index(row: dict[str, Any]) -> int:
    value = str(row.get("gpu"))
    if not value.isdecimal():
        raise GPUCheckError(f"Invalid GPU index from amd-smi: {value!r}")
    return int(value)


def _watched_gpus() -> set[int]:
    # The SMI index and the job's HIP ordinal may differ. Join on PCI address and DRM render node.
    watched: set[int] = set()
    seen: set[int] = set()
    for row in _amd_smi("list"):
        index = _index(row)
        if index in seen:
            raise GPUCheckError(f"Duplicate GPU {index} in amd-smi list")
        seen.add(index)
        bdf = str(row.get("bdf")).lower()
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
            raise GPUCheckError(f"Missing or invalid PCI address for GPU {index}")
        nodes = list((_PCI_DEVICES / bdf / "drm").glob("renderD*"))
        # Only exclude a GPU when its render node is known and absent from the job.
        if not nodes or any((_DEV_DRI / node.name).exists() for node in nodes):
            watched.add(index)
    if not watched:
        raise GPUCheckError("No listed GPU has a render node visible to this job")
    return watched


def vram_used_percent() -> dict[int, int]:
    """Read whole-percent VRAM use, conservatively including GPUs with unknown DRM mappings."""
    watched = _watched_gpus()
    usage: dict[int, int] = {}
    for row in _amd_smi("metric", "--mem-usage"):
        index = _index(row)
        if index not in watched:
            continue
        if index in usage:
            raise GPUCheckError(f"Duplicate memory record for GPU {index}")
        try:
            memory = row["mem_usage"]
            used = float(memory["used_vram"]["value"])
            total = float(memory["total_vram"]["value"])
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise GPUCheckError(f"Unreadable memory record for GPU {index}") from error
        if not math.isfinite(total) or not 0 <= used <= total or total <= 0 or not math.isfinite(used * 100):
            raise GPUCheckError(f"Invalid VRAM values for GPU {index}")
        usage[index] = int(used * 100 // total)
    if missing := watched - usage.keys():
        raise GPUCheckError(f"Missing memory records for GPUs {sorted(missing)}")
    return usage


def wait_gpus_idle(timeout_s: float = 300, poll_s: float = 5, *, visible: int | None = None) -> float:
    """Wait for all watched devices to report zero whole-percent VRAM usage."""
    if not math.isfinite(timeout_s) or timeout_s < 0 or not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("Use a finite nonnegative timeout and a finite positive poll interval")
    start = time.monotonic()
    while True:
        usage = vram_used_percent()
        if visible is not None and len(usage) < visible:
            raise GPUCheckError(f"Only {len(usage)} GPU memory records for {visible} visible GPUs")
        busy = {index: used for index, used in usage.items() if used}
        elapsed = time.monotonic() - start
        if not busy:
            return elapsed
        if elapsed >= timeout_s:
            details = ", ".join(f"GPU{index} {used}%" for index, used in sorted(busy.items()))
            raise GPUCheckError(f"GPU VRAM still in use after {timeout_s:g} s: {details}")
        time.sleep(min(poll_s, timeout_s - elapsed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-gpus", required=True, type=int, help="number of GPUs on the host")
    parser.add_argument("--recipe-gpus", type=int, help="minimum visible GPUs, defaults to the full host")
    parser.add_argument("--timeout", default=300.0, type=float, help="seconds to wait for idle GPUs")
    args = parser.parse_args()
    import torch

    if not torch.version.hip:
        parser.error("a ROCm build of PyTorch is required to count visible GPUs")
    try:
        visible = torch.cuda.device_count()
        validate_gpu_count(visible, args.target_gpus, recipe_gpus=args.recipe_gpus)
        wait_gpus_idle(timeout_s=args.timeout, visible=visible)
    except (ValueError, GPUCheckError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
